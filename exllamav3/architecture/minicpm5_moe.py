from __future__ import annotations
from typing_extensions import override
import torch
from ..model.config import Config
from ..model.model import Model
from ..util.rope import RopeStyle
from ..modules import RMSNorm, Embedding, TransformerBlock, Attention, GatedMLP, Linear, BlockSparseMLP
from ..modules.attn import prepare_for_attn


class MiniCPM5MoEConfig(Config):
    """
    MiniCPM5-15B-A2.5B trunk (MiniCPM5MoEForCausalLM, model_type minicpm5_moe).

    Layout (per the published config.json and the SAGE reference forward):
      - layer 0 is dense (GatedMLP, intermediate_size);
      - layers 1..N-1 are MoE: 160 routed experts, top-16, DS3 sigmoid router with the
        e_score_correction_bias selection bias (fp32), normalised top-k weights times
        routed_scaling_factor, plus one shared expert that is added unscaled;
      - gated attention: q_proj emits [heads, (q | gate)] per head and the output is o * sigmoid(gate);
      - raw-gamma RMSNorm, NEOX RoPE at rope_theta, untied lm_head.

    Config defaults below are the published values. head_dim defaults to 128 explicitly, because
    hidden_size // num_attention_heads would give 64 for this model.
    """

    arch_string = "MiniCPM5MoEForCausalLM"
    model_type = "minicpm5_moe"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": MiniCPM5MoEModel},
            **kwargs
        )

        # Attention params
        self.hidden_size = self.read_cfg(int, "hidden_size", 2048)
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", 32)
        self.num_kv_heads = self.read_cfg(int, "num_key_value_heads", 2)
        self.head_dim = self.read_cfg(int, "head_dim", 128)
        self.use_gated_attention = self.read_cfg(bool, "use_gated_attention", True)
        # The trunk has no per-head QK norm tensors (no q_norm / k_norm in the packs)
        self.assert_cfg(bool, "use_qk_norm", False, True)
        assert self.num_q_heads % self.num_kv_heads == 0, "MiniCPM5MoE: heads must be a multiple of kv heads"

        # MLP params
        self.assert_cfg(str, "hidden_act", "silu", True)
        # The DS3 router always normalises the selected weights (routing_ds3_group); a checkpoint asking for
        # un-normalised top-k weights would silently run wrong, so refuse it
        self.assert_cfg(bool, "norm_topk_prob", True, True)
        self.assert_cfg(str, "scoring_func", "sigmoid", True)
        self.assert_cfg(str, "topk_method", "noaux_tc", True)
        self.intermediate_size = self.read_cfg(int, "intermediate_size", 8192)
        self.moe_intermediate_size = self.read_cfg(int, "moe_intermediate_size", 512)
        self.num_shared_experts = self.read_cfg(int, "n_shared_experts", 1)
        self.num_experts = self.read_cfg(int, "n_routed_experts", 160)
        self.num_experts_per_tok = self.read_cfg(int, "num_experts_per_tok", 16)
        self.first_k_dense_replace = self.read_cfg(int, "first_k_dense_replace", 1)
        self.routed_scaling_factor = self.read_cfg(float, "routed_scaling_factor", 3.66)
        # Single routing group: the DS3 kernel takes n_group = topk_group = 1
        self.assert_cfg(int, "n_group", 1, True)
        self.assert_cfg(int, "topk_group", 1, True)
        assert self.num_experts_per_tok <= self.num_experts, "MiniCPM5MoE: num_experts_per_tok > n_routed_experts"

        # Vocabulary (the base reader leaves this None when absent)
        self.vocab_size = self.read_cfg(int, "vocab_size", 130560)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, "rms_norm_eps", 1e-6)

        # Layers
        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", 28)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)
        assert self.first_k_dense_replace <= self.num_hidden_layers, \
            "MiniCPM5MoE: first_k_dense_replace exceeds num_hidden_layers"

        # RoPE: NEOX half-split over the whole head at rope_theta 5e6 (config key rope_theta)
        self.rope_settings = self.read_rope_settings_default(RopeStyle.NEOX, default_rope_theta = 5000000.0)
        assert self.rope_settings.rope_scaling is None, "MiniCPM5MoE: rope scaling is not supported"


class MiniCPM5MoEModel(Model):
    config_class = MiniCPM5MoEConfig

    def __init__(
        self,
        config: MiniCPM5MoEConfig,
        key_prefix: str = "model",
        **kwargs
    ):
        super().__init__(config, **kwargs)

        embed = Embedding(
            config = config,
            key = f"{key_prefix}.embed_tokens",
            vocab_size = config.vocab_size,
            hidden_size = config.hidden_size,
        )
        # Keep the 73k x 2048 (~287 MiB) embedding table resident on the GPU so whole-forward
        # CUDA graphs (MINICPM5_GRAPH=1) and DSpark graphs (EXL3_DSPARK_GRAPH=1) have all
        # modules on one CUDA device without host lookup round-trips (matches Inkling2).
        embed.caps["prefer_cpu"] = False
        self.modules += [embed]

        self.first_block_idx = len(self.modules)

        self.modules += [
            self.make_block(config, key_prefix, idx)
            for idx in range(config.num_hidden_layers)
        ]

        self.last_kv_module_idx = len(self.modules) - 1

        head_alt_key = None
        if config.tie_word_embeddings and not self.config.stc.has_tensor("lm_head"):
            head_alt_key = f"{key_prefix}.embed_tokens"

        self.modules += [
            RMSNorm(
                config = config,
                key = f"{key_prefix}.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                alt_key = head_alt_key,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True}
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1

        # Activate all experts during H capture pass in quantization
        self.calibration_all_experts = True


    @staticmethod
    def make_block(config: MiniCPM5MoEConfig, key_prefix: str, idx: int) -> TransformerBlock:
        layer_key = f"{key_prefix}.layers.{idx}"

        attn = Attention(
            config = config,
            key = f"{layer_key}.self_attn",
            layer_idx = idx,
            hidden_size = config.hidden_size,
            head_dim = config.head_dim,
            num_q_heads = config.num_q_heads,
            num_kv_heads = config.num_kv_heads,
            rope_settings = config.rope_settings,
            sm_scale = None,
            key_q = "q_proj",
            key_k = "k_proj",
            key_v = "v_proj",
            key_o = "o_proj",
            qmap = "block.attn",
            out_dtype = torch.float,
            # q_proj is [heads * head_dim * 2]: per head, the first head_dim lanes are q and the second are the
            # gate, applied as attn_out * sigmoid(gate) before o_proj (attn.py interleaved_gate path)
            interleaved_gate = config.use_gated_attention,
            select_hq_bits = 2,
        )

        if idx < config.first_k_dense_replace:
            mlp = GatedMLP(
                config = config,
                key = f"{layer_key}.mlp",
                hidden_size = config.hidden_size,
                intermediate_size = config.intermediate_size,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp",
                interm_dtype = torch.half,
                out_dtype = torch.float,
                select_hq_bits = 1,
            )
        else:
            shared = GatedMLP(
                config = config,
                key = f"{layer_key}.mlp.shared_experts",
                hidden_size = config.hidden_size,
                intermediate_size = config.moe_intermediate_size * config.num_shared_experts,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp",
                interm_dtype = torch.half,
                out_dtype = torch.float,
                select_hq_bits = 2,
            ) if config.num_shared_experts else None
            mlp = BlockSparseMLP(
                config = config,
                key = f"{layer_key}.mlp",
                hidden_size = config.hidden_size,
                intermediate_size = config.moe_intermediate_size,
                num_experts = config.num_experts,
                num_experts_per_tok = config.num_experts_per_tok,
                key_up = "experts.{expert_idx}.up_proj",
                key_gate = "experts.{expert_idx}.gate_proj",
                key_down = "experts.{expert_idx}.down_proj",
                # Router gate is model.layers.L.mlp.gate.weight (BF16 [160, 2048]); the selection bias is
                # model.layers.L.mlp.gate.e_score_correction_bias (F32 [160])
                key_routing_gate = "gate",
                key_e_score_bias = "gate.e_score_correction_bias",
                qmap = "block.mlp",
                interm_dtype = torch.half,
                out_dtype = torch.float,
                activation_fn = "silu",
                # DS3 sigmoid router (block_sparse_mlp_routing.routing_ds3). Not "dots": that is the GLM-4 FP16 path
                router_type = "ds3",
                routed_scaling_factor = config.routed_scaling_factor,
                n_group = 1,
                topk_group = 1,
                shared_experts = shared,
            )

        return TransformerBlock(
            config = config,
            key = layer_key,
            layer_idx = idx,
            attn_norm = RMSNorm(
                config = config,
                key = f"{layer_key}.input_layernorm",
                rms_norm_eps = config.rms_norm_eps,
            ),
            attn = attn,
            mlp_norm = RMSNorm(
                config = config,
                key = f"{layer_key}.post_attention_layernorm",
                rms_norm_eps = config.rms_norm_eps,
            ),
            mlp = mlp,
        )


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        return input_ids


    @override
    def forward(self, input_ids: torch.Tensor, params: dict | None = None):
        # MINICPM5_GRAPH=1 (default off): whole-forward CUDA graph for decode and DSpark verify shapes. The engine and
        # the inference-mode context are taken at call time, not at class or import time: the static key checker
        # imports this file against stubbed torch and util packages that have neither.
        from . import minicpm5_graph
        with torch.inference_mode():
            if minicpm5_graph.enabled():
                return minicpm5_graph.forward(self, input_ids, params, super().forward)
            return super().forward(input_ids, params)


    @override
    def unload(self):
        from . import minicpm5_graph
        minicpm5_graph.invalidate(self)
        super().unload()


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        # ChatML, as in the published chat template. Unverified against chat_template.jinja for
        # multi-turn and <think> handling; the serving stack applies the template from the pack
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        return p
