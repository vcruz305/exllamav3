from __future__ import annotations

import os
import torch
from typing_extensions import override

from ..cache.recurrent_util import advance_recurrent_states
from ..modules import Embedding, Linear
from ..util.memory import graph_capture
from .dflash import DFlashConfig, DFlashModel

# Widest verify window the one-pass target forward is exact for (MAX_BSZN in block_sparse_mlp.py and
# exllamav3_ext/libtorch/blocksparse_mlp.h, the routing row-invariant path in block_sparse_mlp_routing.py)
DSPARK_VERIFY_ROW_CEIL = 8

"""
DSpark draft (Qwen3DSparkModel; openbmb/MiniCPM-V-4.7-35B-A3B-DSpark).

Config validation, the conversion passthrough of the Markov/confidence heads, the attach checks and the
draft-pack tooling are by r0b0tlab (github.com/r0b0tlab/exllamav3, branch minicpm-v4.7, commit 4d083d25),
merged with permission. The runtime drafting path (sequential Markov sampling, confidence head, exact verify)
is this fork's.

Attribution: the tensor layout, the head semantics and the depth convention below were read from vLLM
(vllm/model_executor/models/qwen3_dspark.py and vllm/v1/worker/gpu/spec_decode/dspark/speculator.py, Apache-2.0,
Copyright contributors to the vLLM project). No vLLM code is copied; this file only needs the names and shapes.

What the checkpoint holds (bf16, 62 tensors, 389,223,169 parameters, no embedding and no LM head: both are the target's):

    fc.weight                                  [2048, 10240]    EXL3   concatenated taps -> hidden
    hidden_norm.weight                         [2048]           verbatim (module walk misses it: extras fallback)
    layers.{0-4}.input_layernorm.weight        [2048]           module walk (norm)
    layers.{0-4}.post_attention_layernorm.w    [2048]           module walk (norm)
    layers.{0-4}.self_attn.q_proj / o_proj     [2048, 2048]     EXL3
    layers.{0-4}.self_attn.k_proj / v_proj     [512, 2048]      EXL3
    layers.{0-4}.self_attn.q_norm / k_norm     [256]            module walk (norm)
    layers.{0-4}.mlp.gate_proj / up_proj       [6144, 2048]     EXL3
    layers.{0-4}.mlp.down_proj                 [2048, 6144]     EXL3
    norm.weight                                [2048]           module walk (norm)
    markov_head.markov_w1.weight               [248144, 256]    verbatim (extras)
    markov_head.markov_w2.weight               [248144, 256]    verbatim (extras)
    confidence_head.proj.weight / .bias        [1, 2304] / [1]  verbatim (extras)

Every quantized linear has both dims divisible by 128, so nothing is padded (fc is built with pad_to = 1 anyway).
Converting this checkpoint as a plain DFlashDraftModel would silently DROP markov_head.* and confidence_head.*
(the compile step only carries what a module or get_additional_compiled_tensors names); this shim names them, and
the config reader below refuses a directory (source or pack) that lacks them.

How the open design questions were settled (from config.json and the vLLM source):

- sliding_window: null. The generic reader treats null as missing and DFlashConfig falls back to its 2048 default, but
  every layer_types entry is "full_attention" so Attention receives sliding_window = -1: the default is inert. The
  shim pins config.sliding_window = None and refuses anything but all-full-attention (vLLM refuses too).
- rope_parameters {rope_theta 1e7, rope_type "default", rope_dim 256}: the fork does not read rope_dim. Rotary width
  is head_dim * partial_rotary_factor = 256 = the whole head (vLLM's get_rope uses rope_dim as the rotary width, also
  256), NEOX style, plain 1-D positions. The shim asserts rope_dim is absent or equal to head_dim so a checkpoint that
  rotates a fraction of the head fails loudly instead of being run wrong. The target's M-RoPE does not apply to the
  draft.
- Taps: target_layer_ids [3, 11, 19, 27, 35] are the residual stream AFTER target layer N (vLLM adds 1 to its capture
  index): tap_shift = 0, the exllamav3 export index is used as is.
- Depth: block_size 15 is the draft's query-row count AND the number of drafted tokens (vLLM `sample_from_anchor`
  defaults to True: "anchor + N-1 noise, NOT 1 + N; every query position is a prediction", the anchor row predicts
  the first draft). config.json does not set sample_from_anchor, so the default applies.

Runtime (this fork): the anchor row is draft 1 (block_size drafts per round: 15 for the official checkpoint, 7 for the
MiniCPM5 DSpark), the Markov bias is applied left to right
in dspark_sequential_sample, and the confidence head truncates the window (EXL3_DSPARK_CONF, default 0.5).

Still TODO(calibrated): a calibrated quantization arm needs Hessians from real target taps; until then draft packs
are uncalibrated-only (caps["uncalibrated_quantize"], H = identity).
"""


# P5: CUDA graphs of the draft round. The head chain (lm_head, top-K Markov walk, confidence) and the backbone forward
# each replay as one graph per shape key. Both stay eager unless EXL3_DSPARK_GRAPH=1.
MAX_GRAPH_SITES = 32


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


def _cpp_graphs_disabled() -> bool:
    """True when the C++ graph sites (graph.cu graphs_disabled) run eagerly. Their captures cannot nest inside a torch
    capture, and the draft attention's BC path is one of them, so the backbone capture requires them off: EXL3_GRAPHS=0
    on CUDA, and on ROCm unless EXL3_GRAPHS=1 (mirrors the C++ default)."""
    e = os.environ.get("EXL3_GRAPHS") or ""
    if getattr(torch.version, "hip", None):
        return e[:1] != "1"
    return e[:1] == "0"


def _device_graph_ok(device) -> bool:
    return torch.device(device).type == "cuda"


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _graphable_embedding(emb) -> bool:
    """The target's input embedding must be a device-resident table: a host lookup (quantized rows, prefer_cpu)
    cannot be recorded into a graph."""
    table = getattr(emb, "embedding", None)
    return (not emb.caps.get("prefer_cpu", False) and isinstance(table, torch.nn.Embedding)
            and _device_graph_ok(table.weight.device))


def _capture_graph(fn, inputs):
    """Record fn(*inputs) into a CUDA graph whose allocations go to fixed segments (util/memory.graph_capture).
    Capturing only records; one replay runs it. Returns (graph, outputs)."""
    g = torch.cuda.CUDAGraph()
    with graph_capture(g):
        out = fn(*inputs)
    g.replay()
    return g, out


class _StaticGraph:
    """fn over static device buffers. Each call copies its inputs in. The first WARMUP calls run eagerly (cuBLAS
    handles and allocator state settle before capture), then the graph is captured and replayed. Outputs are static
    tensors: the next call overwrites them, so consume them first."""

    WARMUP = 2

    def __init__(self, fn, inputs, device):
        self.fn = fn
        self.inputs = tuple(torch.empty(t.shape, dtype = t.dtype, device = device) for t in inputs)
        self.calls = 0
        self.graph = None
        self.outputs = None

    def __call__(self, *inputs):
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src, non_blocking = src.device.type == "cpu" and src.is_pinned())
        if self.graph is None:
            if self.calls < self.WARMUP:
                self.calls += 1
                return self.fn(*self.inputs)
            self.graph, self.outputs = _capture_graph(self.fn, self.inputs)
            return self.outputs
        self.graph.replay()
        return self.outputs


class Qwen3DSparkConfig(DFlashConfig):

    arch_string = "Qwen3DSparkModel"

    # Taps are the output of target layer N, exactly the exllamav3 export index (vLLM captures at N + 1)
    tap_shift = 0

    # Tensor namespaces carried through compilation unchanged
    passthrough_prefixes = ("markov_head", "confidence_head")

    def __init__(
        self,
        directory: str,
        model_classes: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            model_classes or {"text": Qwen3DSparkModel},
            **kwargs
        )

        # Whole-context, non-causal full attention: no sliding window anywhere. sliding_window is null in the
        # checkpoint, the base reader substitutes 2048 for it, which stays inert only because of the check below
        assert all(t == "full_attention" for t in self.layer_types), \
            "Qwen3DSparkModel: every draft layer must be full_attention"
        assert not self.read_cfg(bool, "use_sliding_window", False), \
            "Qwen3DSparkModel: use_sliding_window is not supported"
        assert self.read_cfg(int, "sliding_window", None) is None, \
            "Qwen3DSparkModel: sliding_window is not supported"
        self.sliding_window = None

        # RoPE: the whole head is rotated with plain 1-D positions at rope_theta (default type)
        rope_dim = self.read_cfg(int, "rope_parameters->rope_dim", None)
        assert rope_dim is None or rope_dim == self.head_dim, \
            f"Qwen3DSparkModel: rope_dim {rope_dim} is not the head width {self.head_dim}, " \
            f"partial rotation is not implemented for this draft"
        assert self.read_cfg(str, "rope_parameters->rope_type", "default") == "default", \
            "Qwen3DSparkModel: only rope_type default is supported"
        assert self.read_cfg(float, "partial_rotary_factor", 1.0) == 1.0, \
            "Qwen3DSparkModel: partial_rotary_factor must be 1.0"

        # DSpark switches. Top-level keys are what vLLM reads, dflash_config repeats them: they must agree
        def both(expected_type, key, default):
            top = self.read_cfg(expected_type, key, None)
            nested = self.read_cfg(expected_type, f"dflash_config->{key}", None)
            assert top is None or nested is None or top == nested, \
                f"Qwen3DSparkModel: {key} is {top} at the top level and {nested} in dflash_config"
            v = top if top is not None else nested
            return default if v is None else v
        self.markov_rank = both(int, "markov_rank", None)
        assert self.markov_rank, "Qwen3DSparkModel: markov_rank is required"
        self.enable_confidence_head = both(bool, "enable_confidence_head", False)
        self.confidence_head_with_markov = both(bool, "confidence_head_with_markov", False)
        self.confidence_in = self.hidden_size + (self.markov_rank if self.confidence_head_with_markov else 0)
        self.assert_cfg(str, "dflash_config->markov_head_type", "vanilla", True)
        self.assert_cfg(str, "dflash_config->projector_type", "dspark", True)
        self.assert_cfg(str, "dflash_config->attention_mode", "gqa", True)
        self.assert_cfg(bool, "sample_from_anchor", True, True)
        self.draft_vocab_size = self.read_cfg(int, "draft_vocab_size", self.vocab_size)
        assert self.vocab_size is not None and self.draft_vocab_size == self.vocab_size, \
            "Qwen3DSparkModel: a reduced draft vocabulary (draft_vocab_size != vocab_size) is not supported"
        self.sample_from_anchor = both(bool, "sample_from_anchor", True)
        self.default_draft_size = self.block_size if self.sample_from_anchor else self.block_size - 1
        if self.confidence_head_with_markov and not self.enable_confidence_head:
            raise ValueError("confidence_head_with_markov requires enable_confidence_head")
        if self.sample_from_anchor and self.block_size < 1:
            # Any block length works: rows = block_size (anchor + block_size - 1 mask positions), drafts = block_size.
            # Official Qwen3 DSpark uses 15; MiniCPM5 DSpark uses 7
            raise ValueError(f"Qwen3 dSparK anchor-as-first adapter requires block_size >= 1, got {self.block_size}")

        # The heads ride along as raw tensors: a directory without them would convert to an unusable draft
        self.check_head_tensors()


    def head_tensor_shapes(self) -> dict[str, list[int]]:
        shapes = {
            "markov_head.markov_w1.weight": [self.vocab_size, self.markov_rank],
            "markov_head.markov_w2.weight": [self.draft_vocab_size, self.markov_rank],
        }
        if self.enable_confidence_head:
            shapes["confidence_head.proj.weight"] = [1, self.confidence_in]
            shapes["confidence_head.proj.bias"] = [1]
        return shapes


    def check_head_tensors(self):
        found = {}
        for prefix in self.passthrough_prefixes:
            found.update(self.stc.list_tensors(prefix = prefix))
        want = self.head_tensor_shapes()
        for name, shape in want.items():
            assert name in found, f"Qwen3DSparkModel: {name} is missing from {self.directory}"
            assert list(found[name]["shape"]) == shape, \
                f"Qwen3DSparkModel: {name} has shape {found[name]['shape']}, expected {shape}"
        extra = sorted(set(found) - set(want))
        assert not extra, f"Qwen3DSparkModel: unexpected head tensors {extra}"


class Qwen3DSparkModel(DFlashModel):
    """DFlash Qwen3 draft stack plus its sequential Markov/confidence heads."""

    config_class = Qwen3DSparkConfig

    # Set in __init__; class defaults keep instances built without it on the eager path
    solo_stream = False
    graph_enabled = False
    block_graph_enabled = False
    _graph_sites = None
    _noise_cache = None

    def __init__(self, config: Qwen3DSparkConfig, **kwargs):
        super().__init__(config, **kwargs)
        # The DFlash backbone ends at its final norm. Markov/confidence heads are
        # sampled explicitly and must never enter the normal module forward chain.
        self.fwd_end_idx = len(self.modules)
        self.markov_w1 = Embedding(
            config=config, key="markov_head.markov_w1", vocab_size=config.vocab_size,
            hidden_size=config.markov_rank, allow_table=False,
        )
        # This table is consulted once per drafted position. Keep it on-device to
        # avoid a host synchronization in the sequential Markov loop.
        self.markov_w1.caps["prefer_cpu"] = False
        self.markov_w2 = Linear(
            config=config, key="markov_head.markov_w2", in_features=config.markov_rank,
            out_features=config.draft_vocab_size, qmap=None, trim_padded_out=True,
        )
        self.modules += [self.markov_w1, self.markov_w2]
        self.confidence = None
        if config.enable_confidence_head:
            input_size = config.hidden_size + (config.markov_rank if config.confidence_head_with_markov else 0)
            self.confidence = Linear(
                config=config, key="confidence_head.proj", in_features=input_size,
                out_features=1, qmap=None, pad_to=1,
            )
            self.modules.append(self.confidence)
        self.draft_conf_threshold = float(os.environ.get("EXL3_DSPARK_CONF", "0.5"))
        # Markov walk over the top-K candidates of each row's base logits (the reference engines walk the top K
        # too); 0 walks the whole vocabulary. Proposals only steer acceptance, never the verified output
        self.markov_top_k = int(os.environ.get("EXL3_DSPARK_TOPK", "64"))
        self._w2t = None
        # P7: solo_stream drafters stand down while several jobs are active (Generator.dense_draft, job.py prefix
        # reuse). P5: the head chain and the backbone replay as CUDA graphs (_head_graph, _block_graph)
        self.solo_stream = _env_flag("EXL3_DSPARK_SOLO_STREAM")
        self.graph_enabled = _env_flag("EXL3_DSPARK_GRAPH")
        self.block_graph_enabled = self.graph_enabled and _cpp_graphs_disabled()
        self.caps.update({
            # H = identity quantization; a calibrated arm is a TODO (see the module docstring)
            "uncalibrated_quantize": True,
            "dflash_sample_from_anchor": config.sample_from_anchor,
            "default_draft_size": config.default_draft_size,
            # One-pass verification is exact on row-invariant targets for verify windows of up to
            # max_verify_rows rows (anchor + drafts): the decode and verify paths share kernel arithmetic.
            # The default is block_size + 1 rows, capped at DSPARK_VERIFY_ROW_CEIL (the MoE / routing batch
            # width, MAX_BSZN): block_size 7 -> 8 rows, block_size 15 -> 8 rows (unchanged from before)
            "max_verify_rows": int(os.environ.get(
                "EXL3_DSPARK_MAX_VERIFY_ROWS",
                str(min(config.block_size + 1, DSPARK_VERIFY_ROW_CEIL)),
            )),
        })
        self.caps["exact_serial_verify"] = os.environ.get("EXL3_DSPARK_SERIAL_VERIFY", "0") == "1"

    def enable_exact_verification(self):
        """Verify every proposal through its own one-token target forward (slow reference path,
        also selected with EXL3_DSPARK_SERIAL_VERIFY=1). The default one-pass verification is
        bit-identical to it on row-invariant targets."""
        self.caps["exact_serial_verify"] = True

    @classmethod
    def checkpoint_tensor_consumption(cls, names):
        return audit_checkpoint_tensors(names)

    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        if self.config.sample_from_anchor:
            if input_ids.shape[-1] != 1:
                raise ValueError("Qwen3 dSparK requires exactly one anchor token per request")
            params["dspark_anchor_ids"] = input_ids[:, -1]
        return super().prepare_inputs(input_ids, params)

    @override
    @torch.inference_mode
    def forward(self, input_ids: torch.Tensor, params: dict | None = None) -> torch.Tensor:
        """Run only the DFlash backbone; Markov/confidence heads are sampled separately.

        With EXL3_DSPARK_GRAPH=1 on CUDA and EXL3_GRAPHS=0, the backbone replays as one graph per (batch, block-table
        width) bucket. The returned states are then a static buffer, valid until the next call."""
        if params is None:
            params = {}
        graphed = self._block_graph(input_ids, params)
        if graphed is not None:
            return graphed
        return self._block_forward(input_ids, params)

    def _block_forward(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        x = self.prepare_inputs(input_ids, params)
        input_layer = getattr(self, "input_layer", None)
        for module in self.modules[:self.fwd_end_idx]:
            if module is input_layer:
                x = self._draft_inputs(x, params)
                continue
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
        advance_recurrent_states(input_ids, params, self)
        return x

    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        if not self.config.sample_from_anchor:
            raise NotImplementedError("Qwen3 dSparK fill-in mode is not implemented")
        target = self.attached_model()
        lm_head = target.modules[target.logit_layer_idx]
        # Only the rows the generator can verify this round need the head and the Markov walk (the window is capped
        # by num_draft_tokens and max_verify_rows); the anchor-as-first layout keeps row r = draft r
        rows_used = params.get("dspark_rows")
        if rows_used is not None and 0 < rows_used < state.shape[1]:
            state = state[:, :rows_used].contiguous()
        anchor_ids = params["dspark_anchor_ids"]
        graphed = self._head_graph(lm_head, state, anchor_ids, params)
        if graphed is not None:
            sampled, confidence = graphed
        else:
            logits = lm_head.forward(lm_head.prepare_for_device(state, params), params).float()

            def markov_embed(token_ids):
                return self.markov_w1.forward(token_ids, params, out_dtype=state.dtype).to(
                    state.device, dtype=state.dtype
                )

            def markov_bias(markov):
                return self.markov_w2.forward(
                    markov.unsqueeze(1), params, out_dtype=logits.dtype
                ).squeeze(1)

            if self.markov_top_k > 0:
                sampled, confidence = self._sample_top_k(logits, anchor_ids, state, params)
            else:
                sampled, confidence = dspark_sequential_sample(
                    logits,
                    anchor_ids=anchor_ids,
                    markov_embed_fn=markov_embed,
                    markov_bias_fn=markov_bias,
                    confidence_fn=self._confidence_function(params),
                    position_hidden=state,
                )
        if confidence is not None:
            # The round's one host read: the confidence cut, taken after the head's replay and never inside it.
            # When threshold <= 0.0 every finite sigmoid output passes, so skip the GPU->CPU sync.
            params["draft_conf"] = confidence
            threshold = float(params.get("dspark_conf_threshold", self.draft_conf_threshold))
            if threshold <= 0.0:
                params["draft_confidence_len"] = int(confidence.shape[-1])
            else:
                keep = confidence >= threshold
                lengths = torch.cumprod(keep.to(torch.int32), dim=-1).sum(dim=-1)
                params["draft_confidence_len"] = int(lengths.max().item())
        return sampled

    def _head_graph(self, lm_head, state, anchor_ids, params):
        """lm_head, the top-K Markov walk and the confidence head replayed as one graph, or None for the eager path.
        Keyed by shape: a captured head keeps the params dict of its capture call (those keys are constant per round)."""
        if not self.graph_enabled or self.markov_top_k <= 0 or not _device_graph_ok(state.device):
            return None

        def head(s, a):
            with torch.inference_mode():
                logits = lm_head.forward(lm_head.prepare_for_device(s, params), params).float()
                return self._sample_top_k(logits, a, s, params)

        key = ("head", tuple(state.shape), str(state.dtype), str(state.device),
               self.confidence is not None, self.config.confidence_head_with_markov)
        site = self._graph_site(key, head, (state, anchor_ids), state.device)
        return None if site is None else site(state, anchor_ids)

    def _block_graph(self, input_ids, params):
        """The backbone as one graph per (ids, block-table, cache_seqlens) shape, or None for the eager path. The static
        inputs take the generator's staged block table and lengths. The anchor the head reads is set on params."""
        if not self.block_graph_enabled or params.get("recurrent_states") is not None:
            return None
        cache = params.get("cache")
        block_table = params.get("block_table")
        cache_seqlens = params.get("cache_seqlens")
        input_layer = getattr(self, "input_layer", None)
        if cache is None or block_table is None or cache_seqlens is None or input_layer is None:
            return None
        device = input_layer.device
        target = input_layer.attached_model() if input_layer.attached_model is not None else None
        if device is None or not _device_graph_ok(device) or target is None \
                or not _graphable_embedding(target.modules[0]):
            return None
        attn_mode = params.get("attn_mode", "flash_attn")

        def block(ids, table, seqlens):
            with torch.inference_mode():
                p = {"attn_mode": attn_mode, "block_table": table, "cache": cache, "cache_seqlens": seqlens}
                return self._block_forward(ids, p)

        key = ("block", tuple(input_ids.shape), tuple(block_table.shape), str(block_table.dtype),
               tuple(cache_seqlens.shape), str(cache_seqlens.dtype), str(device), id(cache), attn_mode)
        site = self._graph_site(key, block, (input_ids, block_table, cache_seqlens), device)
        if site is None:
            return None
        states = site(input_ids, block_table, cache_seqlens)
        # The head reads the anchor from the static ids buffer; prepare_inputs ran on the capture's own params dict
        params["dspark_anchor_ids"] = site.inputs[0][:, -1]
        return states

    def _graph_site(self, key, fn, inputs, device):
        """The graph for key, created on first use; None when the eager path must run (capture in progress, the site
        table is full, or the target the sites were recorded against has been unloaded)."""
        if self._target_unloaded():
            self._graph_sites = None    # recorded graphs point at weights that are gone
            return None
        sites = self._graph_sites
        if sites is None:
            sites = self._graph_sites = {}
        site = sites.get(key)
        if site is None:
            if len(sites) >= MAX_GRAPH_SITES or _capturing():
                return None
            site = sites[key] = _StaticGraph(fn, inputs, device)
        return site

    def _target_unloaded(self) -> bool:
        """The head and block graphs hold the target's weight addresses (lm_head, embedding). True once that target is
        gone: its weak reference is dead, or Module.unload has cleared the device of either module. A model that was
        never attached returns False (the CPU tests build bare instances)."""
        ref = getattr(self, "attached_model", None)
        if ref is None:
            return False
        target = ref()
        if target is None:
            return True
        try:
            mods = (target.modules[0], target.modules[target.logit_layer_idx])
        except (AttributeError, IndexError, TypeError):
            return False
        return any(getattr(m, "device", True) is None for m in mods)

    def _draft_inputs(self, ids: torch.Tensor, params: dict) -> torch.Tensor:
        """DFlashInputLayer.forward (anchor and mask rows, target embedding, mask embedding). The mask rows come from a
        per-(batch, device) cache instead of a fresh allocation every round; the ops and values are the layer's."""
        layer = self.input_layer
        target = layer.attached_model()
        assert not target.loaded_tp, "Qwen3DSparkModel does not support tensor-parallel targets"
        x = torch.cat((ids, self._mask_rows(ids.shape[0], ids.device, layer)), dim = -1)
        x = target.modules[0].forward(x, params)
        if layer.input_embedding_scale != 1.0:
            x = x * layer.input_embedding_scale
        if layer.mask_embedding is not None:
            x[:, -(layer.native_draft_len - 1):, :] = layer.mask_embedding.to(x.dtype)
        return x

    def _mask_rows(self, bsz: int, device, layer) -> torch.Tensor:
        cache = self._noise_cache
        if cache is None:
            cache = self._noise_cache = {}
        key = (bsz, layer.native_draft_len, layer.mask_token_id, str(device))
        rows = cache.get(key)
        if rows is None:
            rows = cache[key] = torch.full(
                (bsz, layer.native_draft_len - 1), layer.mask_token_id, dtype = torch.long, device = device)
        return rows

    @override
    def unload(self):
        # Captured graphs and their static buffers hold device memory of the modules being unloaded
        self._graph_sites = None
        self._noise_cache = None
        super().unload()

    def _sample_top_k(self, logits: torch.Tensor, anchor_ids: torch.Tensor, state: torch.Tensor, params: dict):
        """Left-to-right Markov walk restricted to each row's top-K base candidates: per row, a K x rank gather of
        markov_w2 instead of a full-vocabulary projection, then the confidence head on all rows in one call."""
        vocab = self.config.vocab_size
        base = logits[..., :vocab]
        bsz, rows, _ = base.shape
        k = min(self.markov_top_k, vocab)
        top_v, top_i = torch.topk(base, k, dim=-1)                                  # (b, r, k)
        if self._w2t is None:
            w2 = self.markov_w2.inner.weight                                      # (rank, vocab_padded)
            self._w2t = w2[:, :vocab].t().contiguous()                            # (vocab, rank)
        w1 = self.markov_w1.embedding.weight                                     # (vocab, rank)
        cand_w2 = self._w2t[top_i]                                                # (b, r, k, rank)
        prev = anchor_ids.reshape(bsz).to(base.device)
        out = torch.empty((bsz, rows), dtype=torch.long, device=base.device)
        marks = []
        for r in range(rows):
            m = w1[prev].to(cand_w2.dtype)                                        # (b, rank)
            marks.append(m)
            bias = torch.bmm(cand_w2[:, r], m.unsqueeze(-1)).squeeze(-1)          # (b, k)
            j = torch.argmax(top_v[:, r] + bias.float(), dim=-1, keepdim=True)
            tok = top_i[:, r].gather(1, j).squeeze(1)
            out[:, r] = tok
            prev = tok
        confidence = None
        if self.confidence is not None:
            hidden = state
            if self.config.confidence_head_with_markov:
                hidden = torch.cat((state, torch.stack(marks, dim=1).to(state.dtype)), dim=-1)
            confidence = torch.sigmoid(self.confidence.forward(hidden, params).squeeze(-1).float())
        return out, confidence

    def _confidence_function(self, params):
        if self.confidence is None:
            return None

        def project(hidden, markov_embed):
            if self.config.confidence_head_with_markov:
                hidden = torch.cat((hidden, markov_embed), dim=-1)
            logits = self.confidence.forward(hidden, params).squeeze(-1)
            return torch.sigmoid(logits.float())

        return project

    @override
    def attach_to(self, target):
        if target.loaded_tp:
            raise NotImplementedError("Qwen3DSparkModel does not support tensor-parallel targets")
        if target.config.vocab_size != self.config.vocab_size:
            raise ValueError(
                f"DSpark vocabulary size {self.config.vocab_size} does not match "
                f"target vocabulary size {target.config.vocab_size}"
            )
        if target.config.hidden_size != self.config.hidden_size:
            raise ValueError(
                f"DSpark hidden size {self.config.hidden_size} does not match "
                f"target hidden size {target.config.hidden_size}"
            )
        if not 0 <= self.config.mask_token_id < target.config.vocab_size:
            raise ValueError("DSpark mask_token_id is outside the target vocabulary")
        if any(not 0 <= layer_id < target.config.num_hidden_layers
               for layer_id in self.config.target_layer_ids):
            raise ValueError("DSpark target_layer_ids contains a layer outside the target model")
        super().attach_to(target)
        # Sites recorded against an earlier target hold that target's weight addresses
        self._graph_sites = None

    @classmethod
    @override
    def get_additional_compiled_tensors(cls, config: Qwen3DSparkConfig) -> dict:
        # hidden_norm (stored in DFlashInputLayer under a key outside the fc prefix) plus the Markov tables and the
        # confidence head: raw tensors outside any Linear, copied bit for bit from the source
        tensors = dict(super().get_additional_compiled_tensors(config))
        for prefix in config.passthrough_prefixes:
            tensors.update(config.stc.list_tensors(prefix = prefix))
        return tensors


def dspark_sequential_sample(
    base_logits: torch.Tensor,
    *,
    anchor_ids: torch.Tensor,
    markov_embed_fn,
    markov_bias_fn,
    confidence_fn=None,
    position_hidden: torch.Tensor | None = None,
):
    """Sample query rows left-to-right using the previously selected token.

    The anchor is the predecessor of row zero, not an emitted output column.
    Embedding and projection are callables so production modules own placement and
    dtype while the autoregressive dependency stays independently testable.
    """
    batch, rows, _ = base_logits.shape
    previous = anchor_ids.reshape(batch).to(base_logits.device)
    output = torch.empty((batch, rows), dtype=torch.long, device=base_logits.device)
    confidence = []
    for row in range(rows):
        markov = markov_embed_fn(previous)
        bias = markov_bias_fn(markov)
        token = torch.argmax(base_logits[:, row, :] + bias.to(base_logits.dtype), dim=-1)
        output[:, row] = token
        if confidence_fn is not None:
            if position_hidden is None:
                raise ValueError("position_hidden is required when confidence_fn is supplied")
            confidence.append(confidence_fn(position_hidden[:, row, :], markov))
        previous = token
    return output, (torch.stack(confidence, dim=1) if confidence else None)


def audit_checkpoint_tensors(names):
    """Classify every official checkpoint tensor; target embedding/head are shared.

    The official checkpoint ships neither target embedding nor lm_head. ExLlama
    borrows them from the attached target model; all present checkpoint tensors
    must belong to one of the draft module keyspaces below.
    """
    names = set(names)
    draft_prefixes = (
        "fc.", "hidden_norm.", "layers.", "norm.",
        "markov_head.markov_w1.", "markov_head.markov_w2.", "confidence_head.proj.",
    )
    consumed = {name for name in names if name.startswith(draft_prefixes)}
    return {
        "consumed": consumed,
        "unconsumed": names - consumed,
        "borrowed_target": {"embed_tokens", "lm_head"},
    }
