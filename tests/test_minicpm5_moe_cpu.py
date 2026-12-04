"""CPU checks for the MiniCPM5 MoE trunk and the EXL3_DS3_ROUTER_FP32 router path: config reading, module layout
and the Python router. No weights are loaded and no CUDA kernels run (the kernel bridge is stubbed under CPU-only runs)."""
import contextlib
import json
import os
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from exllamav3 import Config, Model
from exllamav3.architecture.architectures import ARCHITECTURES
from exllamav3.architecture.minicpm5_moe import MiniCPM5MoEModel
from exllamav3.modules import BlockSparseMLP, GatedMLP, TransformerBlock
from exllamav3.modules import block_sparse_mlp_routing as routing

pytestmark = pytest.mark.nogpu

# Keys of the published 5.03 / 2.86 trunk config.json that matter here; the reader defaults cover the rest
PUBLISHED = {
    "architectures": ["MiniCPM5MoEForCausalLM"],
    "model_type": "minicpm5_moe",
    "hidden_size": 2048,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "num_hidden_layers": 28,
    "intermediate_size": 8192,
    "moe_intermediate_size": 512,
    "n_routed_experts": 160,
    "n_shared_experts": 1,
    "num_experts_per_tok": 16,
    "first_k_dense_replace": 1,
    "routed_scaling_factor": 3.66,
    "use_gated_attention": True,
    "vocab_size": 130560,
    "max_position_embeddings": 524288,
    "rope_theta": 5000000,
    "rope_scaling": None,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
}

TOY = {
    **PUBLISHED,
    "hidden_size": 256, "intermediate_size": 512, "moe_intermediate_size": 128,
    "num_attention_heads": 2, "num_key_value_heads": 1, "num_hidden_layers": 3,
    "n_routed_experts": 4, "num_experts_per_tok": 2, "vocab_size": 640, "max_position_embeddings": 4096,
}


@contextlib.contextmanager
def config_dir(cfg: dict):
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
        yield d


def test_registered_under_its_arch_string():
    assert ARCHITECTURES["MiniCPM5MoEForCausalLM"]["model_class"] is MiniCPM5MoEModel


def test_published_config_defaults():
    with config_dir(PUBLISHED) as d:
        cfg = Config.from_directory(d)
    assert cfg.head_dim == 128  # hidden_size // num_attention_heads would be 64
    assert cfg.use_gated_attention
    assert cfg.num_experts == 160 and cfg.num_experts_per_tok == 16 and cfg.num_shared_experts == 1
    assert cfg.routed_scaling_factor == 3.66 and cfg.first_k_dense_replace == 1
    assert cfg.rope_settings.rope_theta == 5000000.0 and cfg.rope_settings.rope_scaling is None
    with config_dir({**PUBLISHED, "use_qk_norm": True}) as d:  # the trunk ships no per-head QK norm tensors
        with pytest.raises(ValueError, match = "use_qk_norm"):
            Config.from_directory(d)


def test_norm_topk_prob_absent_is_true_and_false_is_refused():
    with config_dir(TOY) as d:  # the DS3 kernel always normalises, so absent (default True) is the supported case
        Config.from_directory(d)
    with config_dir({**TOY, "norm_topk_prob": False}) as d:
        with pytest.raises(ValueError, match = "norm_topk_prob"):
            Config.from_directory(d)


def test_toy_model_layout():
    with config_dir(TOY) as d:
        model = Model.from_config(Config.from_directory(d))
    blocks = [m for m in model.modules if isinstance(m, TransformerBlock)]
    assert len(blocks) == 3
    dense, moe = blocks[0].mlp, blocks[1].mlp
    assert isinstance(dense, GatedMLP) and dense.key == "model.layers.0.mlp"
    assert isinstance(moe, BlockSparseMLP) and moe.router_type == "ds3"
    assert (moe.n_group, moe.topk_group, moe.num_experts, moe.num_experts_per_tok) == (1, 1, 4, 2)
    assert moe.routing_gate.key == "model.layers.1.mlp.gate"
    assert moe.e_score_correction_bias_key == "gate.e_score_correction_bias"
    assert moe.gates[0].key == "model.layers.1.mlp.experts.0.gate_proj"
    assert moe.downs[3].key == "model.layers.1.mlp.experts.3.down_proj"
    assert isinstance(moe.shared_experts, GatedMLP)
    assert moe.shared_experts.key == "model.layers.1.mlp.shared_experts"
    attn = blocks[1].attn
    assert attn.interleaved_gate and attn.q_proj.out_features == 2 * 2 * 128  # per head [q | gate]
    assert model.modules[model.logit_layer_idx].key == "lm_head"
    assert model.logit_layer_idx == len(model.modules) - 1


@pytest.mark.parametrize("bsz", [1, 3])
def test_ds3_router_fp32_projects_in_fp32(bsz, monkeypatch):
    # EXL3_DS3_ROUTER_FP32=1: the logits handed to the selection kernel are y.float() @ gate.float() for every row count,
    # and the single-row half-gate GEMV is bypassed
    E, K, H = 6, 2, 8
    gen = torch.Generator().manual_seed(0)
    gate = torch.randn(H, E, generator = gen).half()
    cfg = SimpleNamespace(
        num_experts = E, num_experts_per_tok = K, gate_tensor = gate, gate_tensor_f32 = None,
        e_score_correction_bias = torch.randn(E, generator = gen), e_score_bias_f32 = None,
        router_logits_f32_bsz1 = None, selected_experts_bsz1 = torch.zeros(1, K, dtype = torch.long),
        routing_weights_bsz1 = torch.zeros(1, K, dtype = torch.half), routed_scaling_factor = 3.66,
        n_group = 1, topk_group = 1, logits_dtype = torch.half,
    )
    y = torch.randn(bsz, H, generator = gen).half()
    seen = []
    kernel = mock.MagicMock(side_effect = lambda logits, bias, sel, w, *rest: seen.append(logits.clone()))
    gemv = mock.MagicMock()
    monkeypatch.setattr(routing, "DS3_ROUTER_FP32", True)
    monkeypatch.setattr(routing.ext, "routing_ds3_group", kernel, raising = False)
    monkeypatch.setattr(routing.ext, "routing_gemv_f32", gemv, raising = False)

    routing.routing_ds3(bsz, cfg, y, {})

    assert len(seen) == 1 and seen[0].dtype == torch.float32
    assert torch.allclose(seen[0], y.float() @ gate.float(), atol = 1e-5)
    assert not gemv.called
