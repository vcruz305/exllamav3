"""Qwen4MoeConfig parses the pinned Qwen/Qwen4-35B-A3B config.json, and the architecture is registered (CPU only)."""

import json
import os
import shutil

import pytest

from _stubs import install as _install_stubs

_install_stubs()  # CPU hosts have no exllamav3_ext / triton; see _stubs.py

from exllamav3.architecture.architectures import ARCHITECTURES  # noqa: E402
from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel  # noqa: E402
from exllamav3.architecture.qwen4_moe import Qwen4MoeConfig, Qwen4MoeModel  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "Qwen4-35B-A3B.config.json")
pytestmark = pytest.mark.nogpu


@pytest.fixture
def model_dir(tmp_path):
    shutil.copy(FIXTURE, tmp_path / "config.json")
    return str(tmp_path)


def _raw():
    with open(FIXTURE, encoding="utf8") as f:
        return json.load(f)


def test_architecture_registered_and_qwen4_exp_untouched():
    moe = ARCHITECTURES["Qwen4MoeForConditionalGeneration"]
    assert moe["config_class"] is Qwen4MoeConfig
    assert moe["model_class"] is Qwen4MoeModel
    assert ARCHITECTURES["Qwen4ExpForConditionalGeneration"]["model_class"] is Qwen4ExpModel
    assert Qwen4ExpConfig.text_model_class() is Qwen4ExpModel
    assert Qwen4MoeConfig.text_model_class() is Qwen4MoeModel


def test_text_geometry(model_dir):
    c = Qwen4MoeConfig(model_dir)
    assert c.architecture == "Qwen4MoeForConditionalGeneration"
    expected = dict(
        hidden_size=2048, num_hidden_layers=40, num_q_heads=16, num_kv_heads=2, head_dim=256,
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, full_attention_interval=4,
        num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
        shared_expert_intermediate_size=512, hc_mult=4, vocab_size=248320,
        max_position_embeddings=1048576, rms_norm_eps=1e-6, output_gate_type="sigmoid",
        image_token_id=248056,
    )
    for name, value in expected.items():
        assert getattr(c, name) == value, name


def test_layer_types_are_the_full_attention_every_fourth_layer(model_dir):
    c = Qwen4MoeConfig(model_dir)
    want = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
    assert list(c.layer_types) == want
    assert list(c.layer_types) == _raw()["text_config"]["layer_types"]
    full = [i for i, t in enumerate(c.layer_types) if t == "full_attention"]
    assert full == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def test_qsa_indexer_fields(model_dir):
    # The task brief said index_n_heads=32. The pinned config says indexer_n_heads=4; the config wins.
    c = Qwen4MoeConfig(model_dir)
    assert c.indexer_n_heads == 4
    assert c.indexer_kv_heads == 1
    assert c.indexer_head_dim == 128
    assert c.indexer_budget == 2048
    assert c.indexer_compress_ratio == 4


def test_ple_and_ngram_fields(model_dir):
    c = Qwen4MoeConfig(model_dir)
    assert c.ple_layer_ids == [2]  # 1-based: decoder layer index 1
    assert c.ple_embed_dim == 2048
    assert c.ple_conv_kernel_size == 4
    assert c.ngram_size == 3
    assert c.heads_per_ngram == 8
    assert c.ple_eos_token_id == 248044
    # the n-gram row width is ple_embed_dim / heads: 2048 / 16 = 128 for qwen4_moe
    heads = (c.ngram_size - 1) * c.heads_per_ngram
    assert c.ple_embed_dim // heads == 128


def test_mtp_and_vision(model_dir):
    c = Qwen4MoeConfig(model_dir)
    assert c.mtp_num_hidden_layers == 1
    raw = _raw()["text_config"]
    assert raw["mtp"]["layer_types"] == ["full_attention"]
    assert raw["mtp_num_hidden_layers"] == 1
    v = _raw()["vision_config"]
    assert (v["depth"], v["out_hidden_size"], v["hidden_size"], v["spatial_merge_size"],
            v["temporal_patch_size"], v["deepstack_visual_indexes"]) == (27, 2048, 1152, 2, 2, [])


def test_wrong_architecture_is_rejected(model_dir, tmp_path):
    # Config.__init__ asserts the architecture string: the two families must not accept each other
    with pytest.raises(AssertionError):
        Qwen4ExpConfig(model_dir)
    other = tmp_path / "flash"
    other.mkdir()
    raw = _raw()
    raw["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    with open(other / "config.json", "w", encoding="utf8") as f:
        json.dump(raw, f)
    with pytest.raises(AssertionError):
        Qwen4MoeConfig(str(other))
