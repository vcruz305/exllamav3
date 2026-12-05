from __future__ import annotations

from .qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel

# Qwen/Qwen4-35B-A3B (HF model_type "qwen4_moe", architecture Qwen4MoeForConditionalGeneration).
#
# Same trunk code path as the qwen4_exp (Qwen3.8-Flash-Next) family: gated-residual hyper-connections,
# QSA full attention, sigmoid-gated GDN output norm, PLE / hashed n-gram layer at trunk index 1, combine-less
# mixer, and an MTP head of one full-attention block. What differs is the config:
#   - 256 routed experts, top-8, moe_intermediate_size 512, shared expert 512
#   - ple_embed_dim 2048 over 16 hash heads, so the n-gram row is 128 wide (ROW_DIM 160 is Flash-Next's)
#   - 40 layers, hidden 2048, vocab 248320, output_gate_type "sigmoid"
# Parsed config is checked by tests/qwen4_moe/test_config_parse_cpu.py against the pinned config.json.


class Qwen4MoeConfig(Qwen4ExpConfig):
    arch_string = "Qwen4MoeForConditionalGeneration"

    @classmethod
    def text_model_class(cls):
        return Qwen4MoeModel


class Qwen4MoeModel(Qwen4ExpModel):
    config_class = Qwen4MoeConfig

    # DFlash2 taps: RadixArk/Qwen4-35B-A3B-Dflash2 reads the attention input of layer id + 1 (the attn_hc mix), not
    # the output of layer id. qwen4_exp does not inherit this and keeps its layer outputs
    dflash2_tap_site = "attn_input"
