"""Qwen4-35B-A3B DFlash2 wiring (CPU only).

- RadixArk/Qwen4-35B-A3B-Dflash2 parses as shipped (DFlash2Config) and its drafter builds.
- Its taps are the attention input of layer target_layer_id + 1 (layers 20, 24, 28, 32, 36): the collapsed
  attn_hc mix the attention site reads. Exactly those layers export it, as a copy taken before the attention
  runs, the block's result is unchanged, and the drafter's slots follow target_layer_ids.
- Targets that declare no tap site (qwen4_exp and the other DFlash2 targets) keep their layer-output taps.
- The drafter's sample path runs against a Qwen4Moe-shaped LM head, with and without a sparse head.

The stand-in mixers implement the GatedResidual / HyperConnection site calls (mix_norm, apply_) with a weighted
collapse computed here; the real mixer math runs on GPU.
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch

from _stubs import install as _install_stubs

_install_stubs()  # CPU hosts have no exllamav3_ext / triton; see _stubs.py

from exllamav3.architecture.dflash2 import DFlash2Config, DFlash2Model  # noqa: E402
from exllamav3.architecture.qwen4_exp import Qwen4ExpModel  # noqa: E402
from exllamav3.architecture.qwen4_moe import Qwen4MoeModel  # noqa: E402
from exllamav3.modules import Linear, Module  # noqa: E402
from exllamav3.modules.transformer import TransformerBlock  # noqa: E402

pytestmark = pytest.mark.nogpu

# RadixArk/Qwen4-35B-A3B-Dflash2 config.json as published (test_radixark_config_matches_the_cached_checkpoint
# compares it with the Hugging Face cache copy when that is present)
RADIXARK_CONFIG = """{
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": [
    "DFlash2DraftModel"
  ],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {
    "format": "sglang",
    "version": 1,
    "converter_version": 1,
    "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"
  },
  "dtype": "bfloat16"
}
"""

SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/"
    "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json"
)

LAYER_OUTPUT_TAPS = {19, 23, 27, 31, 35}
ATTN_INPUT_TAPS = [20, 24, 28, 32, 36]   # target_layer_ids + 1, in slot order
H, D = 4, 32                             # streams and hidden width of the stand-in blocks (4 and 2048 on the target)


@pytest.fixture
def radixark_dir(tmp_path):
    with open(tmp_path / "config.json", "w", encoding = "utf8") as f:
        f.write(RADIXARK_CONFIG)
    return str(tmp_path)


def _qwen4_target(cls = Qwen4MoeModel, num_hidden_layers = 40):
    """A Qwen4-35B-shaped target without weights: attach_to reads its config, its LM head and its tap site"""
    target = object.__new__(cls)
    target.loaded_tp = False
    target.config = SimpleNamespace(vocab_size = 248320, hidden_size = 2048, num_hidden_layers = num_hidden_layers)
    target.modules = [SimpleNamespace(), Linear(
        config = None, key = "lm_head", qbits_key = "head_bits", in_features = 2048, out_features = 248320,
        qmap = "block", caps = {"logits_output": True})]
    target.logit_layer_idx = 1
    return target


# ---- config and drafter ------------------------------------------------------------------------------------------

def test_radixark_config_parses_as_shipped(radixark_dir):
    c = DFlash2Config(radixark_dir)
    assert c.architecture == "DFlash2DraftModel"
    assert (c.hidden_size, c.vocab_size, c.num_hidden_layers) == (2048, 248320, 5)
    assert (c.num_q_heads, c.num_kv_heads, c.head_dim, c.intermediate_size) == (16, 2, 128, 6144)
    assert c.target_layer_ids == [19, 23, 27, 31, 35]
    assert (c.tap_shift, c.mask_token_id, c.block_size) == (0, 248077, 8)
    assert (c.conv_kernel_size, c.conv_group_size, c.selector_rank, c.selector_top_k) == (2, 16, 256, 16)
    assert c.output_multiplier == 1.0
    assert c.final_logit_softcapping == 0.0      # null in the checkpoint
    assert c.attention_value_scale == 1.0        # null in the checkpoint
    assert c.attention_sink_bias is False
    assert c.is_causal is True
    assert c.sliding_window == 2048 and c.layer_types == ["sliding_attention"] * 5
    assert c.rope_settings.rope_theta == 1e7 and c.rope_settings.partial_rotary_factor == 1.0
    assert c.rms_norm_eps == 1e-6
    assert [c.block_window(i) for i in range(5)] == [(2047, 0)] * 5


def test_radixark_config_matches_the_cached_checkpoint():
    if not os.path.exists(SNAPSHOT):
        pytest.skip("RadixArk/Qwen4-35B-A3B-Dflash2 is not in the local Hugging Face cache")
    with open(SNAPSHOT, encoding = "utf8") as f:
        assert json.load(f) == json.loads(RADIXARK_CONFIG)


def test_drafter_attaches_to_qwen4moe_at_the_attention_inputs(radixark_dir):
    drafter = DFlash2Model(DFlash2Config(radixark_dir))
    assert drafter.draft_verifier_params == {"export_state_layers": LAYER_OUTPUT_TAPS}   # until attached
    target = _qwen4_target()
    drafter.attach_to(target)
    assert drafter.tap_site == "attn_input"
    assert drafter.draft_verifier_params == {"export_attn_input_layers": set(ATTN_INPUT_TAPS)}
    assert drafter.attached_model() is target


def test_qwen4_exp_and_other_targets_keep_the_layer_output_taps(radixark_dir):
    assert not hasattr(Qwen4ExpModel, "dflash2_tap_site")
    drafter = DFlash2Model(DFlash2Config(radixark_dir))
    target = _qwen4_target(Qwen4ExpModel)
    drafter.attach_to(target)
    assert drafter.tap_site == "layer_output"
    assert drafter.draft_verifier_params == {"export_state_layers": LAYER_OUTPUT_TAPS}

    # Re-attaching to a qwen4moe target and back leaves no stale export key behind
    moe = _qwen4_target()
    drafter.attach_to(moe)
    drafter.attach_to(target)
    assert drafter.draft_verifier_params == {"export_state_layers": LAYER_OUTPUT_TAPS}


def test_attach_rejects_taps_the_target_cannot_supply(radixark_dir):
    drafter = DFlash2Model(DFlash2Config(radixark_dir))
    # Layer 36 is the attention input of the layer whose output is tapped at 35: a 36-layer target lacks it
    with pytest.raises(ValueError, match = "outside the target model"):
        drafter.attach_to(_qwen4_target(num_hidden_layers = 36))
    drafter.attach_to(_qwen4_target(num_hidden_layers = 37))
    bogus = _qwen4_target()
    bogus.dflash2_tap_site = "mid_mlp"
    with pytest.raises(ValueError, match = "tap site"):
        drafter.attach_to(bogus)


def _write_config(directory, edit):
    raw = json.loads(RADIXARK_CONFIG)
    edit(raw)
    with open(os.path.join(directory, "config.json"), "w", encoding = "utf8") as f:
        json.dump(raw, f)
    return str(directory)


def test_checkpoint_tap_site_overrides_the_target(tmp_path):
    # A checkpoint that names its own site (e.g. trained on layer outputs) keeps it on a target that declares another
    def pin(raw):
        raw["dflash_config"]["tap_site"] = "layer_output"

    drafter = DFlash2Model(DFlash2Config(_write_config(tmp_path, pin)))
    target = _qwen4_target()
    drafter.attach_to(target)
    assert drafter.tap_site == "layer_output"
    assert drafter.draft_verifier_params == {"export_state_layers": LAYER_OUTPUT_TAPS}


def test_checkpoint_tap_site_must_name_a_known_site(tmp_path):
    def bad(raw):
        raw["dflash_config"]["tap_site"] = "mid_mlp"

    with pytest.raises(AssertionError):
        DFlash2Config(_write_config(tmp_path, bad))


# ---- attention-input tap in TransformerBlock ---------------------------------------------------------------------

class _Mixer(Module):
    """Stand-in for a GatedResidual / HyperConnection site: collapses the streams with fixed weights and adds the
    sublayer output back into them, through the same calls as the real site (mix_norm, apply_)."""

    def __init__(self, key: str, seed: int, workspace: torch.Tensor | None = None):
        super().__init__(None, key, None)
        g = torch.Generator().manual_seed(seed)
        self.pre = torch.softmax(torch.randn(H, generator = g), dim = 0)
        self.post = 2.0 * torch.sigmoid(torch.randn(H, generator = g))
        # Shared by the sites of a device, like the mixers' bucketed workspaces: the next site overwrites it
        self.workspace = workspace

    def optimizer_targets(self):
        return []

    def forward(self, x, params, out_dtype = None):
        raise RuntimeError("the stand-in mixer is used through mix_norm / apply_ only")

    def collapse(self, streams: torch.Tensor) -> torch.Tensor:
        return (self.pre.view(1, 1, H, 1) * streams).sum(dim = 2)

    def mix_norm(self, streams, params, norm):
        b, s = streams.shape[:2]
        y = self.collapse(streams)
        if self.workspace is not None:
            out = self.workspace[: b * s].view(b, s, D)
            out.copy_(y)
            y = out
        else:
            y = y.half()
        return self.post.expand(b, s, H), None, y, False

    def apply_(self, x, y, post, comb, params):
        return x + post.unsqueeze(-1) * y.float().unsqueeze(-2)


class _Attention(Module):
    """Stand-in attention: records the input it was given and returns a fixed function of it"""

    def __init__(self, key: str):
        super().__init__(None, key, None)
        self.seen = []

    def optimizer_targets(self):
        return []

    def forward(self, x, params, out_dtype = None):
        self.seen.append(x.clone())
        return (x.float() * 0.5 - 0.25).half()


class _MLP(Module):

    def __init__(self, key: str):
        super().__init__(None, key, None)

    def optimizer_targets(self):
        return []

    def forward(self, x, params, out_dtype = None):
        return (x.float() * 0.125 + 1.0).half()


def _block(idx: int, workspace: torch.Tensor | None = None) -> TransformerBlock:
    return TransformerBlock(
        config = None,
        key = f"layers.{idx}",
        layer_idx = idx,
        attn_hc = _Mixer(f"layers.{idx}.attn_hc", seed = 100 + idx, workspace = workspace),
        mlp_hc = _Mixer(f"layers.{idx}.mlp_hc", seed = 900 + idx, workspace = workspace),
        attn = _Attention(f"layers.{idx}.attn"),
        mlp = _MLP(f"layers.{idx}.mlp"),
    )


def _streams(seed: int = 7, s: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, s, H, D, generator = g)


def _run(blocks, x, params):
    """Run the blocks in order. Returns the final streams and the streams each layer was given"""
    entering = {}
    for block in blocks:
        entering[block.layer_idx] = x
        x = block.forward(x, params)
    return x, entering


def test_attention_input_is_exported_at_the_tapped_layers_only():
    blocks = [_block(i) for i in range(19, 25)]
    params = {"export_attn_input_layers": {20, 24}}
    _, entering = _run(blocks, _streams(), params)
    by_layer = {b.layer_idx: b for b in blocks}
    taps = params["export_states"]
    assert len(taps) == 2
    for tap, layer in zip(taps, (20, 24)):
        block = by_layer[layer]
        assert tap.dtype == torch.half and tap.shape == (1, 3, D)
        # The exact attention input the block computed, and the collapse its mixer defines
        assert torch.equal(tap, block.attn.seen[0])
        assert torch.equal(tap, block.attn_hc.collapse(entering[layer]).half())


def test_attention_tap_is_the_start_of_the_layer_not_the_previous_output():
    b19, b20 = _block(19), _block(20)
    params = {"export_state_layers": {19}, "export_attn_input_layers": {20}}
    out19 = b19.forward(_streams(), params)
    b20.forward(out19, params)
    end19, tap20 = params["export_states"]
    # The layer-output tap of layer 19 is the stream mean after it (unchanged legacy export)
    assert torch.equal(end19, out19.mean(dim = 2).half())
    # The attention input of layer 20 is the collapse of the streams layer 20 is given. A +1 shift of the
    # layer-output tap would give the stream mean instead, which differs
    assert torch.equal(tap20, b20.attn_hc.collapse(out19).half())
    assert not torch.equal(tap20, end19)


def test_tap_survives_the_mixer_workspace_being_reused():
    workspace = torch.empty(3, D, dtype = torch.half)
    blocks = [_block(19, workspace), _block(20, workspace)]
    params = {"export_attn_input_layers": {20}}
    _run(blocks, _streams(), params)
    (tap,) = params["export_states"]
    assert torch.equal(tap, blocks[1].attn.seen[0])
    # The mlp site of layer 20 wrote over the shared workspace after the attention input was read: the case
    # a tap that aliases the workspace would fail
    assert not torch.equal(workspace.view(1, 3, D), tap)


def test_the_block_result_is_unchanged_by_the_attention_tap():
    blocks = [_block(i) for i in range(19, 25)]
    x0 = _streams()
    plain = {"export_state_layers": {19, 23}}
    tapped = {"export_state_layers": {19, 23}, "export_attn_input_layers": {20, 24}}
    out_plain, _ = _run(blocks, x0, plain)
    out_tapped, _ = _run(blocks, x0, tapped)
    assert torch.equal(out_plain, out_tapped)
    # The layer-output taps are the same in both runs, in layer order around the attention taps
    assert len(plain["export_states"]) == 2 and len(tapped["export_states"]) == 4
    assert torch.equal(tapped["export_states"][0], plain["export_states"][0])
    assert torch.equal(tapped["export_states"][2], plain["export_states"][1])


def test_prefill_return_keeps_the_attention_tap():
    block = _block(20)
    x0 = _streams()
    params = {"export_attn_input_layers": {20}, "prefill": True}
    out = block.forward(x0, params)
    assert torch.equal(out, x0)     # the prefill pass ends after attention for the last KV layer
    (tap,) = params["export_states"]
    assert torch.equal(tap, block.attn.seen[0])


def test_only_the_first_instance_of_a_layer_exports():
    block = _block(20)
    params = {"export_attn_input_layers": {20}, "layer_instance": 1}
    block.forward(_streams(), params)
    assert not params.get("export_states")


def test_no_export_keys_means_no_exports():
    params = {}
    _run([_block(19), _block(20)], _streams(), params)
    assert "export_states" not in params


# ---- drafter slots and the sample path ---------------------------------------------------------------------------

class _Identity:

    def forward(self, x, params, out_dtype = None):
        return x


def test_taps_fill_the_drafter_slots_in_target_layer_order(radixark_dir):
    blocks = [_block(i) for i in range(19, 37)]
    params = {"export_attn_input_layers": set(ATTN_INPUT_TAPS)}
    _run(blocks, _streams(), params)
    taps = params["export_states"]
    assert len(taps) == 5

    drafter = DFlash2Model(DFlash2Config(radixark_dir))
    drafter.input_layer = SimpleNamespace(device = torch.device("cpu"), proj = _Identity(), norm = _Identity())
    drafter.attn_modules = []        # no cache writes: only the projected feature is under test
    params = {}
    drafter.update_kv_from_target(list(taps), None, params)
    feats = params["target_hidden_cc"]
    assert feats.shape == (1, 3, 5 * D)
    # Slot s holds the attention input of layer target_layer_ids[s] + 1
    for slot, layer_id in enumerate(drafter.config.target_layer_ids):
        assert torch.equal(feats[..., slot * D:(slot + 1) * D], taps[ATTN_INPUT_TAPS.index(layer_id + 1)])


def test_qwen4_lm_head_has_no_sparse_head_or_draft_logits():
    head = Linear(config = None, key = "lm_head", qbits_key = "head_bits", in_features = 2048,
                  out_features = 248320, qmap = "block", caps = {"logits_output": True})
    assert head.sparse_head is None
    assert not hasattr(head, "draft_logits")


class _Head:
    """Linear-like LM head over a small vocabulary; counts its full forwards"""

    def __init__(self, vocab: int, sparse_head = None):
        self.vocab = vocab
        self.sparse_head = sparse_head
        self.calls = 0

    def prepare_for_device(self, state, params):
        return state

    def forward(self, state, params):
        self.calls += 1
        g = torch.Generator().manual_seed(3)
        return state.float() @ torch.randn(state.shape[-1], self.vocab, generator = g)


class _Selector:
    device = torch.device("cpu")
    top_k = 2

    def __init__(self):
        self.walks = []

    def walk_block(self, hidden, logits, anchor, return_confidence = False, **kwargs):
        self.walks.append(("full", tuple(logits.shape)))
        return torch.zeros((1, logits.shape[1] + 1), dtype = torch.long), None

    def walk_candidates(self, hidden, unary, cands, anchor, return_confidence = False):
        self.walks.append(("candidates", tuple(cands.shape)))
        return torch.cat([anchor[:, None], cands[..., 0]], dim = 1), None


class _SparseHead:
    """Sparse head with the methods sample_from_state uses: topk, argmax, record_probe"""

    def __init__(self, ready: bool = True):
        self.ready = ready
        self.calls = []
        self.probes = []

    def topk(self, x, k, scale = 1.0, softcap = 0.0):
        self.calls.append(("topk", tuple(x.shape)))
        rows = x.shape[1]
        return torch.zeros(1, rows, k), torch.arange(k).expand(1, rows, k)

    def argmax(self, x):
        self.calls.append(("argmax", tuple(x.shape)))
        return torch.zeros(1, x.shape[1], dtype = torch.long), torch.zeros(1, x.shape[1])

    def record_probe(self, full_ids, sparse_ids):
        self.probes.append((full_ids.clone(), sparse_ids.clone()))


def _sample(head, selector, params):
    drafter = object.__new__(DFlash2Model)
    drafter.config = SimpleNamespace(output_multiplier = 1.0, final_logit_softcapping = 0.0)
    drafter.selector = selector
    target = SimpleNamespace(loaded_tp = False, logit_layer_idx = 1,
                             modules = [SimpleNamespace(), head], config = SimpleNamespace(vocab_size = head.vocab))
    drafter.attached_model = lambda: target
    state = torch.randn(1, 3, 8, generator = torch.Generator().manual_seed(5))
    return DFlash2Model.sample_from_state(drafter, state, params)


def test_sample_uses_the_full_head_without_a_sparse_head():
    head, selector = _Head(vocab = 11), _Selector()
    out = _sample(head, selector, {"dflash2_anchor_ids": torch.tensor([[1]])})
    assert head.calls == 1
    assert selector.walks == [("full", (1, 2, 11))]      # rows 1.. of the head's logits
    assert out.shape == (1, 3)


def test_sample_ignores_a_sparse_head_that_is_not_ready():
    head, selector = _Head(vocab = 11, sparse_head = _SparseHead(ready = False)), _Selector()
    _sample(head, selector, {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": True})
    assert head.calls == 1 and selector.walks == [("full", (1, 2, 11))]


def test_sample_drafts_from_a_ready_sparse_head():
    sparse = _SparseHead()
    head, selector = _Head(vocab = 11, sparse_head = sparse), _Selector()
    out = _sample(head, selector, {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": True})
    assert head.calls == 0                               # the full head does not run for draft-only sparse rounds
    assert selector.walks == [("candidates", (1, 2, 2))]
    assert sparse.calls == [("topk", (1, 2, 8))]
    assert out.tolist() == [[1, 0, 0]]                   # [anchor, top candidate per row]


def test_sample_probe_round_records_the_sparse_pick_against_the_full_head():
    sparse = _SparseHead()
    head, selector = _Head(vocab = 11, sparse_head = sparse), _Selector()
    _sample(head, selector, {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": "probe"})
    assert head.calls == 1 and selector.walks == [("full", (1, 2, 11))]
    assert sparse.calls == [("argmax", (1, 2, 8))]
    assert len(sparse.probes) == 1 and sparse.probes[0][0].shape == (1, 2)
