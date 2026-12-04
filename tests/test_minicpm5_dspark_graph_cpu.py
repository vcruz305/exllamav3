"""CPU checks for the DSpark draft: solo_stream standdown (P7, EXL3_DSPARK_SOLO_STREAM) and the CUDA graph capture of the
draft round (P5, EXL3_DSPARK_GRAPH). No CUDA here: the capture is replaced by a fake that runs the function eagerly and
replays it into the same static outputs, so these tests check the keying, the static buffers, the eager fallbacks, the
nesting guard and the default-path equivalence. The recorded graphs themselves are NOT exercised by this file."""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from exllamav3 import Config, Model
from exllamav3.architecture import qwen3_dspark as q
from exllamav3.architecture.dflash import DFlashModel
from exllamav3.architecture.qwen3_dspark import Qwen3DSparkModel
from exllamav3.modules.arch_specific.dflash import DFlashInputLayer

pytestmark = pytest.mark.nogpu

REPO = Path(__file__).resolve().parents[1]

# Toy widths (same structure as the DSpark checkpoint, every dim a multiple of 128 where the quantizer needs it)
VOCAB, HIDDEN, RANK, HEAD, NQ, NKV, INTER, LAYERS = 640, 256, 32, 128, 2, 1, 256, 2
TAPS = [3, 11]
BLOCK = 7
CONFIG = {
    "architectures": ["Qwen3DSparkModel"], "attention_bias": False, "block_size": BLOCK,
    "dflash_config": {
        "attention_mode": "gqa", "confidence_head_alpha": 1.0, "confidence_head_with_markov": True,
        "enable_confidence_head": True, "markov_head_type": "vanilla", "markov_rank": RANK,
        "mask_token_id": 600, "projector_type": "dspark", "target_layer_ids": TAPS,
    },
    "draft_vocab_size": VOCAB, "dtype": "bfloat16", "eos_token_id": 2, "head_dim": HEAD,
    "hidden_act": "silu", "hidden_size": HIDDEN, "intermediate_size": INTER,
    "layer_types": ["full_attention"] * LAYERS, "max_position_embeddings": 4096, "model_type": "qwen3",
    "num_attention_heads": NQ, "num_hidden_layers": LAYERS, "num_key_value_heads": NKV, "num_target_layers": 40,
    "pad_token_id": 0, "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default", "rope_dim": HEAD},
    "sliding_window": None, "use_sliding_window": False, "vocab_size": VOCAB, "markov_rank": RANK,
    "enable_confidence_head": True, "confidence_head_with_markov": True,
}


def make_dir() -> tempfile.TemporaryDirectory:
    d = tempfile.TemporaryDirectory()
    t = {
        "fc.weight": torch.zeros(HIDDEN, HIDDEN * len(TAPS), dtype = torch.bfloat16),
        "hidden_norm.weight": torch.ones(HIDDEN, dtype = torch.bfloat16),
        "norm.weight": torch.ones(HIDDEN, dtype = torch.bfloat16),
        "markov_head.markov_w1.weight": torch.zeros(VOCAB, RANK, dtype = torch.bfloat16),
        "markov_head.markov_w2.weight": torch.zeros(VOCAB, RANK, dtype = torch.bfloat16),
        "confidence_head.proj.weight": torch.zeros(1, HIDDEN + RANK, dtype = torch.bfloat16),
        "confidence_head.proj.bias": torch.zeros(1, dtype = torch.bfloat16),
    }
    for i in range(LAYERS):
        p = f"layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            t[p + n + ".weight"] = torch.ones(HIDDEN, dtype = torch.bfloat16)
        for n in ("q_norm", "k_norm"):
            t[p + "self_attn." + n + ".weight"] = torch.ones(HEAD, dtype = torch.bfloat16)
        for n, shape in (("q_proj", (NQ * HEAD, HIDDEN)), ("k_proj", (NKV * HEAD, HIDDEN)),
                         ("v_proj", (NKV * HEAD, HIDDEN)), ("o_proj", (HIDDEN, NQ * HEAD))):
            t[p + "self_attn." + n + ".weight"] = torch.zeros(*shape, dtype = torch.bfloat16)
        t[p + "mlp.gate_proj.weight"] = torch.zeros(INTER, HIDDEN, dtype = torch.bfloat16)
        t[p + "mlp.up_proj.weight"] = torch.zeros(INTER, HIDDEN, dtype = torch.bfloat16)
        t[p + "mlp.down_proj.weight"] = torch.zeros(HIDDEN, INTER, dtype = torch.bfloat16)
    save_file(t, os.path.join(d.name, "model.safetensors"))
    with open(os.path.join(d.name, "config.json"), "w") as f:
        json.dump(CONFIG, f)
    return d


def real_model():
    d = make_dir()
    try:
        return Model.from_config(Config.from_directory(d.name))
    finally:
        d.cleanup()


# --------------------------------------------------------------------------------------------------------------------
# Fakes: a target with a device embedding and an lm_head, Markov tables, a confidence head, a capture recorder
# --------------------------------------------------------------------------------------------------------------------

V, H, R, ROWS = 37, 8, 4, BLOCK


class FakeEmbedding:
    def __init__(self, seed, prefer_cpu = False):
        torch.manual_seed(seed)
        self.embedding = nn.Embedding(V, H)
        self.caps = {"prefer_cpu": prefer_cpu}

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params, out_dtype = None):
        return self.embedding(x)


class FakeLMHead:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(H, V, generator = g)

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params, out_dtype = None):
        return x.float() @ self.W


class FakeLinear:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, x, params, out_dtype = None):
        return x @ self.weight.t()


class FakeBlock:
    """A draft layer stand-in: its output depends on the block table and the lengths, so a replay with new device
    inputs must change the result."""

    def __init__(self):
        self.caps = {}

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params):
        bt = params["block_table"].float().sum()
        cs = params["cache_seqlens"].float().sum()
        return x * 0.5 + bt * 0.01 + cs * 0.1


def _copy_into(dst, src):
    # the real replay writes device memory without Python-side autograd bookkeeping: match it under inference mode
    if dst is None:
        return
    if isinstance(dst, tuple):
        for d, s in zip(dst, src):
            _copy_into(d, s)
        return
    with torch.inference_mode():
        dst.copy_(src)


class FakeCapture:
    """Stands in for q._capture_graph: records the call, runs fn once as the 'capture', and replays by rerunning fn
    into the same output tensors."""

    def __init__(self, monkeypatch):
        self.captures = 0
        self.replays = 0
        monkeypatch.setattr(q, "_capture_graph", self._capture)
        monkeypatch.setattr(q, "_device_graph_ok", lambda device: True)

    def _capture(self, fn, inputs):
        self.captures += 1
        out = fn(*inputs)

        def replay():
            self.replays += 1
            _copy_into(out, fn(*inputs))

        return SimpleNamespace(replay = replay), out


def build_head_model(top_k = 5, seed = 0):
    """A Qwen3DSparkModel with its heads and target faked (object.__new__ so no weights are needed)."""
    target = SimpleNamespace(modules = [FakeEmbedding(seed), FakeLMHead(seed + 1)], logit_layer_idx = 1)
    g = torch.Generator().manual_seed(seed + 2)
    m = object.__new__(Qwen3DSparkModel)
    m.config = SimpleNamespace(vocab_size = V, sample_from_anchor = True,
                               confidence_head_with_markov = True, hidden_size = H)
    m.attached_model = lambda: target
    m.markov_top_k = top_k
    m.draft_conf_threshold = 0.5
    m._w2t = None
    m.markov_w1 = SimpleNamespace(embedding = nn.Embedding(V, R), forward = None)
    m.markov_w2 = SimpleNamespace(inner = SimpleNamespace(weight = torch.randn(R, V, generator = g)))
    m.confidence = FakeLinear(torch.randn(1, H + R, generator = g))
    m.target = target
    return m


def head_inputs(batch, rows, seed):
    g = torch.Generator().manual_seed(seed)
    state = torch.randn(batch, rows, H, generator = g)
    anchor = torch.randint(0, V, (batch,), generator = g)
    return state, anchor


def eager_reference(m, state, anchor):
    lm = m.target.modules[1]
    logits = lm.forward(lm.prepare_for_device(state, {}), {}).float()
    return m._sample_top_k(logits, anchor, state, {})


def expected_len(conf, threshold):
    keep = conf >= threshold
    return int(torch.cumprod(keep.to(torch.int32), dim = -1).sum(dim = -1).max().item())


# --------------------------------------------------------------------------------------------------------------------
# P7: solo_stream
# --------------------------------------------------------------------------------------------------------------------

def test_solo_stream_defaults_off(monkeypatch):
    monkeypatch.delenv("EXL3_DSPARK_SOLO_STREAM", raising = False)
    assert real_model().solo_stream is False


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False), ("", False), ("true", False)])
def test_solo_stream_env_sets_the_attribute_the_generator_reads(monkeypatch, value, expected):
    monkeypatch.setenv("EXL3_DSPARK_SOLO_STREAM", value)
    m = real_model()
    assert m.solo_stream is expected
    # Generator.__init__ derives dense_draft from this attribute (generator.py:486-487)
    assert bool(getattr(m, "dense_context", False) or getattr(m, "solo_stream", False)) is expected


def test_solo_stream_standdown_contract_is_in_the_generator_and_job_code():
    gen = (REPO / "exllamav3/generator/generator.py").read_text(encoding = "utf8")
    job = (REPO / "exllamav3/generator/job.py").read_text(encoding = "utf8")
    page = (REPO / "exllamav3/generator/pagetable.py").read_text(encoding = "utf8")
    # generator: a dense/solo drafter stands down with several jobs; the draft pages then take nodraft
    assert 'getattr(self.draft_model, "solo_stream", False)' in gen
    assert "if self._dense_off and self.dflash_draft:" in gen
    assert "seq.allocated_pages[min(seq.kv_position // PAGE_SIZE" in gen
    # job: prefix reuse of pages written while the drafter stood down
    assert 'elif getattr(self.generator.draft_model, "solo_stream", False):' in job
    assert "nodraft" in page
    # the standdown writes only these attributes on the draft model (no helper methods are required)
    assert "self.draft_model.ctx_seq = None" in gen and "self.draft_model._ctx_len = 0" in gen


def test_solo_stream_model_accepts_the_standdown_writes(monkeypatch):
    monkeypatch.setenv("EXL3_DSPARK_SOLO_STREAM", "1")
    m = real_model()
    assert m.caps["dflash_draft"] is True and m.caps.get("attach_target") is True
    m.ctx_seq = None
    m._ctx_len = 0
    assert m.solo_stream is True


# --------------------------------------------------------------------------------------------------------------------
# P5: flags and the nesting guard
# --------------------------------------------------------------------------------------------------------------------

def test_graph_flags_default_off(monkeypatch):
    monkeypatch.delenv("EXL3_DSPARK_GRAPH", raising = False)
    monkeypatch.delenv("EXL3_GRAPHS", raising = False)
    m = real_model()
    assert m.graph_enabled is False and m.block_graph_enabled is False


@pytest.mark.parametrize("cpp, graph, block", [
    (None, "1", False),   # C++ graphs on (CUDA default): the head may replay, the backbone must not nest
    ("1", "1", False),
    ("0", "1", True),     # C++ graphs off: the backbone capture is safe
    ("0", "0", False),
])
def test_block_capture_needs_the_cpp_graphs_off(monkeypatch, cpp, graph, block):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    if cpp is None:
        monkeypatch.delenv("EXL3_GRAPHS", raising = False)
    else:
        monkeypatch.setenv("EXL3_GRAPHS", cpp)
    monkeypatch.setenv("EXL3_DSPARK_GRAPH", graph)
    m = real_model()
    assert m.graph_enabled is (graph == "1")
    assert m.block_graph_enabled is block


def test_cpp_graph_mirror_matches_graph_cu(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    for env, disabled in ((None, False), ("", False), ("0", True), ("1", False), ("00", True), ("x0", False)):
        if env is None:
            monkeypatch.delenv("EXL3_GRAPHS", raising = False)
        else:
            monkeypatch.setenv("EXL3_GRAPHS", env)
        assert q._cpp_graphs_disabled() is disabled, env
    # ROCm: graphs are off unless EXL3_GRAPHS=1 (graph.cu graphs_disabled)
    monkeypatch.setattr(torch.version, "hip", "6.0", raising = False)
    monkeypatch.delenv("EXL3_GRAPHS", raising = False)
    assert q._cpp_graphs_disabled() is True
    monkeypatch.setenv("EXL3_GRAPHS", "1")
    assert q._cpp_graphs_disabled() is False


def test_graph_sites_never_run_on_cpu_tensors(monkeypatch):
    # Without the device gate (the default on this host), the head uses the eager path and never captures
    cap = {"n": 0}
    monkeypatch.setattr(q, "_capture_graph", lambda fn, inputs: cap.__setitem__("n", cap["n"] + 1))
    m = build_head_model()
    m.graph_enabled = True
    state, anchor = head_inputs(1, ROWS, 1)
    params = {"dspark_anchor_ids": anchor, "dspark_rows": ROWS}
    m.sample_from_state(state, params)
    assert cap["n"] == 0


# --------------------------------------------------------------------------------------------------------------------
# P5: head chain (lm_head + top-K Markov walk + confidence)
# --------------------------------------------------------------------------------------------------------------------

def test_head_eager_path_matches_the_reference_chain(monkeypatch):
    monkeypatch.setattr(q, "_capture_graph", lambda *a: (_ for _ in ()).throw(AssertionError("captured")))
    m = build_head_model()
    state, anchor = head_inputs(1, ROWS, 3)
    params = {"dspark_anchor_ids": anchor, "dspark_rows": ROWS}
    sampled = m.sample_from_state(state, params)
    ref_ids, ref_conf = eager_reference(m, state, anchor)
    assert torch.equal(sampled, ref_ids)
    assert torch.equal(params["draft_conf"], ref_conf)
    assert params["draft_confidence_len"] == expected_len(ref_conf, 0.5)


def test_head_graph_matches_eager_and_captures_once(monkeypatch):
    cap = FakeCapture(monkeypatch)
    m = build_head_model()
    m.graph_enabled = True
    outs = []
    for step in range(5):
        state, anchor = head_inputs(1, ROWS, 10 + step)
        params = {"dspark_anchor_ids": anchor, "dspark_rows": ROWS}
        sampled = m.sample_from_state(state, params)
        ref_ids, ref_conf = eager_reference(m, state, anchor)
        assert torch.equal(sampled, ref_ids), step
        assert torch.equal(params["draft_conf"], ref_conf), step
        assert params["draft_confidence_len"] == expected_len(ref_conf, 0.5), step
        outs.append(sampled)
    # two warm-up calls run eagerly, the third captures, the last two replay
    assert cap.captures == 1 and cap.replays == 2
    assert len(m._graph_sites) == 1
    # the outputs of the replayed calls are the same static buffer
    assert outs[3].data_ptr() == outs[4].data_ptr()


def test_head_graph_keys_on_shape_and_the_site_table_is_bounded(monkeypatch):
    cap = FakeCapture(monkeypatch)
    m = build_head_model()
    m.graph_enabled = True
    for rows, batch in ((ROWS, 1), (3, 1), (ROWS, 2)):
        for step in range(3):
            state, anchor = head_inputs(batch, rows, 20 + step)
            params = {"dspark_anchor_ids": anchor, "dspark_rows": rows}
            sampled = m.sample_from_state(state, params)
            assert torch.equal(sampled, eager_reference(m, state, anchor)[0])
    assert cap.captures == 3 and len(m._graph_sites) == 3

    monkeypatch.setattr(q, "MAX_GRAPH_SITES", 3)
    state, anchor = head_inputs(1, 5, 99)
    params = {"dspark_anchor_ids": anchor, "dspark_rows": 5}
    sampled = m.sample_from_state(state, params)
    assert torch.equal(sampled, eager_reference(m, state, anchor)[0])
    assert cap.captures == 3, "a full site table falls back to the eager head"


def test_head_graph_confidence_cut_is_read_after_replay(monkeypatch):
    FakeCapture(monkeypatch)
    m = build_head_model()
    m.graph_enabled = True
    for step in range(4):
        state, anchor = head_inputs(1, ROWS, 40 + step)
        for thr in (0.2, 0.5, 0.9):
            params = {"dspark_anchor_ids": anchor, "dspark_rows": ROWS, "dspark_conf_threshold": thr}
            m.sample_from_state(state, params)
            _, ref_conf = eager_reference(m, state, anchor)
            assert params["draft_confidence_len"] == expected_len(ref_conf, thr)


def test_head_helpers_contain_no_host_reads():
    # The captured functions must not read the device (no .item(), .tolist(), .cpu(), .numpy() in their bodies)
    banned = {"item", "tolist", "cpu", "numpy"}
    for fn in (Qwen3DSparkModel._sample_top_k, Qwen3DSparkModel._draft_inputs, Qwen3DSparkModel._mask_rows,
               Qwen3DSparkModel._block_forward):
        assert not (banned & set(fn.__code__.co_names)), fn.__name__


def test_static_graph_runs_warmup_then_captures_then_replays(monkeypatch):
    calls = {"fn": 0, "capture": 0, "replay": 0}

    def fn(x):
        calls["fn"] += 1
        return x * 2.0

    def fake_capture(f, inputs):
        calls["capture"] += 1
        out = f(*inputs)

        def replay():
            calls["replay"] += 1
            _copy_into(out, f(*inputs))

        return SimpleNamespace(replay = replay), out

    monkeypatch.setattr(q, "_capture_graph", fake_capture)
    site = q._StaticGraph(fn, (torch.zeros(3),), torch.device("cpu"))
    raw, values = [], []
    for i in range(5):
        out = site(torch.full((3,), float(i)))
        raw.append(out)
        values.append(out.clone())          # outputs are static after the capture: read each call's value now
    for i, v in enumerate(values):
        assert torch.equal(v, torch.full((3,), 2.0 * i)), i
    assert calls == {"fn": 2 + 1 + 2, "capture": 1, "replay": 2}   # 2 warm-up, the capture run, 2 replays
    assert raw[2] is raw[3] is raw[4], "the captured calls return the same static output buffer"


# --------------------------------------------------------------------------------------------------------------------
# P5 / eager: draft input layer (noise rows) and backbone
# --------------------------------------------------------------------------------------------------------------------

def make_input_layer(target, scale = 1.0, mask_embedding = None, device = None):
    layer = object.__new__(DFlashInputLayer)
    layer.attached_model = lambda: target
    layer.native_draft_len = BLOCK
    layer.mask_token_id = 600 % V
    layer.input_embedding_scale = scale
    layer.mask_embedding = mask_embedding
    layer.device = device or torch.device("cpu")
    return layer


@pytest.mark.parametrize("scale, with_mask_embedding", [(1.0, False), (2.5, True)])
def test_draft_inputs_match_dflash_input_layer(scale, with_mask_embedding):
    emb = FakeEmbedding(7)
    target = SimpleNamespace(modules = [emb], loaded_tp = False)
    mask_emb = torch.linspace(-1, 1, H) if with_mask_embedding else None
    layer = make_input_layer(target, scale, mask_emb)
    m = object.__new__(Qwen3DSparkModel)
    m.input_layer = layer
    ids = torch.tensor([[5], [11]])
    ref = DFlashInputLayer.forward(layer, ids, {})
    got = m._draft_inputs(ids, {})
    assert got.shape == ref.shape == (2, BLOCK, H)
    assert torch.equal(got, ref)


def test_mask_rows_are_allocated_once_per_batch(monkeypatch):
    target = SimpleNamespace(modules = [FakeEmbedding(7)], loaded_tp = False)
    m = object.__new__(Qwen3DSparkModel)
    m.input_layer = make_input_layer(target)
    allocs = {"n": 0}
    real_full = torch.full

    def counting_full(*a, **k):
        allocs["n"] += 1
        return real_full(*a, **k)

    monkeypatch.setattr(torch, "full", counting_full)
    for _ in range(4):
        m._draft_inputs(torch.tensor([[5]]), {})
    assert allocs["n"] == 1
    m._draft_inputs(torch.tensor([[5], [6]]), {})
    assert allocs["n"] == 2
    rows = m._mask_rows(1, torch.device("cpu"), m.input_layer)
    assert rows.shape == (1, BLOCK - 1) and bool((rows == 600 % V).all())


def block_model(monkeypatch, *, emb_prefer_cpu = False):
    target = SimpleNamespace(modules = [FakeEmbedding(7, prefer_cpu = emb_prefer_cpu), FakeLMHead(8)],
                             logit_layer_idx = 1, loaded_tp = False)
    m = object.__new__(Qwen3DSparkModel)
    m.input_layer = make_input_layer(target)
    m.modules = [m.input_layer, FakeBlock(), FakeBlock()]
    m.fwd_end_idx = len(m.modules)

    def prepare_inputs(input_ids, params):
        params["dspark_anchor_ids"] = input_ids[:, -1]
        return input_ids

    m.prepare_inputs = prepare_inputs
    monkeypatch.setattr(q, "advance_recurrent_states", lambda *a: None)
    return m


DRAFT_CACHE = object()      # one draft cache for the whole run, as in the generator (sites are keyed by its identity)


def block_call(seed, width):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (1, 1), generator = g)
    bt = torch.randint(0, 9, (1, width), generator = g, dtype = torch.int32)
    cs = torch.randint(1, 50, (1,), generator = g, dtype = torch.int32)
    return ids, {"attn_mode": "flash_attn", "block_table": bt, "cache": DRAFT_CACHE, "cache_seqlens": cs}


def test_block_eager_default_never_captures(monkeypatch):
    cap = FakeCapture(monkeypatch)
    m = block_model(monkeypatch)
    ids, params = block_call(1, 16)
    out = m.forward(ids, params)
    assert out.shape == (1, BLOCK, H)
    assert cap.captures == 0 and m._graph_sites is None


def test_block_graph_matches_eager_and_keys_on_block_table_width(monkeypatch):
    cap = FakeCapture(monkeypatch)
    m = block_model(monkeypatch)
    m.graph_enabled = True
    m.block_graph_enabled = True
    for width in (16, 16, 16, 16, 32, 32, 32):
        for step in range(3):
            ids, params = block_call(100 + step + width, width)
            ref_params = dict(params)
            ref = m._block_forward(ids.clone(), ref_params)
            out = m.forward(ids, params)
            assert torch.allclose(out, ref, atol = 0, rtol = 0), (width, step)
            # the head reads the anchor of this call from the static ids buffer
            assert torch.equal(params["dspark_anchor_ids"], ids[:, -1])
    assert cap.captures == 2 and len(m._graph_sites) == 2
    # width 16: 12 calls = 2 warm-up + 1 capture + 9 replays; width 32: 9 calls = 2 + 1 + 6 replays
    assert cap.replays == 9 + 6


def test_block_graph_replays_new_device_inputs(monkeypatch):
    FakeCapture(monkeypatch)
    m = block_model(monkeypatch)
    m.graph_enabled = m.block_graph_enabled = True
    outs = []
    for seed in (1, 2, 3, 4):
        ids, params = block_call(seed, 16)
        outs.append(m.forward(ids, params).clone())
    assert not torch.equal(outs[2], outs[3]), "a replay must see the new block table and lengths"


def test_block_graph_stays_off_without_cpp_graphs_off_or_device_embedding(monkeypatch):
    cap = FakeCapture(monkeypatch)
    m = block_model(monkeypatch)
    m.graph_enabled = True
    m.block_graph_enabled = False            # EXL3_GRAPHS unset or 1: the draft attention's C++ graphs would nest
    ids, params = block_call(5, 16)
    m.forward(ids, params)
    assert cap.captures == 0

    m2 = block_model(monkeypatch, emb_prefer_cpu = True)   # quantized (host-looked-up) embedding
    m2.graph_enabled = m2.block_graph_enabled = True
    ids, params = block_call(6, 16)
    m2.forward(ids, params)
    assert cap.captures == 0


def test_unload_drops_the_graph_sites_and_mask_cache(monkeypatch):
    FakeCapture(monkeypatch)
    m = build_head_model()
    m.graph_enabled = True
    state, anchor = head_inputs(1, ROWS, 60)
    for _ in range(3):
        m.sample_from_state(state, {"dspark_anchor_ids": anchor, "dspark_rows": ROWS})
    assert m._graph_sites
    monkeypatch.setattr(DFlashModel, "unload", lambda self: None)
    m.unload()
    assert m._graph_sites is None and m._noise_cache is None
