"""CPU checks for the MiniCPM5 whole-forward graph (MINICPM5_GRAPH=1): eligibility, graph keying, bypasses, the static
staging contract and the record / replay state machine. CUDA graphs cannot be recorded here, so the engine tests swap
the two seams (_new_graph, _capture) for a fake graph whose recording is the callable, and the eager forward for a
fake whose outputs are pure functions of the inputs it is handed. Nothing CUDA runs."""
import json
import os
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from exllamav3 import Config, Model
from exllamav3.architecture import minicpm5_graph as mg
from exllamav3.modules import BlockSparseMLP

pytestmark = pytest.mark.nogpu

CPU = torch.device("cpu")
CUDA0 = torch.device("cuda", 0)
TOY = {
    "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe", "hidden_size": 256,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": 512,
    "moe_intermediate_size": 128, "n_shared_experts": 1, "n_routed_experts": 4, "num_experts_per_tok": 2,
    "first_k_dense_replace": 1, "num_hidden_layers": 3, "vocab_size": 640, "max_position_embeddings": 4096,
    "rope_theta": 5000000, "rope_scaling": None, "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
    "use_gated_attention": True, "hidden_act": "silu", "scoring_func": "sigmoid", "topk_method": "noaux_tc",
    "norm_topk_prob": True, "n_group": 1, "topk_group": 1, "routed_scaling_factor": 3.66,
}


class _Cache:
    """Stands in for the paged Cache: only identity matters here"""


@pytest.fixture(autouse = True)
def _reset_warnings():
    mg._WARNED.clear()
    yield
    mg._WARNED.clear()


@pytest.fixture
def toy_model():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(TOY, f)
        return Model.from_config(Config.from_directory(d))


class FakeGraph:
    made = 0

    def __init__(self):
        FakeGraph.made += 1
        self.fn = None

    def replay(self):
        assert self.fn is not None, "replay before the graph was recorded"
        self.fn()


def fake_capture(graph, fn):
    graph.fn = fn      # recording stores the callable; replay runs it, as a graph replays the recorded kernels


@pytest.fixture
def graphs(monkeypatch):
    FakeGraph.made = 0
    monkeypatch.setattr(mg, "_new_graph", FakeGraph)
    monkeypatch.setattr(mg, "_capture", fake_capture)
    return FakeGraph


class FakeForward:
    """Stands in for the eager Model.forward. Logits and exported taps are functions of the inputs it reads, so a
    stale staged buffer shows up as a wrong output. It also records the addresses it was handed."""
    V, H = 5, 3

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, params):
        bt, cs = params["block_table"], params["cache_seqlens"]
        self.calls.append((input_ids.data_ptr(), bt.data_ptr(), cs.data_ptr()))
        base = input_ids.float() + cs.float()[:, None] + bt.float().sum(-1)[:, None]        # (B, T)
        pos = params.get("positions")
        if pos is not None:
            base = base + 1000 * pos.float()[:, None]
        for layer in sorted(params.get("export_state_layers") or ()):
            tap = (base + layer)[..., None].expand(-1, -1, self.H).half().clone()
            params.setdefault("export_states", []).append(tap)
        return base[..., None] * torch.arange(1, self.V + 1, dtype = torch.float32)


def reference(ids, params):
    """What the eager forward returns for the caller's params, with no graph involved: (logits, taps appended)"""
    p = dict(params)
    p["export_states"] = list(params.get("export_states") or [])   # own list, so the caller's is never touched
    before = len(p["export_states"])
    out = FakeForward()(ids, p)
    return out, p["export_states"][before:]


def make_params(B, T, *, cache = None, width = 16, fill = 0, seqlens = None, export = None, positions = None):
    p = {
        "attn_mode": "flash_attn",
        "block_table": (torch.arange(B * width, dtype = torch.int32) + fill).view(B, width),
        "cache": cache if cache is not None else _Cache(),
        "cache_seqlens": torch.tensor(seqlens if seqlens is not None else [100 + fill + i for i in range(B)],
                                      dtype = torch.int32),
        "positions": positions,
        "recurrent_states": None,
        "indexed_embeddings": [],
        "recurrent_history": False,
        "pinned_staging": True,
        "dev_cache": {},
    }
    if export is not None:
        p["export_state_layers"] = set(export)
    return p


def ids_of(B, T, start = 10):
    return (torch.arange(B * T, dtype = torch.long) + start).view(B, T)


def fake_model():
    return SimpleNamespace(modules = [])


def run(model, ids, params, fake, device = CPU):
    return mg._engine(model, ids, params, fake, device)


def only_entry(model):
    return next(iter(getattr(model, mg._STATE_ATTR)["entries"].values()))


# ---------------------------------------------------------------- gate, keying, eligibility

def test_gate_defaults_off(monkeypatch):
    monkeypatch.delenv("MINICPM5_GRAPH", raising = False)
    assert not mg.enabled()
    monkeypatch.setenv("MINICPM5_GRAPH", "0")
    assert not mg.enabled()
    monkeypatch.setenv("MINICPM5_GRAPH", "1")
    assert mg.enabled()


def test_graph_key_separates_every_component():
    base = mg.graph_key(1, 1, 16, (), torch.half, 0, False, False)
    variants = [
        mg.graph_key(2, 1, 16, (), torch.half, 0, False, False),
        mg.graph_key(1, 2, 16, (), torch.half, 0, False, False),
        mg.graph_key(1, 1, 32, (), torch.half, 0, False, False),
        mg.graph_key(1, 1, 16, (1, 3), torch.half, 0, False, False),
        mg.graph_key(1, 1, 16, (), torch.float32, 0, False, False),
        mg.graph_key(1, 1, 16, (), torch.half, 1, False, False),
        mg.graph_key(1, 1, 16, (), torch.half, 0, True, False),
        mg.graph_key(1, 1, 16, (), torch.half, 0, False, True),
    ]
    assert len({base, *variants}) == len(variants) + 1


def test_export_taps_is_sorted_and_empty_without_export():
    assert mg.export_taps({"export_state_layers": {19, 1, 7}}) == (1, 7, 19)
    assert mg.export_taps({"export_state_layers": {7, 1, 19}}) == (1, 7, 19)
    assert mg.export_taps({}) == ()
    assert mg.export_taps({"export_state_layers": None}) == ()


@pytest.mark.parametrize("B, T, eligible", [
    (1, 1, True), (1, 2, True), (1, 8, True),          # single stream and DSpark verify windows
    (2, 1, True), (4, 1, True), (8, 1, True),          # multi-stream decode
    (2, 4, True), (4, 2, True),                        # B * T == 8
    (2, 5, False), (3, 3, False), (5, 2, False),       # B * T > 8
    (1, 9, False), (1, 16, False),                     # prefill-sized chunks
    (9, 1, False), (0, 1, False),
])
def test_eligible_decode_and_verify_shapes(B, T, eligible):
    reason = mg.call_reason(ids_of(B, T), make_params(B, T))
    assert (reason is None) is eligible, reason


def test_prefill_is_named_as_such():
    assert "prefill" in mg.call_reason(ids_of(1, 9), make_params(1, 9))


@pytest.mark.parametrize("name, mutate, expect", [
    ("prefill flag", lambda p: p.__setitem__("prefill", True), "not graph-safe"),
    ("capture flag", lambda p: p.__setitem__("capture_qmaps", True), "not graph-safe"),
    ("autosplit measure", lambda p: p.__setitem__("autosplit_measure", True), "not graph-safe"),
    ("past_len", lambda p: p.__setitem__("past_len", 3), "not graph-safe"),
    ("position_ids", lambda p: p.__setitem__("position_ids", torch.zeros(1, 1)), "not graph-safe"),
    ("indexed embeddings", lambda p: p.__setitem__("indexed_embeddings", [torch.zeros(1)]), "indexed embeddings"),
    ("recurrent states", lambda p: p.__setitem__("recurrent_states", [object()]), "recurrent states"),
    ("attn_mode nc", lambda p: p.__setitem__("attn_mode", "flash_attn_nc"), "attn_mode"),
    ("attn_mode missing", lambda p: p.pop("attn_mode"), "attn_mode"),
    ("no cache", lambda p: p.__setitem__("cache", None), "paged cache"),
    ("block table rows", lambda p: p.__setitem__("block_table", torch.zeros(3, 16, dtype = torch.int32)), "block_table"),
    ("cache_seqlens shape", lambda p: p.__setitem__("cache_seqlens", torch.zeros(3, dtype = torch.int32)), "cache_seqlens"),
    ("positions shape", lambda p: p.__setitem__("positions", torch.zeros(3, dtype = torch.int32)), "positions"),
    ("non-int taps", lambda p: p.__setitem__("export_state_layers", {"a"}), "non-integers"),
])
def test_bypass_reasons(name, mutate, expect):
    params = make_params(2, 1)
    mutate(params)
    reason = mg.call_reason(ids_of(2, 1), params)
    assert reason is not None and expect in reason, (name, reason)


def test_recurrent_history_and_empty_lists_do_not_bypass():
    # DSpark verify passes recurrent_history=True on every call; with no recurrent states it changes nothing
    params = make_params(1, 4)
    params["recurrent_history"] = True
    params["indexed_embeddings"] = []
    params["recurrent_states"] = []
    assert mg.call_reason(ids_of(1, 4), params) is None


def test_no_params_bypasses():
    assert mg.call_reason(ids_of(1, 1), None) is not None


def test_input_dependent_prefetch_modules_bypass(monkeypatch):
    monkeypatch.setattr(mg, "model_device", lambda m: CUDA0)
    monkeypatch.setenv("EXL3_GRAPHS", "0")
    with_prefetch = SimpleNamespace(modules = [], loaded_tp = False, pipeline = None, _get_prefetch_layers = [object()])
    assert "prefetch" in mg.config_reason(with_prefetch)
    plain = SimpleNamespace(modules = [], loaded_tp = False, pipeline = None, _get_prefetch_layers = [])
    assert mg.config_reason(plain) is None


def test_forward_is_eager_when_disabled_or_prefill(monkeypatch, toy_model):
    monkeypatch.setattr(mg, "model_device", lambda m: CUDA0)
    monkeypatch.setenv("EXL3_GRAPHS", "0")
    monkeypatch.setenv("MINICPM5_GRAPH", "1")
    boom = mock.MagicMock(side_effect = AssertionError("graph engine entered"))
    monkeypatch.setattr(mg, "_engine", boom)
    eager = mock.MagicMock(return_value = "eager")
    assert mg.forward(toy_model, ids_of(1, 9), make_params(1, 9), eager) == "eager"
    monkeypatch.setenv("MINICPM5_GRAPH", "0")
    assert mg.forward(toy_model, ids_of(1, 1), make_params(1, 1), eager) == "eager"
    assert not boom.called and eager.call_count == 2


# ---------------------------------------------------------------- config: placement, nested graphs, MoE sync-free

def test_config_reason_needs_cuda_and_one_device(toy_model, monkeypatch):
    assert "one device" in mg.config_reason(toy_model)        # unloaded toy model: no device yet
    monkeypatch.setattr(mg, "model_device", lambda m: CPU)
    assert "not CUDA" in mg.config_reason(toy_model)


def test_config_reason_requires_nested_graphs_off_and_sync_free_moe(toy_model, monkeypatch):
    monkeypatch.setattr(mg, "model_device", lambda m: CUDA0)
    monkeypatch.delenv("EXL3_GRAPHS", raising = False)
    assert "EXL3_GRAPHS=0" in mg.config_reason(toy_model)
    monkeypatch.setenv("EXL3_GRAPHS", "0")
    monkeypatch.delenv("EXL3_MOE_MIXEDK_NOSYNC", raising = False)
    assert mg.config_reason(toy_model) is None                 # unloaded toy layers count as uniform-K

    moe = [b.mlp for b in toy_model.modules if isinstance(getattr(b, "mlp", None), BlockSparseMLP)]
    assert len(moe) == 2
    for m in moe:
        m.uniform_expert_q, m.coopmk = False, None             # mixed-K without CoopMK: host syncs
    assert "mixed-K" in mg.config_reason(toy_model)
    monkeypatch.setenv("EXL3_MOE_MIXEDK_NOSYNC", "1")
    assert mg.config_reason(toy_model) is None
    monkeypatch.delenv("EXL3_MOE_MIXEDK_NOSYNC")
    for m in moe:
        m.coopmk = object()                                    # CoopMK bound: sync-free
    assert mg.config_reason(toy_model) is None


def test_config_reason_refuses_tp_and_pipeline(toy_model, monkeypatch):
    monkeypatch.setattr(mg, "model_device", lambda m: CUDA0)
    monkeypatch.setenv("EXL3_GRAPHS", "0")
    toy_model.loaded_tp = True
    assert "tensor-parallel" in mg.config_reason(toy_model)
    toy_model.loaded_tp = False
    toy_model.pipeline = object()
    assert "pipeline" in mg.config_reason(toy_model)


def test_fallback_warning_prints_once(toy_model, monkeypatch, capsys):
    monkeypatch.setenv("MINICPM5_GRAPH", "1")
    eager = mock.MagicMock(return_value = "eager")
    for _ in range(3):
        assert mg.forward(toy_model, ids_of(1, 1), make_params(1, 1), eager) == "eager"
    out = capsys.readouterr().out
    assert out.count("MINICPM5_GRAPH=1") == 1 and "one device" in out


# ---------------------------------------------------------------- hook in MiniCPM5MoEModel

def test_hook_is_plain_forward_when_disabled(toy_model, monkeypatch):
    monkeypatch.delenv("MINICPM5_GRAPH", raising = False)
    monkeypatch.setattr(mg, "forward", mock.MagicMock(side_effect = AssertionError("graph path entered")))
    ids, params = ids_of(1, 1), make_params(1, 1)
    with mock.patch.object(Model, "forward", return_value = "eager") as base:
        assert toy_model.forward(ids, params) == "eager"
    base.assert_called_once_with(ids, params)


def test_hook_routes_to_graph_module_when_enabled(toy_model, monkeypatch):
    monkeypatch.setenv("MINICPM5_GRAPH", "1")
    routed = mock.MagicMock(return_value = "graph")
    monkeypatch.setattr(mg, "forward", routed)
    ids, params = ids_of(1, 2), make_params(1, 2)
    with mock.patch.object(Model, "forward", return_value = "eager"):
        assert toy_model.forward(ids, params) == "graph"
    args = routed.call_args[0]
    assert args[0] is toy_model and args[1] is ids and args[2] is params and callable(args[3])


def test_unload_drops_graphs(toy_model):
    state = mg._state(toy_model, _Cache())
    state["entries"][mg.graph_key(1, 1, 16, (), torch.half, -1, False, False)] = object()
    with mock.patch.object(Model, "unload") as base_unload:
        toy_model.unload()
    assert base_unload.called
    assert mg.stats(toy_model)["graphs"] == 0


# ---------------------------------------------------------------- engine: record / replay state machine

def test_warmups_then_capture_then_replay_reads_staged_inputs(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    for i in range(5):
        ids = ids_of(1, 1, start = 10 + i)
        params = make_params(1, 1, cache = cache, fill = 3 * i, seqlens = [200 + 7 * i])
        ref_out, _ = reference(ids, params)
        assert torch.equal(run(model, ids, params, fake), ref_out), f"step {i}"
        assert params["block_table"].data_ptr() != only_entry(model).bt.data_ptr()   # caller's tensors untouched
    # Two warm-ups, one capture (its replay is a call), two replays
    assert len(fake.calls) == 5
    assert graphs.made == 1
    st = mg.stats(model)
    assert (st["captures"], st["replays"], st["graphs"], st["off"]) == (1, 2, 1, None)
    # Graph-owned addresses are invariant across calls, whatever the generator's arena does
    assert len({c for c in fake.calls}) == 1


def test_returned_logits_and_taps_are_clones(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    held = []
    for i in range(5):
        ids = ids_of(2, 1, start = 4 * i)
        params = make_params(2, 1, cache = cache, fill = i, export = [2, 0])
        ref_out, ref_taps = reference(ids, params)
        out = run(model, ids, params, fake)
        assert torch.equal(out, ref_out)
        assert len(params["export_states"]) == 2
        assert all(torch.equal(g, w) for g, w in zip(params["export_states"], ref_taps))
        if i in (2, 3):     # step 2 is the capture call, step 3 a replay: both keep their results across later replays
            held.append((out, params["export_states"], ref_out.clone(), [t.clone() for t in ref_taps]))
        if i == 4:
            assert mg.stats(model)["replays"] == 2
            for held_out, held_taps, want_out, want_taps in held:
                assert torch.equal(held_out, want_out)
                assert all(torch.equal(g, w) for g, w in zip(held_taps, want_taps))
                held_out.zero_()             # mutating a returned tensor must not reach the next replay
                held_taps[0].zero_()
    ids, params = ids_of(2, 1, start = 99), make_params(2, 1, cache = cache, fill = 9)
    assert torch.equal(run(model, ids, params, fake), reference(ids, params)[0])


def test_taps_are_appended_in_layer_order_and_extend_callers_list(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    for i in range(4):
        ids = ids_of(1, 2, start = 30 + i)
        params = make_params(1, 2, cache = cache, fill = i, export = [5, 1])
        params["export_states"] = []                 # the caller's own list is extended, not replaced
        caller_list = params["export_states"]
        ref_out, ref_taps = reference(ids, params)
        out = run(model, ids, params, fake)
        assert params["export_states"] is caller_list and len(caller_list) == 2
        assert torch.equal(out, ref_out)
        assert all(torch.equal(a, b) for a, b in zip(caller_list, ref_taps))
    assert not torch.equal(ref_taps[0], ref_taps[1])  # layer order would be visible


def test_keys_split_by_window_width_taps_and_shape(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    cases = [
        (ids_of(1, 1), make_params(1, 1, cache = cache, width = 16)),
        (ids_of(1, 1), make_params(1, 1, cache = cache, width = 32)),
        (ids_of(1, 2), make_params(1, 2, cache = cache, width = 16)),
        (ids_of(1, 1), make_params(1, 1, cache = cache, width = 16, export = [1])),
    ]
    for _ in range(3):
        for ids, params in cases:
            ref_out, _ = reference(ids, params)
            assert torch.equal(run(model, ids, params, fake), ref_out)
    assert len(getattr(model, mg._STATE_ATTR)["entries"]) == 4
    assert mg.stats(model)["captures"] == 4 and graphs.made == 4


def test_lru_bounds_the_graph_cache(graphs, monkeypatch):
    monkeypatch.setattr(mg, "MAX_GRAPHS", 2)
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    widths = (16, 32, 48)
    for _ in range(3):
        for w in widths:
            ids, params = ids_of(1, 1), make_params(1, 1, cache = cache, width = w)
            assert torch.equal(run(model, ids, params, fake), reference(ids, params)[0])
    entries = getattr(model, mg._STATE_ATTR)["entries"]
    assert len(entries) == 2
    assert [k[2] for k in entries] == [32, 48]                 # the oldest width was evicted


def test_new_cache_object_discards_recorded_graphs(graphs):
    model, fake = fake_model(), FakeForward()
    cache_a = _Cache()
    for _ in range(3):
        ids, params = ids_of(1, 1), make_params(1, 1, cache = cache_a)
        run(model, ids, params, fake)
    assert mg.stats(model)["graphs"] == 1 and mg.stats(model)["captures"] == 1
    cache_b = _Cache()
    ids, params = ids_of(1, 1), make_params(1, 1, cache = cache_b)
    assert torch.equal(run(model, ids, params, fake), reference(ids, params)[0])
    assert mg.stats(model)["graphs"] == 1
    assert only_entry(model).graph is None                     # warming again against the new cache


def test_capture_failure_turns_graphs_off_and_runs_eager(monkeypatch, capsys, graphs):
    def refuse(graph, fn):
        raise RuntimeError("operation not permitted when stream is capturing")
    monkeypatch.setattr(mg, "_capture", refuse)
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    for i in range(4):
        ids = ids_of(1, 1, start = i)
        params = make_params(1, 1, cache = cache, fill = i)
        assert torch.equal(run(model, ids, params, fake), reference(ids, params)[0])
    st = mg.stats(model)
    assert st["off"] and "stream is capturing" in st["off"] and st["captures"] == 0
    assert "graphs are off" in capsys.readouterr().out
    assert graphs.made == 1                                    # no second graph is attempted


def test_invalidate_drops_graphs_and_restarts_warmup(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    for _ in range(3):
        run(model, ids_of(1, 1), make_params(1, 1, cache = cache), fake)
    assert mg.stats(model)["captures"] == 1
    mg.invalidate(model)
    assert mg.stats(model)["graphs"] == 0
    ids, params = ids_of(1, 1), make_params(1, 1, cache = cache)
    assert torch.equal(run(model, ids, params, fake), reference(ids, params)[0])
    assert mg.stats(model)["graphs"] == 1 and mg.stats(model)["captures"] == 0   # warm-up 1 of 2
    for _ in range(2):
        assert torch.equal(run(model, ids, params, fake), reference(ids, params)[0])
    assert mg.stats(model)["captures"] == 1 and graphs.made == 2


def test_static_staging_copies_values_not_addresses(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    ids = ids_of(2, 1)
    p0 = make_params(2, 1, cache = cache, fill = 0)
    run(model, ids, p0, fake)
    entry = only_entry(model)
    addresses = (entry.in_ids.data_ptr(), entry.bt.data_ptr(), entry.seqlens.data_ptr())
    for i in range(1, 4):
        p = make_params(2, 1, cache = cache, fill = 100 * i, seqlens = [9 + i, 40 + i])
        assert torch.equal(run(model, ids, p, fake), reference(ids, p)[0])
        assert (entry.in_ids.data_ptr(), entry.bt.data_ptr(), entry.seqlens.data_ptr()) == addresses
    assert entry.bt.tolist() == make_params(2, 1, fill = 300)["block_table"].tolist()


def test_positions_are_staged_when_given(graphs):
    model, cache, fake = fake_model(), _Cache(), FakeForward()
    for i in range(4):
        pos = torch.tensor([7 + i], dtype = torch.int32)
        params = make_params(1, 1, cache = cache, positions = pos)
        ids = ids_of(1, 1, start = i)
        ref_out, _ = reference(ids, params)
        assert torch.equal(run(model, ids, params, fake), ref_out)
    entry = only_entry(model)
    assert entry.pos is not None and entry.pos.tolist() == [10]
    assert mg.stats(model)["captures"] == 1
