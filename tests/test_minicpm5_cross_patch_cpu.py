"""CPU regression checks for the seams between the whole-forward MiniCPM5 graph, the DSpark draft graphs,
and the shared expert folded into CoopMK.

Nothing CUDA runs here. The capture and the device state are faked: torch.cuda.is_current_stream_capturing and
is_available are patched, and the target model is a plain object whose modules carry a device attribute the way
Module.unload leaves it.
"""
import weakref
from types import SimpleNamespace

import pytest
import torch

from exllamav3.architecture import minicpm5_graph as mg
from exllamav3.architecture import qwen3_dspark as q
from exllamav3.modules import BlockSparseMLP

pytestmark = pytest.mark.nogpu

V, H = 16, 8
ENV_VALUES = [None, "", "0", "00", "0x", "x0", "1", "10"]


@pytest.fixture(autouse = True)
def _reset_warnings():
    mg._WARNED.clear()
    yield
    mg._WARNED.clear()


# ---------------------------------------------------------------------------------------------------------------------
# EXL3_GRAPHS parse: P3 and P5 must agree with each other and with graph.cu (first character, per graph.cu:21-31)

@pytest.mark.parametrize("hip", [None, "6.2"], ids = ["cuda", "rocm"])
@pytest.mark.parametrize("env", ENV_VALUES, ids = [repr(v) for v in ENV_VALUES])
def test_exl3_graphs_parse_is_identical_in_p3_and_p5(monkeypatch, env, hip):
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    if env is None:
        monkeypatch.delenv("EXL3_GRAPHS", raising = False)
    else:
        monkeypatch.setenv("EXL3_GRAPHS", env)
    first = (env or "")[:1]
    # graph.cu graphs_disabled(): CUDA disables on '0' as the first byte; ROCm disables unless the first byte is '1'
    expect = (first != "1") if hip else (first == "0")
    assert mg._cpp_graphs_disabled() is expect
    assert q._cpp_graphs_disabled() is expect


def test_p3_config_reason_follows_the_switch(monkeypatch):
    """With the switch on, the EXL3_GRAPHS reason is absent from config_reason (the device check runs first, so a
    stub model that clears it is enough)."""
    monkeypatch.setattr(mg, "model_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(mg, "_moe_reason", lambda model: None)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setenv("EXL3_GRAPHS", "00")
    assert mg.config_reason(SimpleNamespace(modules = [])) is None
    monkeypatch.setenv("EXL3_GRAPHS", "x0")
    assert "EXL3_GRAPHS=0" in mg.config_reason(SimpleNamespace(modules = []))


# ---------------------------------------------------------------------------------------------------------------------
# P3 capture guard: the graph engine never records or replays inside an enclosing capture (P5 has the same guard)

def test_capture_in_progress_runs_eager_and_never_enters_the_engine(monkeypatch):
    monkeypatch.setenv("MINICPM5_GRAPH", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def boom(*a, **k):
        raise AssertionError("graph engine entered inside an enclosing capture")

    monkeypatch.setattr(mg, "_engine", boom)
    monkeypatch.setattr(mg, "call_reason", boom)
    model = SimpleNamespace()
    ids = torch.zeros((1, 1), dtype = torch.long)
    params = {"attn_mode": "flash_attn", "cache": object(),
              "block_table": torch.zeros((1, 16), dtype = torch.int32),
              "cache_seqlens": torch.zeros((1,), dtype = torch.int32)}
    assert mg.forward(model, ids, params, lambda i, p: "eager") == "eager"
    assert mg.stats(model)["captures"] == 0 and mg.stats(model)["graphs"] == 0


def test_no_capture_in_progress_reaches_the_engine(monkeypatch):
    monkeypatch.setenv("MINICPM5_GRAPH", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mg, "call_reason", lambda ids, params: None)
    monkeypatch.setattr(mg, "config_reason", lambda model: None)
    monkeypatch.setattr(mg, "model_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(mg, "_engine", lambda *a, **k: "engine")
    params = {"attn_mode": "flash_attn"}
    assert mg.forward(SimpleNamespace(), torch.zeros((1, 1), dtype = torch.long), params, lambda i, p: "eager") \
        == "engine"


# ---------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------
# P3 x static key checker: tools_minicpm5/static_key_check.py imports minicpm5_moe against stubbed util packages

def test_minicpm5_moe_imports_the_graph_engine_lazily():
    import ast
    import inspect

    from exllamav3.architecture import minicpm5_moe
    tree = ast.parse(inspect.getsource(minicpm5_moe))
    top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any("minicpm5_graph" in ast.unparse(n) for n in top_level)


# ---------------------------------------------------------------------------------------------------------------------
# P3 x P4: a folded CoopMK layer is eligible for the whole-forward graph (the graph gate only asks that the MoE launch
# is host-sync-free, which a bound CoopMK is, with or without the folded shared expert)

def test_p3_moe_gate_accepts_a_folded_coopmk_layer(monkeypatch):
    monkeypatch.delenv("EXL3_MOE_MIXEDK_NOSYNC", raising = False)
    layer = object.__new__(BlockSparseMLP)
    layer.coopmk = object()
    layer.coopmk_has_shared = True
    model = SimpleNamespace(modules = [SimpleNamespace(mlp = layer, layer_idx = 3)])
    assert mg._moe_reason(model) is None
    layer.coopmk = None
    assert "mixed-K without CoopMK" in mg._moe_reason(model)


# ---------------------------------------------------------------------------------------------------------------------
# P5 lifetime: the head and block graphs hold target weight addresses, so they must not outlive the target

class _Mod:
    def __init__(self):
        self.device = torch.device("cpu")


class _Target:
    """Stands in for the attached target: modules[0] is the embedding, modules[logit_layer_idx] the lm_head"""

    def __init__(self):
        self.modules = [_Mod(), _Mod()]
        self.logit_layer_idx = 1
        self.loaded_tp = False
        self.config = SimpleNamespace(vocab_size = V, hidden_size = H, num_hidden_layers = 4)


def _bare_dspark(target):
    m = object.__new__(q.Qwen3DSparkModel)
    m._graph_sites = {}
    m._noise_cache = None
    m.attached_model = weakref.ref(target)
    return m


def _site(m):
    return m._graph_site(("probe",), lambda *a: a, (torch.zeros(2),), torch.device("cpu"))


def test_sites_survive_while_the_target_is_loaded(monkeypatch):
    monkeypatch.setattr(q, "_capturing", lambda: False)
    t = _Target()
    m = _bare_dspark(t)
    assert _site(m) is not None and len(m._graph_sites) == 1


def test_unloaded_target_drops_every_site(monkeypatch):
    monkeypatch.setattr(q, "_capturing", lambda: False)
    t = _Target()
    m = _bare_dspark(t)
    _site(m)
    t.modules[1].device = None           # Module.unload clears the device of the lm_head
    assert _site(m) is None and m._graph_sites is None


def test_unloaded_embedding_also_drops_every_site(monkeypatch):
    monkeypatch.setattr(q, "_capturing", lambda: False)
    t = _Target()
    m = _bare_dspark(t)
    _site(m)
    t.modules[0].device = None           # the block graph reads the target embedding
    assert _site(m) is None and m._graph_sites is None


def test_dead_target_reference_drops_every_site(monkeypatch):
    monkeypatch.setattr(q, "_capturing", lambda: False)
    m = _bare_dspark(_Target())          # the only strong reference died with the constructor call
    assert _site(m) is None and m._graph_sites is None


def test_never_attached_model_keeps_the_eager_contract(monkeypatch):
    monkeypatch.setattr(q, "_capturing", lambda: False)
    m = object.__new__(q.Qwen3DSparkModel)
    m._graph_sites = None
    m._noise_cache = None
    assert _site(m) is not None


def test_attach_to_drops_sites_recorded_against_the_previous_target(monkeypatch):
    monkeypatch.setattr(q.DFlashModel, "attach_to", lambda self, target: None)
    t = _Target()
    m = object.__new__(q.Qwen3DSparkModel)
    m.config = SimpleNamespace(vocab_size = V, hidden_size = H, mask_token_id = 0, target_layer_ids = [1, 2])
    m._graph_sites = {("old",): object()}
    q.Qwen3DSparkModel.attach_to(m, t)
    assert m._graph_sites is None
