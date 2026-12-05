"""Wave-2 MoE verify path for Qwen4-35B-A3B (E = 256, top-8, d_model 2048, d_inter 768, K = 3..6), CPU checks.

Pinned here:
- expert_counts_exact (device scatter-add; the opt-in EXL3_MOE_EXACT_COUNTS=1 replacement for torch.bincount on decode
  and verify-sized calls of the unified mixed-K path) returns the same int64 counts as torch.bincount, including the
  TP / CPU-split sentinel bin.
- exact_counts_wanted gates it: sync-free tier always; decode / verify shapes up to the assignment cap only when the
  switch is on. Switch off, it equals HEAD's counting for every shape.
- The unique-expert diagnostic (EXL3_MOE_UNIQUE_STATS) counts distinct experts per routed call.
- The dedup contract of the coop kernels (build_runs in exllamav3_ext/quant/exl3_moe_coop_kernel.cuh), mirrored in
  Python: every active slot sits in exactly one run, a run holds one expert and at most ROWS = 8 slots, and the run
  count equals the number of unique experts. The mirror checks the contract, not the CUDA code.
- The receipt arithmetic: E[unique experts] for i.i.d. top-8 routing at T = 8, the expert-byte floor, and why the
  1.47x T=8 / T=1 target is out of reach for dedup alone.

Tests marked nogpu run on any host. The CUDA test at the end is skipped on CPU-only hosts by tests/conftest.py.
"""

import ast
import inspect
import os
import textwrap

import pytest
import torch

from _stubs import install as _install_stubs

_install_stubs()

from exllamav3.modules import block_sparse_mlp as bsm  # noqa: E402

E, TOP_K, LAYERS = 256, 8, 40
D_MODEL, D_INTER, BPW = 2048, 768, 3.27
EXPERT_BYTES = 3 * D_MODEL * D_INTER * BPW / 8        # gate + up + down of one expert, at 3.27 bpw
ROWS = 8                                               # exl3_moe_coop_kernel.cuh: slots of one expert per run
PEAK_BW = 273e9                                        # DGX Spark (GB10) LPDDR5X, bytes/s
RECEIPT_T1_S, RECEIPT_T8_S = 5.47e-3, 17.08e-3        # measured mlp:BlockSparseMLP per step


def _routing(tokens, g):
    """Top-8 expert ids per token from 256 experts, distinct within a token (as a router's top-k gives)"""
    scores = torch.rand((tokens, E), generator = g)
    return torch.topk(scores, TOP_K, dim = -1).indices.long()


def expected_unique(tokens, experts = E, top_k = TOP_K):
    """E[distinct experts] over `tokens` i.i.d. top-k draws: P(an expert is picked by a token) = k / E"""
    return experts * (1.0 - ((experts - top_k) / experts) ** tokens)


def build_runs_reference(sel, rw, topk, rows = ROWS, lo = -1, hi = -1):
    """Python mirror of build_runs (exl3_moe_coop_kernel.cuh). Active slots (weight != 0, expert inside the
    [lo, hi) shard when one is given) are ordered by (local expert, slot) and cut into runs of at most `rows`
    slots of one expert. Returns [(local_expert, [slot, ...]), ...] in run order"""
    active = []
    for s in range(sel.numel()):
        e = int(sel.reshape(-1)[s])
        ok = float(rw.reshape(-1)[s]) != 0.0
        if lo >= 0:
            ok = ok and lo <= e < hi
            e = e - lo if ok else e
        if ok:
            active.append((e, s))
    active.sort()
    runs = []
    for e, s in active:
        if runs and runs[-1][0] == e and len(runs[-1][1]) < rows:
            runs[-1][1].append(s)
        else:
            runs.append((e, [s]))
    return runs


# ---------------------------------------------------------------------------------------------------------------
# Exact expert counts (unified mixed-K path)
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.nogpu
@pytest.mark.parametrize("tokens", list(range(1, 9)), ids = [f"T{t}" for t in range(1, 9)])
@pytest.mark.parametrize("sentinel", [False, True], ids = ["plain", "shard-sentinel"])
def test_exact_counts_equal_bincount(tokens, sentinel):
    g = torch.Generator().manual_seed(100 + tokens)
    flat = _routing(tokens, g).reshape(-1)
    if sentinel:
        # TP / CPU-split shard: picks outside this module's expert slice land in bin E
        flat = torch.where(flat % 3 == 0, torch.full_like(flat, E), flat)
    ref = torch.bincount(flat, minlength = E + 1)
    got = bsm.expert_counts_exact(flat, E + 1)
    assert got.dtype == ref.dtype == torch.long
    assert got.shape == ref.shape == (E + 1,)
    assert torch.equal(got, ref)
    assert int(got.sum()) == tokens * TOP_K


@pytest.mark.nogpu
def test_exact_counts_are_repeatable_on_the_host():
    g = torch.Generator().manual_seed(9)
    flat = _routing(8, g).reshape(-1)
    first = bsm.expert_counts_exact(flat, E + 1)
    for _ in range(3):
        assert torch.equal(bsm.expert_counts_exact(flat, E + 1), first)


@pytest.mark.nogpu
def test_counting_helper_has_no_host_readback():
    # AST over the code only (the docstring names bincount on purpose)
    tree = ast.parse(textwrap.dedent(inspect.getsource(bsm.expert_counts_exact)))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not used & {"item", "tolist", "bincount", "nonzero", "cpu"}
    assert "scatter_add_" in used


@pytest.mark.nogpu
def test_counts_gate_follows_the_cap_the_sync_tier_and_the_switch(monkeypatch):
    monkeypatch.setattr(bsm, "EXACT_COUNTS", True)
    assert bsm.exact_counts_wanted(8, 8) is True               # T = 8 verify: 64 assignments
    assert bsm.exact_counts_wanted(32, 8) is True              # 256 assignments: the cap is inclusive
    assert bsm.exact_counts_wanted(33, 8) is False             # 264: prefill-sized calls keep bincount
    assert bsm.exact_counts_wanted(1000, 8, nosync = True) is True   # sync-free tier always counts on device
    monkeypatch.setattr(bsm, "EXACT_COUNTS", False)
    assert bsm.exact_counts_wanted(8, 8) is False              # EXL3_MOE_EXACT_COUNTS=0
    assert bsm.exact_counts_wanted(8, 8, nosync = True) is True


@pytest.mark.nogpu
def test_module_switches_default_off(monkeypatch):
    assert bsm.EXACT_COUNTS == (os.environ.get("EXL3_MOE_EXACT_COUNTS", "0") == "1")
    assert bsm._UNIQUE_STATS == (os.environ.get("EXL3_MOE_UNIQUE_STATS", "0") == "1")
    assert bsm.EXACT_COUNTS_MAX_ASSIGN == 256
    # Switch off = HEAD's counting for every shape: only the sync-free tier (nosync) takes the scatter
    monkeypatch.setattr(bsm, "EXACT_COUNTS", False)
    assert not any(bsm.exact_counts_wanted(t, TOP_K) for t in range(1, 4097))
    assert all(bsm.exact_counts_wanted(t, TOP_K, nosync = True) for t in range(1, 4097))


# ---------------------------------------------------------------------------------------------------------------
# Unique-expert diagnostic
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.nogpu
@pytest.mark.parametrize("tokens", [1, 2, 4, 8])
def test_unique_expert_count_matches_a_python_set(tokens):
    g = torch.Generator().manual_seed(7 + tokens)
    for _ in range(50):
        sel = _routing(tokens, g)
        assert bsm.unique_expert_count(sel) == len(set(sel.reshape(-1).tolist()))


@pytest.mark.nogpu
def test_record_and_summarize_unique_experts(monkeypatch):
    fresh = {}
    monkeypatch.setattr(bsm, "_unique_hist", fresh)
    g = torch.Generator().manual_seed(3)
    sels = [_routing(8, g) for _ in range(5)]
    for s in sels:
        bsm.record_unique_experts(8, s, E)
    bsm.record_unique_experts(2, sels[0], E)
    summary = bsm.unique_expert_summary()
    assert set(summary) == {(2, E), (8, E)}
    assert summary[(8, E)]["calls"] == 5
    want = [len(set(s.reshape(-1).tolist())) for s in sels]
    assert summary[(8, E)]["min"] == min(want) and summary[(8, E)]["max"] == max(want)
    assert abs(summary[(8, E)]["mean"] - sum(want) / 5) < 1e-9


# ---------------------------------------------------------------------------------------------------------------
# Dedup contract of the coop kernels (build_runs mirror)
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.nogpu
@pytest.mark.parametrize("tokens", list(range(1, 9)), ids = [f"T{t}" for t in range(1, 9)])
def test_runs_cover_each_active_slot_once_and_count_unique_experts(tokens):
    g = torch.Generator().manual_seed(200 + tokens)
    for trial in range(20):
        sel = _routing(tokens, g)
        rw = torch.rand(sel.shape, generator = g).half() + 0.01    # every slot active
        runs = build_runs_reference(sel, rw, TOP_K)
        slots = [s for _, members in runs for s in members]
        assert sorted(slots) == list(range(tokens * TOP_K)), f"trial {trial}"
        for e, members in runs:
            assert 1 <= len(members) <= ROWS
            assert all(int(sel.reshape(-1)[s]) == e for s in members)
        # Top-k picks are distinct per token, so an expert holds at most `tokens` <= 8 slots: one run each
        assert len(runs) == len(set(sel.reshape(-1).tolist()))
        assert [e for e, _ in runs] == sorted(e for e, _ in runs)


@pytest.mark.nogpu
def test_runs_split_an_expert_past_the_row_limit_and_skip_inactive_slots():
    # 10 slots of expert 5 (only possible with more than 8 rows): cut into runs of 8 and 2
    sel = torch.full((10,), 5, dtype = torch.long)
    rw = torch.ones(10, dtype = torch.half)
    runs = build_runs_reference(sel, rw, TOP_K)
    assert [len(m) for _, m in runs] == [8, 2]
    rw[3] = 0.0                                                  # a zero routing weight marks an inactive slot
    runs = build_runs_reference(sel, rw, TOP_K)
    assert sorted(s for _, m in runs for s in m) == [0, 1, 2, 4, 5, 6, 7, 8, 9]


@pytest.mark.nogpu
def test_runs_on_an_expert_shard_use_local_ids_and_drop_out_of_range_picks():
    sel = torch.tensor([10, 200, 12, 10, 255, 11], dtype = torch.long)
    rw = torch.ones(6, dtype = torch.half)
    runs = build_runs_reference(sel, rw, TOP_K, lo = 10, hi = 130)
    assert runs == [(0, [0, 3]), (1, [5]), (2, [2])]              # local = global - 10; 200 and 255 excluded


# ---------------------------------------------------------------------------------------------------------------
# Receipt arithmetic: why dedup alone cannot make T=8 cost 1.47x T=1
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.nogpu
def test_iid_unique_expert_count_at_t8():
    u8 = expected_unique(8)
    assert 57.3 < u8 < 57.5                                        # 256 * (1 - (248/256)^8) = 57.42
    g = torch.Generator().manual_seed(11)
    mc = [len(set(_routing(8, g).reshape(-1).tolist())) for _ in range(2000)]
    assert abs(sum(mc) / len(mc) - u8) < 0.5


@pytest.mark.nogpu
def test_dedup_floor_rules_out_the_1p47x_target():
    u8 = expected_unique(8)
    # Expert bytes: a T=8 pass with dedup streams U * B_e, a T=1 pass 8 * B_e.
    # (a) If T=8 ran at T=1's efficiency, the ratio is U / 8, so 1.47x needs U <= 11.76.
    assert u8 / TOP_K > 7.0
    assert u8 > 1.47 * TOP_K
    # (b) At T=8's measured efficiency (~95% of peak on the receipt), 1.47x needs about 27 unique experts
    eff_t8 = u8 * LAYERS * EXPERT_BYTES / (RECEIPT_T8_S * PEAK_BW)
    u_needed = 1.47 * RECEIPT_T1_S * eff_t8 * PEAK_BW / (LAYERS * EXPERT_BYTES)
    assert 26.5 < u_needed < 27.5
    assert u8 > u_needed                                          # i.i.d. routing cannot reach 1.47x by dedup


@pytest.mark.nogpu
def test_receipt_bounds_the_unique_experts_per_verify_step():
    # All routed expert bytes of the T=8 step must cross DRAM within the measured time at peak bandwidth
    u_max = RECEIPT_T8_S * PEAK_BW / (LAYERS * EXPERT_BYTES)
    assert 60.0 < u_max < 61.0
    assert expected_unique(8) < u_max
    eff_t8 = expected_unique(8) * LAYERS * EXPERT_BYTES / (RECEIPT_T8_S * PEAK_BW)
    assert 0.90 < eff_t8 < 1.0                                    # i.i.d. routing: T=8 already near peak bandwidth
    eff_t1 = 8 * LAYERS * EXPERT_BYTES / (RECEIPT_T1_S * PEAK_BW)
    assert eff_t1 < 0.5                                           # T=1 streams 8 experts at under half of peak


# ---------------------------------------------------------------------------------------------------------------
# CUDA (skipped on CPU-only hosts): the device counts match bincount and do not change between runs
# ---------------------------------------------------------------------------------------------------------------

def test_cuda_exact_counts_equal_bincount_and_are_stable():
    dev = torch.device("cuda")
    for tokens in range(1, 9):
        g = torch.Generator().manual_seed(300 + tokens)
        flat = _routing(tokens, g).reshape(-1).to(dev)
        ref = torch.bincount(flat, minlength = E + 1)
        got = bsm.expert_counts_exact(flat, E + 1)
        assert torch.equal(got, ref), f"T={tokens}"
        for _ in range(3):
            assert torch.equal(bsm.expert_counts_exact(flat, E + 1), got)
