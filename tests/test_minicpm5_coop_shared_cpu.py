"""CPU checks for the shared-expert fold into CoopMK (EXL3_MOE_COOP_SHARED=1): eligibility, the expanded
tables (shared expert at expert index E = num_experts), the per-call (E, 1.0) slot and the shared-expert dispatch.

The CoopMK kernel is a MagicMock here (the kernel bridge is stubbed under CPU-only runs), so these tests check what the
Python side hands the kernel and which branch runs. The numerics of the fold (output versus the separate shared path)
need a GPU run and are not covered here.

Fake layers are plain objects built with object.__new__ and carry the attributes the code reads, with the MiniCPM5
routed-expert widths (hidden 2048, moe_intermediate 512, 160 experts, top-16)."""
import contextlib
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from exllamav3.modules import block_sparse_mlp as bsm
from exllamav3.modules.mlp import GatedMLP

pytestmark = pytest.mark.nogpu

HID, INTER, E, TOPK = 2048, 512, 160, 16
ROUTED_K = (4, 5, 6, 7)   # per-expert bitrates of a 5.03-style mixed layer
ARGS_COUNT = 34           # positional arguments of ext.CoopMK(...) in _coopmk_setup
ARG_HI, ARG_PTRS, ARG_K = 0, slice(1, 10), slice(13, 16)
ARG_HAD_G, ARG_ACT_OUT, ARG_D_OUT, ARG_CTR, ARG_OUT, ARG_PLAN = 22, 26, 27, 28, 29, 33


def lin(in_f, out_f, K = 8, mcg = False, mul1 = True, quant = "exl3", bias = None, trim = False):
    """A fake Linear with an EXL3 inner: the attributes _coopmk_setup and _coopmk_shared_lins read"""
    inner = SimpleNamespace(
        K = K, mcg = mcg, mul1 = mul1, bias = bias,
        trellis = torch.zeros(4, dtype = torch.int16),
        suh = torch.zeros(in_f, dtype = torch.half),
        svh = torch.zeros(out_f, dtype = torch.half),
    )
    return SimpleNamespace(quant_type = quant, in_features = in_f, out_features = out_f,
                           out_features_unpadded = out_f, trim_padded_out = trim, inner = inner)


def shared_mlp(K = 8, gate_out = INTER, down_out = HID, quant = "exl3", act = "silu", n_slices = 1, mcg = False):
    """A fake shared GatedMLP (MiniCPM5: one slice, silu, EXL3, out_dtype float) with a mocked forward"""
    se = object.__new__(GatedMLP)
    se.activation_fn = act
    se.act_limit = 0.0
    se.interm_div = 1.0
    se.out_dtype = torch.float
    se.gates = [lin(HID, gate_out, K, quant = quant, mcg = mcg) for _ in range(n_slices)]
    se.ups = [lin(HID, INTER, K, quant = quant, mcg = mcg) for _ in range(n_slices)]
    se.downs = [lin(INTER, down_out, K, quant = quant, mcg = mcg) for _ in range(n_slices)]
    se.forward = mock.Mock(side_effect = lambda x, params, out_dtype = None: torch.ones(x.shape[0], HID))
    return se


def layer(shared = None, top_k = TOPK, act = "silu", tp = False):
    """A BlockSparseMLP with the attributes of a loaded mixed-K layer (routed tables built as load_local does)"""
    m = object.__new__(bsm.BlockSparseMLP)
    m.key = "test.layers.5.mlp"
    m.device = torch.device("cpu")
    m.hidden_size = HID
    m.expert_size = HID
    m.intermediate_size = INTER
    m.intermediate_size_padded = INTER
    m.num_experts = E
    m.num_local_experts = E
    m.num_experts_per_tok = top_k
    m.gated = True
    m.activation_fn = act
    m.act_limit = 0.0
    m.act_limit2 = 0.0
    m.interm_dtype = torch.half
    m.mixedk_unified = True
    m.mixedk_mcg = False
    m.mixedk_mul1 = True
    m.cpu_split_first = None
    m.gates = [lin(HID, INTER, K = ROUTED_K[i % len(ROUTED_K)]) for i in range(E)]
    m.ups = [lin(HID, INTER, K = ROUTED_K[i % len(ROUTED_K)]) for i in range(E)]
    m.downs = [lin(INTER, HID, K = ROUTED_K[i % len(ROUTED_K)]) for i in range(E)]
    ptr = lambda ls, a: torch.tensor([getattr(l.inner, a).data_ptr() for l in ls], dtype = torch.long)
    m.mixedk_ptrs_gate_trellis, m.mixedk_ptrs_gate_suh, m.mixedk_ptrs_gate_svh = (
        ptr(m.gates, "trellis"), ptr(m.gates, "suh"), ptr(m.gates, "svh"))
    m.mixedk_ptrs_up_trellis, m.mixedk_ptrs_up_suh, m.mixedk_ptrs_up_svh = (
        ptr(m.ups, "trellis"), ptr(m.ups, "suh"), ptr(m.ups, "svh"))
    m.mixedk_ptrs_down_trellis, m.mixedk_ptrs_down_suh, m.mixedk_ptrs_down_svh = (
        ptr(m.downs, "trellis"), ptr(m.downs, "suh"), ptr(m.downs, "svh"))
    m.shared_experts = shared
    m.shared_gate = None
    m.shared_experts_post_norm = None
    m.routed_pre_norm = None
    m.routed_post_norm = None
    m.latent_in = None
    m.latent_out = None
    m.alt_residual_channel = False
    m.router_pre_norm = None
    m.routing_gate = object()
    m.routing_cfg = None
    m.routing_device = None
    m.routing_fn = mock.Mock()
    m.tp_reduce = tp
    m.cpu_offload = False
    m.bc = None
    m.bc_sh_exp = False
    m.coopmk = None
    m.coopmk_out = None
    m.coopmk_has_shared = False
    m.coopmk_sel_sh = None
    m.coopmk_rw_sh = None
    m.moe_row = None
    m.moe_row_out = None
    m.moe_row_tried = True
    return m


@pytest.fixture
def cls(monkeypatch):
    """ext.CoopMK as a MagicMock class, and the CoopMK switch on for the layer (the fake device is CPU)"""
    mock_cls = mock.MagicMock(name = "CoopMK")
    monkeypatch.setattr(bsm.ext, "CoopMK", mock_cls, raising = False)
    monkeypatch.setattr(bsm, "_coop_mixedk_enabled", lambda *a, **k: True)
    monkeypatch.setattr(bsm, "COOP_SHARED", False)
    return mock_cls


def enable(monkeypatch):
    monkeypatch.setattr(bsm, "COOP_SHARED", True)


def build(**kw):
    m = layer(**kw)
    m._coopmk_setup()
    return m


def routed_batch(bsz, top_k = TOPK, seed = 0):
    g = torch.Generator().manual_seed(seed)
    sel = torch.stack([torch.randperm(E, generator = g)[:top_k] for _ in range(bsz)])
    w = torch.rand(bsz, top_k, generator = g).half()
    return sel, w


@contextlib.contextmanager
def no_host_reads():
    """Fails the block if a tensor is read back to the host (item / tolist / cpu / numpy)"""
    def boom(*a, **k):
        raise AssertionError("host read inside the CoopMK decode call")
    with mock.patch.object(torch.Tensor, "item", boom), mock.patch.object(torch.Tensor, "tolist", boom), \
            mock.patch.object(torch.Tensor, "cpu", boom), mock.patch.object(torch.Tensor, "numpy", boom):
        yield


# ---------------------------------------------------------------------------------------------------------------------
# Switch

def test_module_default_is_off():
    if "EXL3_MOE_COOP_SHARED" not in os.environ:
        assert bsm.COOP_SHARED is False
    assert bsm.COOP_SHARED == (os.environ.get("EXL3_MOE_COOP_SHARED", "0") == "1")


def test_append_ptr_adds_one_long_entry():
    t = torch.tensor([10, 20], dtype = torch.long)
    out = bsm._coopmk_append_ptr(t, 30, torch.device("cpu"))
    assert out.dtype == torch.long and out.tolist() == [10, 20, 30]


# ---------------------------------------------------------------------------------------------------------------------
# Eligibility

@pytest.mark.parametrize("K", [8, 6])
def test_eligible_matching_exl3_shared_expert(monkeypatch, cls, K):
    enable(monkeypatch)
    sh = shared_mlp(K = K)
    m = layer(shared = sh)
    got = m._coopmk_shared_lins(HID, INTER, HID)
    assert got is not None
    assert got == (sh.gates[0], sh.ups[0], sh.downs[0])


@pytest.mark.parametrize("case", [
    "switch_off", "gate_inter_mismatch", "down_width_mismatch", "fp16_shared", "shared_gate", "shared_post_norm",
    "routed_post_norm", "routed_pre_norm", "latent_out", "alt_residual", "shared_gelu", "bias", "unsupported_K",
    "two_slices", "not_gated_mlp", "codebook_mismatch", "act_limit2", "silu_softcap_routed", "trimmed_down",
])
def test_ineligible_shared_expert_is_rejected(monkeypatch, cls, case):
    sh = shared_mlp()
    m = layer(shared = sh)
    if case == "switch_off":
        pass
    else:
        enable(monkeypatch)
    if case == "gate_inter_mismatch":
        sh = shared_mlp(gate_out = 256)
        m.shared_experts = sh
    elif case == "down_width_mismatch":
        sh = shared_mlp(down_out = 1024)
        m.shared_experts = sh
    elif case == "fp16_shared":
        sh = shared_mlp(quant = "fp16")
        m.shared_experts = sh
    elif case == "shared_gate":
        m.shared_gate = object()
    elif case == "shared_post_norm":
        m.shared_experts_post_norm = object()
    elif case == "routed_post_norm":
        m.routed_post_norm = object()
    elif case == "routed_pre_norm":
        m.routed_pre_norm = object()
    elif case == "latent_out":
        m.latent_out = object()
    elif case == "alt_residual":
        m.alt_residual_channel = True
    elif case == "shared_gelu":
        sh.activation_fn = "gelu"
    elif case == "bias":
        sh.ups[0].inner.bias = torch.zeros(INTER, dtype = torch.half)
    elif case == "unsupported_K":
        sh.gates[0].inner.K = 2.25
    elif case == "two_slices":
        sh.gates.append(lin(HID, INTER))
        sh.ups.append(lin(HID, INTER))
        sh.downs.append(lin(INTER, HID))
    elif case == "not_gated_mlp":
        m.shared_experts = SimpleNamespace(activation_fn = "silu")
    elif case == "codebook_mismatch":
        sh.gates[0].inner.mcg = True
        sh.gates[0].inner.mul1 = False
    elif case == "act_limit2":
        m.act_limit2 = 7.0
    elif case == "silu_softcap_routed":
        m.activation_fn = "silu_softcap"
    elif case == "trimmed_down":
        sh.downs[0].trim_padded_out = True
        sh.downs[0].out_features_unpadded = HID - 128
    assert m._coopmk_shared_lins(HID, INTER, HID) is None


def test_no_shared_expert_is_not_eligible(monkeypatch, cls):
    enable(monkeypatch)
    assert layer(shared = None)._coopmk_shared_lins(HID, INTER, HID) is None


# ---------------------------------------------------------------------------------------------------------------------
# Tables handed to ext.CoopMK

@pytest.mark.parametrize("K", [8, 6])
def test_setup_appends_shared_as_expert_E(monkeypatch, cls, K):
    enable(monkeypatch)
    sh = shared_mlp(K = K)
    m = build(shared = sh)
    assert m.coopmk_has_shared
    args = cls.call_args.args
    assert len(args) == ARGS_COUNT
    assert args[ARG_HI] == HID
    assert args[33] == bsm.COOPMK_PLAN

    shared_lins = (sh.gates[0], sh.ups[0], sh.downs[0])
    expected = [getattr(l.inner, a).data_ptr() for l in shared_lins for a in ("trellis", "suh", "svh")]
    for tab, ptr in zip(args[ARG_PTRS], expected):
        assert tab.shape == (E + 1,) and tab.dtype == torch.long
        assert int(tab[E]) == ptr

    # routed entries are unchanged and the layer's own tables are not extended in place
    assert torch.equal(args[1][:E], m.mixedk_ptrs_gate_trellis)
    assert torch.equal(args[7][:E], m.mixedk_ptrs_down_trellis)
    assert m.mixedk_ptrs_gate_trellis.shape == (E,)

    # bitrate codes: routed codes then the shared code at index E, for gate, up and down
    routed_codes = [bsm._coopmk_code(l.inner.K) for l in m.gates]
    for tab in args[ARG_K]:
        assert tab.shape == (E + 1,) and tab.dtype == torch.int32
    k_gate, k_up, k_down = args[13], args[14], args[15]
    assert k_gate[:E].tolist() == routed_codes
    assert int(k_gate[E]) == K and int(k_up[E]) == K and int(k_down[E]) == K


def test_setup_sizes_scratch_for_top_k_plus_one_slots(monkeypatch, cls):
    enable(monkeypatch)
    m = build(shared = shared_mlp())
    args = cls.call_args.args
    slots = bsm.MAX_BSZN * (TOPK + 1)
    assert slots == 136 <= 256
    assert args[ARG_HAD_G].shape == (slots, HID)
    assert args[ARG_ACT_OUT].shape == (slots, INTER)
    assert args[ARG_D_OUT].shape == (slots, HID)
    assert args[ARG_OUT].shape == (bsm.MAX_BSZN, HID)
    assert args[ARG_CTR].numel() == slots * (INTER // 128) + bsm.MAX_BSZN * (HID // 128) + 2 + (slots + 1) + slots
    assert m.coopmk_sel_sh.shape == (bsm.MAX_BSZN, TOPK + 1)
    assert m.coopmk_rw_sh.shape == (bsm.MAX_BSZN, TOPK + 1)


def test_setup_static_sel_rw_last_column(monkeypatch, cls):
    enable(monkeypatch)
    m = build(shared = shared_mlp())
    assert m.coopmk_sel_sh.dtype == torch.long and bool((m.coopmk_sel_sh[:, TOPK] == E).all())
    assert m.coopmk_rw_sh.dtype == torch.half and bool((m.coopmk_rw_sh[:, TOPK] == 1.0).all())


def test_setup_without_fold_keeps_routed_tables(monkeypatch, cls):
    m = build(shared = shared_mlp())
    assert not m.coopmk_has_shared and m.coopmk_sel_sh is None and m.coopmk_rw_sh is None
    args = cls.call_args.args
    assert args[1].shape == (E,)
    assert args[13].shape == (E,) and args[14].shape == (E,) and args[15].shape == (E,)
    assert args[ARG_HAD_G].shape == (bsm.MAX_BSZN * TOPK, HID)


def test_ineligible_shared_keeps_routed_tables(monkeypatch, cls):
    enable(monkeypatch)
    m = build(shared = shared_mlp(gate_out = 256))
    assert not m.coopmk_has_shared
    args = cls.call_args.args
    assert args[1].shape == (E,) and args[13].shape == (E,)


@pytest.mark.parametrize("top_k, folded", [(31, True), (32, False)])
def test_slot_bound_gates_the_fold(monkeypatch, cls, top_k, folded):
    enable(monkeypatch)
    m = build(shared = shared_mlp(), top_k = top_k)
    assert m.coopmk_has_shared is folded
    assert cls.call_args.args[ARG_HAD_G].shape[0] == bsm.MAX_BSZN * (top_k + (1 if folded else 0))


# ---------------------------------------------------------------------------------------------------------------------
# Dispatch predicate

@pytest.mark.parametrize("bsz, params, tp, expect", [
    (1, {}, False, True),
    (8, {}, False, True),
    (9, {}, False, False),
    (1, {}, True, False),
    (8, {"capture_sens": True}, False, False),
    (8, {"capture_qmaps": True}, False, False),
    (1, {"activate_all_experts": True}, False, False),
    (1, {"tp_warmup": True}, False, False),
    (1, {"autosplit_measure": True}, False, False),
])
def test_fold_predicate(monkeypatch, cls, bsz, params, tp, expect):
    enable(monkeypatch)
    m = build(shared = shared_mlp(), tp = tp)
    assert m._coopmk_fold_now(params, bsz) is expect


def test_fold_predicate_false_without_fold(monkeypatch, cls):
    m = build(shared = shared_mlp())
    assert m._coopmk_fold_now({}, 1) is False


# ---------------------------------------------------------------------------------------------------------------------
# Forward: the slot is appended with no host read; the shared expert is skipped only when folded

def _run_forward(m, bsz, sel, w):
    m.routing_fn = mock.Mock(return_value = (sel, w))
    x = torch.randn(bsz, HID).half()

    def fake_run(y, s, r, *a):
        m.coopmk_out[:y.shape[0]].fill_(3.0)   # stands in for the kernel's routed sum

    m.coopmk.run.side_effect = fake_run
    return x


@pytest.mark.parametrize("bsz", [1, 8])
def test_fold_appends_shared_slot_and_skips_shared_forward(monkeypatch, cls, bsz):
    enable(monkeypatch)
    sh = shared_mlp()
    m = build(shared = sh)
    sel, w = routed_batch(bsz)
    x = _run_forward(m, bsz, sel, w)
    sel_buf, rw_buf = m.coopmk_sel_sh, m.coopmk_rw_sh

    with no_host_reads():
        out = m._forward_rows(x, {})

    m.coopmk.run.assert_called_once()
    y_arg, s_arg, r_arg, sh_arg, a, b, c = m.coopmk.run.call_args.args
    assert y_arg.shape == (bsz, HID)
    assert sh_arg is None and (a, b, c) == (-1, -1, -1)
    assert s_arg.shape == (bsz, TOPK + 1) and s_arg.dtype == torch.long
    assert torch.equal(s_arg[:, :TOPK], sel)
    assert bool((s_arg[:, TOPK] == E).all())
    assert r_arg.shape == (bsz, TOPK + 1) and r_arg.dtype == torch.half
    assert torch.equal(r_arg[:, :TOPK], w)
    assert bool((r_arg[:, TOPK] == 1.0).all())
    assert s_arg.data_ptr() == sel_buf.data_ptr() and r_arg.data_ptr() == rw_buf.data_ptr()
    sh.forward.assert_not_called()
    assert out.shape == (bsz, HID)
    assert bool((out == 3.0).all())             # no residual add of the shared output on top of the kernel sum


@pytest.mark.parametrize("bsz", [1, 8])
def test_fold_off_runs_separate_shared_expert(monkeypatch, cls, bsz):
    sh = shared_mlp()
    m = build(shared = sh)
    assert not m.coopmk_has_shared
    sel, w = routed_batch(bsz)
    x = _run_forward(m, bsz, sel, w)

    out = m._forward_rows(x, {})

    s_arg = m.coopmk.run.call_args.args[1]
    assert s_arg.shape == (bsz, TOPK) and torch.equal(s_arg, sel)
    sh.forward.assert_called_once()
    assert bool((out == 4.0).all())             # 3.0 from the routed sum plus the separate shared output of 1.0


def test_fold_then_tp_falls_back_to_separate_shared(monkeypatch, cls):
    enable(monkeypatch)
    m = build(shared = shared_mlp(), tp = True)
    assert m.coopmk_has_shared
    assert m._coopmk_fold_now({}, 1) is False


def test_prefill_shape_is_not_folded(monkeypatch, cls):
    enable(monkeypatch)
    m = build(shared = shared_mlp())
    assert m._coopmk_fold_now({}, bsm.MAX_BSZN + 1) is False


# ---------------------------------------------------------------------------------------------------------------------
# Cross-patch: the whole-forward graph records one graph per (B, T), so the static sel / rw buffers serve several row counts; and
# EXL3_MOE_ROW_SILU=1 puts the one-row device MoE ahead of CoopMK at B=1

def test_fold_buffers_serve_several_row_keys_without_host_reads(monkeypatch, cls):
    """B*T = 1, 8, 1, 8 on one layer (the P3 keys for decode and DSpark verify) share sel_sh / rw_sh. Each call rewrites
    its own rows, the (E, 1.0) column survives every key, and the shared forward is never called."""
    enable(monkeypatch)
    sh = shared_mlp()
    m = build(shared = sh)
    sel_buf, rw_buf = m.coopmk_sel_sh, m.coopmk_rw_sh
    seen = []

    def fake_run(y, s, r, *a):
        seen.append((s.clone(), r.clone()))
        m.coopmk_out[:y.shape[0]].fill_(3.0)

    m.coopmk.run.side_effect = fake_run
    for bsz, seed in ((1, 1), (8, 2), (1, 3), (8, 4)):
        sel, w = routed_batch(bsz, seed = seed)
        m.routing_fn = mock.Mock(return_value = (sel, w))
        x = torch.randn(bsz, HID).half()
        with no_host_reads():
            out = m._forward_rows(x, {})
        s_arg, r_arg = seen[-1]
        assert s_arg.shape == (bsz, TOPK + 1) and r_arg.shape == (bsz, TOPK + 1)
        assert torch.equal(s_arg[:, :TOPK], sel) and torch.equal(r_arg[:, :TOPK], w)
        assert bool((s_arg[:, TOPK] == E).all()) and bool((r_arg[:, TOPK] == 1.0).all())
        assert bool((out == 3.0).all())
    assert sel_buf is m.coopmk_sel_sh and rw_buf is m.coopmk_rw_sh
    sh.forward.assert_not_called()


@pytest.mark.parametrize("bsz", [1, 8])
def test_moe_row_bound_adds_the_shared_expert_exactly_once(monkeypatch, cls, bsz):
    """With the one-row device MoE bound (EXL3_MOE_ROW_SILU=1) and the fold on: B=1 takes MoeRow, which adds the shared
    expert itself and returns before CoopMK (shared_folded is never set); B=8 takes CoopMK with the fold. Output is
    routed + shared once (3.0 = 2.0 + 1.0), never twice (4.0) or not at all (2.0)."""
    enable(monkeypatch)
    sh = shared_mlp()
    m = build(shared = sh)
    m.moe_row = object()
    m.moe_row_tried = True
    m._moe_row_forward = mock.Mock(return_value = torch.full((1, HID), 2.0).half())
    sel, w = routed_batch(bsz)
    m.routing_fn = mock.Mock(return_value = (sel, w))
    m.coopmk.run.side_effect = lambda y, s, r, *a: m.coopmk_out[:y.shape[0]].fill_(3.0)
    x = torch.randn(bsz, HID).half()
    out = m._forward_rows(x, {})
    if bsz == 1:
        m._moe_row_forward.assert_called_once()
        m.coopmk.run.assert_not_called()
        sh.forward.assert_called_once()           # the separate shared add
        assert bool((out == 3.0).all())
    else:
        m._moe_row_forward.assert_not_called()
        m.coopmk.run.assert_called_once()
        sh.forward.assert_not_called()           # folded: the kernel carries it
        assert bool((out == 3.0).all())
