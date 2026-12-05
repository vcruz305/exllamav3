"""ext.MoeRow, the one-row decode MoE (exl3_moe_row.cu), against a reference built from the testlib EXL3 linear reference.

Qwen4-35B-A3B shape (H = 2048, I = 512, E = 256, top-8): silu experts with the standard softmax router (route_std),
per-expert integer bitrates. The Inkling silu_softcap / DS3 sigmoid-group router is kept as a regression of the
kernel's original mode. Reference for one row y (fp32 router, the routing_std definition):
    logits = gate^T y (fp32), sel = top-8 by logit, w = softmax over the selected logits
    per selected expert e: g = Wg_e y, u = Wu_e y (EXL3, fp16), a = act(g) * u (fp16), out += w_s * Wd_e a
Also checks the sigmoid-gated combine the shared expert uses (ext.add_sigmoid_gate_proj) against its formula.
"""

from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from testlib.exl3 import generator, rand_linear
from testlib.moe import exl3_linear_ref

H, I, E, TOPK = 2048, 512, 256, 8
CB = {"3inst": 0, "mcg": 1, "mul1": 2}
REL_TOL = 2e-3   # fp16 gate / up / activation / down rounding, relative to the largest output


def build_experts(Kg, Ku, Kd, seed, device):
    """{g|u|d: [{trellis, suh, svh}] * E} on device, one bitrate per expert and linear (integers 1..8)"""
    gen = generator(seed)
    ex = {}
    for name, (k, n), kk in (("g", (H, I), Kg), ("u", (H, I), Ku), ("d", (I, H), Kd)):
        ex[name] = [rand_linear(k, n, float(kk[e]), gen, device) for e in range(E)]
    return ex


def ptr_table(ex, device):
    """int64 (9, E): rows (linear g, u, d) x (trellis, suh, svh), as the layer builds them (ExlMoeRow ptrs)"""
    rows = [[ex[L][e][p].data_ptr() for e in range(E)] for L in ("g", "u", "d") for p in ("trellis", "suh", "svh")]
    return torch.tensor(rows, dtype = torch.long, device = device)


def reference(y, gate_t, ex, Kg, Ku, Kd, codebook, act, caps, std, bias, scale):
    """Expected routed sum (fp32, H) and the selected experts, from the testlib EXL3 linear reference"""
    logits = gate_t.float() @ y.float()                              # (E,) fp32 router
    if std:
        topv, topi = logits.topk(TOPK)
        w = torch.softmax(topv, dim = -1)
    else:
        s = torch.sigmoid(logits)
        topi = (s + bias).topk(TOPK).indices
        w = s[topi] / s[topi].sum() * scale
    out = torch.zeros(H, dtype = torch.float, device = y.device)
    for k, e in enumerate(topi.tolist()):
        g = exl3_linear_ref(y.view(1, H), *(ex["g"][e][p] for p in ("trellis", "suh", "svh")), float(Kg[e]), codebook)
        u = exl3_linear_ref(y.view(1, H), *(ex["u"][e][p] for p in ("trellis", "suh", "svh")), float(Ku[e]), codebook)
        if act == "silu":
            a = (F.silu(g.float()) * u.float()).half()
        else:
            cg, cu = caps
            a = (torch.tanh(g.float() / cg) * cg * torch.sigmoid(g.float()) * (torch.tanh(u.float() / cu) * cu)).half()
        d = exl3_linear_ref(a, *(ex["d"][e][p] for p in ("trellis", "suh", "svh")), float(Kd[e]), codebook)
        assert torch.isfinite(a).all() and torch.isfinite(d).all(), \
            "fp16 intermediate overflow in the reference: the synthetic input is too large"
        out += w[k] * d.float().view(H)
    return out, sorted(topi.tolist())


def run_case(device, seed, codebook, act, std, caps = (0.0, 0.0), scale = 1.0):
    gen = torch.Generator().manual_seed(seed)
    kk = lambda: torch.randint(2, 5, (E,), generator = gen).tolist()      # mixed bitrates 2..4 per expert
    Kg, Ku, Kd = kk(), kk(), kk()
    ex = build_experts(Kg, Ku, Kd, seed, device)
    gate_t = (torch.randn(E, H, generator = gen) * 0.05).half().to(device)
    bias = None if std else (torch.randn(E, generator = gen) * 0.1).float().to(device)
    y = (torch.randn(H, generator = gen) * 0.1).half().to(device)     # keeps gate / up / activation inside fp16 range

    cb = CB[codebook]
    mr = ext.MoeRow(
        H = H, I = I, E = E, top_k = TOPK, ptrs = ptr_table(ex, device),
        kt = torch.tensor([Kg, Ku, Kd], dtype = torch.int32, device = device), cb = cb,
        cap_g = float(caps[0]), cap_u = float(caps[1]), gate_t = gate_t, bias_f32 = bias, route_scale = scale,
        act_silu = int(act == "silu"), route_std = std)
    out = torch.empty(H, dtype = torch.float, device = device)
    mr.forward(y, out)
    torch.cuda.synchronize()

    ref, ref_sel = reference(y, gate_t, ex, Kg, Ku, Kd, codebook, act, caps, std, bias, scale)
    got_sel = sorted(mr.sel.view(-1).tolist())
    max_abs = (out - ref.to(device)).abs().max().item()
    rel = max_abs / max(ref.abs().max().item(), 1e-12)
    print(f"\n{act} {'std' if std else 'ds3'} {codebook}: max_abs {max_abs:.3e}  rel {rel:.3e}  "
          f"selection {'match' if got_sel == ref_sel else 'MISMATCH'}")
    assert got_sel == ref_sel, (got_sel, ref_sel)
    assert rel < REL_TOL, rel


@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@torch.inference_mode()
def test_silu_standard_router_qwen4_shape(device, codebook):
    run_case(device, seed = 11, codebook = codebook, act = "silu", std = True)


@torch.inference_mode()
def test_silu_softcap_sigmoid_group_regression(device):
    # The original Inkling-2 mode (softcapped SwiGLU, DS3 sigmoid router with selection bias) must be unchanged
    run_case(device, seed = 12, codebook = "mul1", act = "silu_softcap", std = False, caps = (7.0, 7.0), scale = 2.5)


@torch.inference_mode()
def test_add_sigmoid_gate_proj_is_routed_plus_gated_shared(device):
    # Combine used for the shared expert: z += sigmoid(x . w) * y (y = shared expert output, fp32)
    gen = torch.Generator().manual_seed(5)
    y = torch.randn(1, H, generator = gen).float().to(device)           # shared expert output
    x = torch.randn(1, H, generator = gen).half().to(device)            # MoE input
    w = (torch.randn(H, generator = gen) * 0.05).half().to(device).view(H, 1)   # shared_expert_gate weight (H, 1)
    z = torch.randn(1, H, generator = gen).float().to(device)
    z0 = z.clone()
    ext.add_sigmoid_gate_proj(y, x, z, w)
    torch.cuda.synchronize()
    gate = torch.sigmoid((x.float() @ w.float().view(H, 1)))
    ref = z0 + gate * y
    print(f"\nadd_sigmoid_gate_proj: max_abs {(z - ref).abs().max().item():.3e}")
    torch.testing.assert_close(z, ref, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("out_dtype", [None, torch.half])
@torch.inference_mode()
def test_row_forward_shared_expert_combine(device, gated, out_dtype):
    # BlockSparseMLP._moe_row_forward on a stub layer, real ext.MoeRow: routed sum plus the shared expert, sigmoid-gated
    # by shared_gate (or added as is), returned in out_dtype the way the general path returns it
    gen = torch.Generator().manual_seed(9)
    K = [3] * E
    ex = build_experts(K, K, K, 9, device)
    gate_t = (torch.randn(E, H, generator = gen) * 0.05).half().to(device)
    mr = ext.MoeRow(
        H = H, I = I, E = E, top_k = TOPK, ptrs = ptr_table(ex, device),
        kt = torch.tensor([K, K, K], dtype = torch.int32, device = device), cb = 2, cap_g = 0.0, cap_u = 0.0,
        gate_t = gate_t, bias_f32 = None, route_scale = 1.0, act_silu = 1, route_std = True)
    x = (torch.randn(1, 1, H, generator = gen) * 0.1).half().to(device)
    shared = torch.randn(1, 1, H, generator = gen).float().to(device)
    w = (torch.randn(H, 1, generator = gen) * 0.05).half().to(device)
    routed = torch.empty(H, dtype = torch.float, device = device)
    mr.forward(x.view(-1), routed)

    stub = SimpleNamespace(
        moe_row = mr, moe_row_out = torch.empty(1, H, dtype = torch.float, device = device), expert_size = H,
        shared_experts = SimpleNamespace(forward = lambda x, params: shared),
        shared_gate = SimpleNamespace(inner = SimpleNamespace(weight = w)) if gated else None)
    got = BlockSparseMLP._moe_row_forward(cast(BlockSparseMLP, stub), x, {}, out_dtype)
    torch.cuda.synchronize()

    gate = torch.sigmoid(x.float().view(1, H) @ w.float()).view(()) if gated else 1.0
    ref = routed + gate * shared.view(H)
    assert got.dtype == (out_dtype or torch.float) and got.shape == x.shape
    rel = ((got.float().view(H) - ref).abs().max() / ref.abs().max()).item()
    print(f"\nshared combine gated {gated} out {out_dtype}: rel {rel:.3e}")
    assert rel < (1e-3 if out_dtype else 1e-5), rel
