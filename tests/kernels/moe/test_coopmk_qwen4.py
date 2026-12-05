"""CoopMK, the cooperative mixed-K decode MoE (exl3_moe_coopmk.cu, ext.CoopMK), at the Qwen4-35B-A3B shape
(H = 2048, I = 512, E = 256, top-8): silu experts with per-expert bitrates, against the testlib EXL3 linear reference.

The object is built the way BlockSparseMLP._coopmk_setup builds it (bitrate codes, pointer tables, scratch buffers,
the layer's launch plan), then run on routed rows with fixed selections and weights. Checked for every launch plan
(1..4) and both codebooks, with integer bitrates and with the half-integer rates 2.5 / 3.5 (the coop path's extension).
"""

import pytest
import torch
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import generator, rand_linear
from testlib.moe import exl3_linear_ref

H, I, E, TOPK, MAX_BSZN = 2048, 512, 256, 8, 8
REL_TOL = 2e-3


def coopmk_code(K):
    """Bitrate code of the CoopMK K tables (block_sparse_mlp._coopmk_code): K for integers 1..8, 8 + bits for 1.5/2.5/3.5"""
    f = float(K)
    if f == int(f) and 1 <= int(f) <= 8:
        return int(f)
    assert f in (1.5, 2.5, 3.5), K
    return 8 + int(f)


def build(Kg, Ku, Kd, codebook, seed, device, plan):
    gen = generator(seed)
    ex = {}
    for name, (k, n), kk in (("g", (H, I), Kg), ("u", (H, I), Ku), ("d", (I, H), Kd)):
        ex[name] = [rand_linear(k, n, float(kk[e]), gen, device) for e in range(E)]
    ptrs = {name: [torch.tensor([ex[name][e][p].data_ptr() for e in range(E)], dtype = torch.long, device = device)
                   for p in ("trellis", "suh", "svh")] for name in ("g", "u", "d")}
    kt = {name: torch.tensor([coopmk_code(k) for k in kk], dtype = torch.int32, device = device)
          for name, kk in (("g", Kg), ("u", Ku), ("d", Kd))}
    slots = MAX_BSZN * TOPK
    buf = lambda shape, dtype: torch.zeros(shape, dtype = dtype, device = device)
    ctr = buf((slots * (I // 128) + MAX_BSZN * (H // 128) + 2 + (slots + 1) + slots,), torch.int)
    out = buf((MAX_BSZN, H), torch.float)
    mcg, mul1 = codebook == "mcg", codebook == "mul1"
    cm = ext.CoopMK(
        H,
        *ptrs["g"], *ptrs["u"], *ptrs["d"],
        None, None, None,
        kt["g"], kt["u"], kt["d"],
        mcg, mul1, 0, 0.0, 0.0, True,               # act 0 = silu, ungated limits, gated
        buf((slots, H), torch.half), buf((slots, H), torch.half),
        buf((slots, I), torch.half), buf((slots, I), torch.half), buf((slots, I), torch.half),
        buf((slots, H), torch.float), ctr, out,
        None, -1, -1, plan,
    )
    return cm, ex, out


def reference(x, sel, w, ex, Kg, Ku, Kd, codebook):
    """Routed sum of one row (fp32, H): sum_s w_s * Wd_e(silu(Wg_e x) * (Wu_e x)) with the testlib EXL3 reference"""
    out = torch.zeros(H, dtype = torch.float, device = x.device)
    for s, e in enumerate(sel):
        g = exl3_linear_ref(x.view(1, H), *(ex["g"][e][p] for p in ("trellis", "suh", "svh")), float(Kg[e]), codebook)
        u = exl3_linear_ref(x.view(1, H), *(ex["u"][e][p] for p in ("trellis", "suh", "svh")), float(Ku[e]), codebook)
        a = (F.silu(g.float()) * u.float()).half()
        d = exl3_linear_ref(a, *(ex["d"][e][p] for p in ("trellis", "suh", "svh")), float(Kd[e]), codebook)
        out += float(w[s]) * d.float().view(H)
    return out


def run_case(device, seed, codebook, plan, Kpool):
    gen = torch.Generator().manual_seed(seed)
    pick = lambda: [Kpool[i] for i in torch.randint(0, len(Kpool), (E,), generator = gen).tolist()]
    Kg, Ku, Kd = pick(), pick(), pick()
    cm, ex, out = build(Kg, Ku, Kd, codebook, seed, device, plan)
    x = (torch.randn(H, generator = gen) * 0.5).half().to(device)
    sel = torch.randperm(E, generator = gen)[:TOPK].tolist()
    w = torch.softmax(torch.randn(TOPK, generator = gen), dim = -1).half()
    cm.run(x.view(1, H), torch.tensor([sel], dtype = torch.long, device = device),
           w.view(1, TOPK).to(device), None, -1, -1, -1)
    torch.cuda.synchronize()
    got = out[0].clone()
    ref = reference(x.to(device), sel, w, ex, Kg, Ku, Kd, codebook)
    max_abs = (got - ref).abs().max().item()
    rel = max_abs / max(ref.abs().max().item(), 1e-12)
    print(f"\nCoopMK plan {plan} {codebook} K {sorted(set(Kpool))}: max_abs {max_abs:.3e}  rel {rel:.3e}  "
          f"variants A {cm.stage_variants(0, -1)} B {cm.stage_variants(1, -1)}")
    assert rel < REL_TOL, rel


@pytest.mark.parametrize("plan", [1, 2, 3, 4])
@torch.inference_mode()
def test_coopmk_qwen4_shape_integer_k(device, plan):
    # CoopMK instantiates the mul1 codebook only (exl3_moe_coopmk.cu); the layer sets it up for mul1 layers only
    run_case(device, seed = 21 + plan, codebook = "mul1", plan = plan, Kpool = [2, 3, 4, 5, 6])


@torch.inference_mode()
def test_coopmk_qwen4_shape_half_integer_k(device):
    run_case(device, seed = 31, codebook = "mul1", plan = 3, Kpool = [2.5, 3.5, 4])


@torch.inference_mode()
def test_coopmk_refuses_mcg_codebook(device):
    Ks = [3] * E
    with pytest.raises(RuntimeError, match = "only the mul1 codebook"):
        build(Ks, Ks, Ks, "mcg", 41, device, 3)

