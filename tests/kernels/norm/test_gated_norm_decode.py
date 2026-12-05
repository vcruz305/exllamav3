"""Sigmoid-gated GDN output norm on the decode path (qwen4_moe / qwen4_exp: output_gate_type "sigmoid").

Decode reaches the fused kernel two ways, and each must run as one native launch:
  - the BC graph path: BC_GatedRMSNorm (bf16 core output, fp32 gate z, fp16 output), the norm that
    BC_GatedDeltaNetSplit runs through norm->run_gr. Driven here through BC_GatedRMSNorm.run (the same dispatch).
  - the eager module path: GatedRMSNorm.forward with an fp32 or bf16 core output and an fp32 gate (3051170).
The result is checked against a float64 reference. The eager path is counted with torch.profiler: exactly one CUDA
kernel, a gated_rms_norm launch, and a negative control shows that the torch expression it replaces launches several.
"""

import pytest
import torch
from torch import nn

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.gated_rmsnorm import GatedRMSNorm

# Qwen4-35B-A3B GDN output norm: 32 value heads of head dim 128; one decode token is 32 rows of 128
NV, HV = 32, 128
EPS = 1e-6
TOL = dict(rtol = 6e-4, atol = 1e-7)     # fp16 output: one round-to-nearest (see test_gated_rms_norm.py)


def ref_sigmoid(x, w, g):
    xd = x.double()
    rms = torch.rsqrt(xd.pow(2).mean(-1, keepdim = True) + EPS)
    return xd * rms * w.double() * torch.sigmoid(g.double())


def torch_sigmoid_norm(x, w, g):
    """The op-by-op expression the fused kernel replaces (GatedRMSNorm.forward_torch, sigmoid, fp32)"""
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + EPS)
    h = w.to(torch.float32) * h
    h = h * torch.sigmoid(g.to(torch.float32))
    return h.to(torch.half)


def make_norm(device, w_dtype):
    # Built like GatedRMSNorm.tp_import: no config, the weight and the BC object set by hand
    norm = GatedRMSNorm(None, "linear_attn.norm", EPS, out_dtype = torch.half, gate_activation = "sigmoid")
    norm.device = device
    w = (torch.randn(HV, device = device) * 0.5 + 1.0).to(w_dtype)
    norm.weight = nn.Parameter(w, requires_grad = False)
    norm.bc = ext.BC_GatedRMSNorm(norm.weight, EPS, 0.0, 1, False, 1)
    return norm


def cuda_kernels(prof):
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


@pytest.mark.parametrize("w_dtype", [torch.float, torch.bfloat16])
@torch.inference_mode()
def test_bc_decode_sigmoid_norm_matches_reference(device, w_dtype):
    # BC_GatedDeltaNetSplit decode dtypes: bf16 core output, fp32 gate, fp16 output
    torch.manual_seed(1)
    x = (torch.randn(NV, HV, device = device) * 3).to(torch.bfloat16)
    g = (torch.randn(NV, HV, device = device) * 2).float()
    w = (torch.randn(HV, device = device) * 0.5 + 1.0).to(w_dtype)
    y = torch.empty(NV, HV, dtype = torch.half, device = device)
    ext.BC_GatedRMSNorm(w, EPS, 0.0, 1, False, 1).run(x, y, g)
    torch.cuda.synchronize()
    torch.testing.assert_close(y.double(), ref_sigmoid(x, w, g), **TOL)
    err = (y.double() - ref_sigmoid(x, w, g)).abs().max().item()
    print(f"\nBC decode sigmoid norm (w {w_dtype}): max_abs {err:.3e}")


@pytest.mark.parametrize("w_dtype", [torch.float, torch.bfloat16])
@pytest.mark.parametrize("x_dtype", [torch.float, torch.bfloat16])
@torch.inference_mode()
def test_module_sigmoid_decode_matches_reference(device, w_dtype, x_dtype):
    torch.manual_seed(2)
    norm = make_norm(device, w_dtype)
    x = (torch.randn(1, 1, NV, HV, device = device) * 3).to(x_dtype)
    g = (torch.randn(1, 1, NV, HV, device = device) * 2).float()
    y = norm.forward(x, None, gate = g)
    torch.cuda.synchronize()
    assert y.dtype == torch.half and y.shape == x.shape
    torch.testing.assert_close(y.double(), ref_sigmoid(x, norm.weight, g), **TOL)


@torch.inference_mode()
def test_module_sigmoid_decode_is_one_native_launch(device):
    norm = make_norm(device, torch.float)
    x = (torch.randn(1, 1, NV, HV, device = device) * 3).float()
    g = (torch.randn(1, 1, NV, HV, device = device) * 2).float()
    norm.forward(x, None, gate = g)          # warm up the module and the kernel
    torch.cuda.synchronize()
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CUDA]) as prof:
        norm.forward(x, None, gate = g)
        torch.cuda.synchronize()
    names = cuda_kernels(prof)
    print(f"\nfused sigmoid norm, decode row: CUDA launches {len(names)}: {names}")
    assert len(names) == 1 and "gated_rms_norm" in names[0], names

    # Negative control: the torch expression this replaces launches several kernels
    torch_sigmoid_norm(x, norm.weight, g)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CUDA]) as prof_t:
        torch_sigmoid_norm(x, norm.weight, g)
        torch.cuda.synchronize()
    names_t = cuda_kernels(prof_t)
    print(f"torch fallback of the same norm: CUDA launches {len(names_t)}")
    assert len(names_t) > 1
