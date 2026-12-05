"""Sigmoid-gated GDN output norm: torch path against the SAGE reference, and the CUDA dispatch rule (CPU only).

The fused CUDA kernel (norm.cu, fp32 input) is not run here. Its numerics are checked on a GPU by
tests/kernels/norm/test_gated_rms_norm.py::test_gated_rms_norm_fp32_input_sigmoid.
"""

import os

import numpy as np
import pytest
import torch

from _stubs import install as _install_stubs

_install_stubs()

from exllamav3.modules.gated_rmsnorm import GatedRMSNorm  # noqa: E402

GOLD = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "sage_golden.npz"))
pytestmark = pytest.mark.nogpu


def _norm(eps, weight):
    norm = GatedRMSNorm(config = None, key = "linear_attn.norm", rms_norm_eps = eps,
                        out_dtype = torch.float32, gate_activation = "sigmoid")
    norm.weight = torch.nn.Parameter(weight, requires_grad = False)
    return norm


def test_sigmoid_gated_norm_matches_sage_rms_norm_gated():
    o = torch.from_numpy(GOLD["gn_o"])
    z = torch.from_numpy(GOLD["gn_z"])
    w = torch.from_numpy(GOLD["gn_w_bits"]).view(torch.bfloat16)  # the checkpoint's bf16 norm weight
    norm = _norm(float(GOLD["gn_eps"]), w)
    y = norm.forward(o, {}, out_dtype = torch.float32, gate = z)
    torch.testing.assert_close(y, torch.from_numpy(GOLD["gn_out"]), rtol = 1e-6, atol = 1e-7)


def test_cpu_tensors_never_take_the_device_path():
    # the device kernel is chosen only for CUDA tensors; CPU calls keep the reference-equal torch path
    norm = _norm(1e-6, torch.ones(128))
    x32 = torch.randn(2, 128)
    g32 = torch.randn(2, 128)
    assert norm._sigmoid_on_device(x32, g32, torch.float16) is False
    assert norm._sigmoid_on_device(x32.bfloat16(), g32.bfloat16(), torch.float16) is False
