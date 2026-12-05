from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from torch import nn
from ..model.config import Config
from . import Module
from ..ext import exllamav3_ext as ext
from ..model.model_tp_alloc import TPAllocation

class GatedRMSNorm(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        rms_norm_eps: float,
        out_dtype: torch.dtype | None = None,
        qmap: str | None = None,
        constant_bias: float = 0.0,
        groups: int = 1,
        gate_first: bool = False,
        gate_activation: str = "silu",
    ):
        super().__init__(config, key, None)
        assert qmap is None, "No quant scheme for RMSNorm"
        self.module_name = "RMSNorm"

        self.weight = None
        self.rms_norm_eps = rms_norm_eps
        self.out_dtype = out_dtype
        self._numel = None
        self.constant_bias = constant_bias
        # Mamba2 group norm: input viewed as rows of (weight.numel() / groups) channels, weight
        # row selected per group, and the gate applied before the norm: y = norm(x * silu(g)) * w
        self.groups = groups
        self.gate_first = gate_first
        # "silu" (GDN/Mamba2) or "sigmoid" (KDA); sigmoid takes the fp32 torch path (norm,
        # weight and gate all fp32, gate applied after the weighted norm, per the KDA reference)
        self.gate_activation = gate_activation
        assert gate_activation in ("silu", "sigmoid")
        self.bc = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        weight = self.config.stc.get_tensor(f"{self.key}.weight", self.device, allow_bf16 = True)
        self._numel = weight.numel()
        self.weight = nn.Parameter(weight, requires_grad = False)

        self.bc = ext.BC_GatedRMSNorm(
            self.weight,
            self.rms_norm_eps,
            self.constant_bias,
            self.groups,
            self.gate_first,
            1 if self.gate_activation == "sigmoid" else 0,
        )

    @override
    def unload(self):
        self.bc = None
        self.device = None
        self.weight = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}.weight": self.weight.data
        }

    def forward_torch(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
        gate: torch.Tensor = None,
    ) -> torch.Tensor:
        input_dtype = x.dtype
        if self.gate_first:
            hidden_states = x.to(torch.float32) * F.silu(gate.to(torch.float32))
            variance = hidden_states.pow(2).mean(-1, keepdim = True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.rms_norm_eps)
            w = self.weight.view(self.groups, -1) if self.groups > 1 else self.weight
            hidden_states = w.to(torch.float32) * hidden_states
        else:
            hidden_states = x.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.rms_norm_eps)
            hidden_states = self.weight * hidden_states.to(input_dtype)
            hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        x = hidden_states.to(out_dtype or self.out_dtype)
        return x

    def _sigmoid_on_device(self, x: torch.Tensor, gate: torch.Tensor, out_dtype: torch.dtype | None) -> bool:
        """Whether the fused kernel takes the sigmoid-gated norm of this call.

        bf16 input (KDA) always did. fp32 input with an fp32 gate (qwen4_moe / qwen4_exp GDN: the core output
        and z are fp32, the output is fp16) now does too, in gated_rms_norm.cu; before, every such call ran the
        torch fallback (~6-8 kernels per GDN layer). CPU tensors and other dtypes keep the torch path.
        """
        if not (x.is_cuda and gate.is_cuda and x.is_contiguous() and gate.is_contiguous()):
            return False
        if x.dtype == torch.bfloat16:
            return True
        out = out_dtype or self.out_dtype or x.dtype
        return (x.dtype == torch.float32 and gate.dtype == torch.float32
                and out in (torch.float16, torch.float32)
                and self.weight is not None and self.weight.dtype in (torch.float32, torch.bfloat16))

    @override
    def weights_numel(self):
        return self._numel

    @override
    def forward(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
        gate: torch.Tensor = None,
    ) -> torch.Tensor:
        gate_act = 1 if self.gate_activation == "sigmoid" else 0
        if gate_act and not self._sigmoid_on_device(x, gate, out_dtype):
            # torch fallback: strict-fp32 norm and weight, sigmoid gate after the norm
            h = x.to(torch.float32)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + self.rms_norm_eps)
            h = self.weight.to(torch.float32) * h
            h = h * torch.sigmoid(gate.to(torch.float32))
            return h.to(out_dtype or self.out_dtype or x.dtype)
        y = torch.empty_like(x, dtype = out_dtype or self.out_dtype)
        ext.gated_rms_norm(x, self.weight, y, gate, self.rms_norm_eps, self.constant_bias, self.groups, self.gate_first, gate_act)
        return y

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        stc = self.config.stc
        storage = sum(stc.get_tensor_sizes(self.key))
        overhead = storage // 2 * (self.out_dtype or torch.half).itemsize
        tpa = TPAllocation(
            key = self.key,
            storage_per_device = storage,
            overhead_per_device = overhead,
        )
        return [tpa]

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": GatedRMSNorm,
            "kwargs": {
                "key": self.key,
                "rms_norm_eps": self.rms_norm_eps,
                "out_dtype": self.out_dtype,
                "constant_bias": self.constant_bias,
                "groups": self.groups,
                "gate_first": self.gate_first,
                "gate_activation": self.gate_activation,
            },
            "weight": producer.send(self.weight),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        device = local_context["device"]
        module = GatedRMSNorm(
            config = None,
            **exported["kwargs"],
        )
        module.device = device
        w = consumer.recv(exported["weight"], cuda = True)
        module.weight = nn.Parameter(w, requires_grad = False)
        # load() builds the BC alongside the weight; the TP import must too, or graphed consumers
        # (BC_GatedDeltaNetSplit holds norm.bc) get a null pointer
        module.bc = ext.BC_GatedRMSNorm(module.weight, module.rms_norm_eps, module.constant_bias,
                                        module.groups, module.gate_first,
                                        1 if module.gate_activation == "sigmoid" else 0)
        torch.cuda.synchronize()
        return module

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        consumer = local_context["consumer"]
        device = local_context["device"]
        first, last = split
        module = GatedRMSNorm(
            config = None,
            **exported["kwargs"],
        )
        module.device = device

        w = consumer.recv(exported["weight"], cuda = True)
        if w.dim() == 2:
            w = w[first : last, :]
        elif w.dim() == 1 and (last - first) < w.shape[0]:
            # Per-channel weight (Mamba2 group norm): element range; the caller fixes up
            # module.groups to the local group count
            w = w[first : last]
        module.weight = nn.Parameter(w.to(module.device).contiguous(), requires_grad = False)
        module.bc = ext.BC_GatedRMSNorm(module.weight, module.rms_norm_eps, module.constant_bias,
                                        module.groups, module.gate_first,
                                        1 if module.gate_activation == "sigmoid" else 0)

        return module
