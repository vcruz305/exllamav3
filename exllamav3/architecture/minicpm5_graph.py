"""
Whole-forward CUDA graph for the MiniCPM5 MoE trunk (MINICPM5_GRAPH=1, default off).

Covers the cached forwards with B sequences of T rows, B * T <= 8: single-stream decode (B=1, T=1), DSpark verify
windows (B=1, T=2..8) and multi-stream decode (B=2..4, T=1). Everything else runs the unchanged Model.forward:
prefill chunks (T > 8), indexed embeddings, recurrent states, capture / autosplit / TP passes, unlisted parameters,
and any placement or MoE configuration that would put a host sync inside the region.

Graph contract
- One graph per key (B, T, block-table width, exported taps, default dtype, device, has-positions, recurrent-history).
  The width is the generator's 16-page bucket and fixes the attention launch geometry, so it is part of the key.
- Each call copies its inputs (input ids, block table, cache_seqlens, positions) into graph-owned static device
  buffers before replay. The recorded kernels therefore read the same addresses whatever arena the generator used.
- Exported hidden states (export_state_layers) are copied into static tap buffers inside the region. The caller
  gets clones appended to params["export_states"], in the order the eager path appends them.
- Logits go to a static buffer inside the region and are returned as a clone.
- Recording needs EXL3_GRAPHS=0 (per-module C++ graphs would nest inside the capture; the variable is read once
  per process, so it must be set in the environment) and a host-sync-free MoE path: every mixed-K layer bound to
  CoopMK, or EXL3_MOE_MIXEDK_NOSYNC=1, and uniform-K layers unchanged.
- Two eager forwards on the static buffers run before recording, so allocator segments and cuBLAS state settle
  (the pattern of inkling2_loop._tok_step_graph). Both eager runs and the replay write the same K/V entries, which is
  idempotent. A failed capture turns graphs off for the model and the call runs eagerly.
- unload() must call invalidate(): the graphs hold weight and cache addresses.
"""
from __future__ import annotations

import os
import weakref
from collections import OrderedDict

import torch

from ..modules import BlockSparseMLP
from ..util.memory import graph_capture
from ..util.tensor import get_for_device

MAX_ROWS = 8        # B * T bound: the DSpark verify window (1 + draft tokens) and multi-stream decode rows
MAX_BSZ = 8
MAX_T = 8
MAX_GRAPHS = 64     # LRU bound per model
WARMUP = 2          # eager forwards on the static buffers before recording

# Forward parameters the graph path passes through (block_table, cache_seqlens, positions are staged)
_PASS_KEYS = (
    "attn_mode", "cache", "recurrent_states", "indexed_embeddings", "recurrent_history", "pinned_staging",
    "export_state_layers",
)
_ALLOWED_KEYS = frozenset(_PASS_KEYS + ("block_table", "cache_seqlens", "positions", "dev_cache", "export_states"))

_STATE_ATTR = "_minicpm5_graph_state"
_WARNED: set[str] = set()

# Seams for the CPU tests: CUDA graphs cannot be recorded without a device
_new_graph = torch.cuda.CUDAGraph


def _capture(graph: torch.cuda.CUDAGraph, fn) -> None:
    with graph_capture(graph):
        fn()


def enabled() -> bool:
    return os.environ.get("MINICPM5_GRAPH", "0") == "1"


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _cpp_graphs_disabled() -> bool:
    """The C++ switch (graph.cu graphs_disabled, read once per process), matched on the first character of
    EXL3_GRAPHS exactly as qwen3_dspark._cpp_graphs_disabled matches it: on CUDA "0..." turns the C++ graphs off, on
    ROCm graphs are off unless the value starts with "1". Both helpers must agree, or one graph path could nest in the
    other's capture (tests/test_minicpm5_cross_patch_cpu.py checks the parity)."""
    e = os.environ.get("EXL3_GRAPHS") or ""
    if getattr(torch.version, "hip", None):
        return e[:1] != "1"
    return e[:1] == "0"


def export_taps(params: dict) -> tuple[int, ...]:
    return tuple(sorted(int(layer) for layer in (params.get("export_state_layers") or ())))


def graph_key(B, T, width, taps, dtype, device_index, has_pos, recurrent_history) -> tuple:
    return (int(B), int(T), int(width), tuple(taps), dtype, int(device_index), bool(has_pos), bool(recurrent_history))


def _shaped(t, *dims) -> bool:
    """True when t is a tensor of len(dims) dimensions; None in dims matches any size"""
    return isinstance(t, torch.Tensor) and t.dim() == len(dims) and all(
        d is None or t.shape[i] == d for i, d in enumerate(dims))


def call_reason(input_ids, params) -> str | None:
    """Why this call cannot use the graph (None if it can). Per call and silent: these are the normal bypasses."""
    if params is None:
        return "no parameter dict"
    if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
        return "input_ids is not (B, T)"
    B, T = (int(s) for s in input_ids.shape)
    if T > MAX_T:
        return f"prefill-sized chunk (T={T} > {MAX_T})"
    if B < 1 or T < 1 or B > MAX_BSZ or B * T > MAX_ROWS:
        return f"B={B}, T={T} outside the decode/verify window (B*T <= {MAX_ROWS})"
    for key in params:
        if key not in _ALLOWED_KEYS:
            return f"forward parameter '{key}' is not graph-safe"
    if params.get("attn_mode") != "flash_attn":
        return "attn_mode is not flash_attn"
    if params.get("cache") is None:
        return "no paged cache"
    if not _shaped(params.get("block_table"), B, None):
        return f"block_table is not (B={B}, pages)"
    if not _shaped(params.get("cache_seqlens"), B):
        return f"cache_seqlens is not (B={B},)"
    positions = params.get("positions")
    if positions is not None and not _shaped(positions, B):
        return f"positions is not (B={B},)"
    if params.get("recurrent_states"):
        return "recurrent states are present"
    if params.get("indexed_embeddings"):
        return "indexed embeddings are present"
    if not all(isinstance(layer, int) for layer in (params.get("export_state_layers") or ())):
        return "export_state_layers holds non-integers"
    return None


def model_device(model) -> torch.device | None:
    devices = {torch.device(m.device) for m in model.modules if getattr(m, "device", None) is not None}
    return devices.pop() if len(devices) == 1 else None


def _moe_reason(model) -> str | None:
    """Every MoE layer must run without host syncs: uniform-K, bound CoopMK, or NOSYNC on the unified mixed-K path"""
    nosync = os.environ.get("EXL3_MOE_MIXEDK_NOSYNC") == "1"
    for block in model.modules:
        mlp = getattr(block, "mlp", None)
        if not isinstance(mlp, BlockSparseMLP):
            continue
        if nosync or getattr(mlp, "uniform_expert_q", False) or getattr(mlp, "coopmk", None) is not None:
            continue
        return (f"MoE layer {getattr(block, 'layer_idx', '?')} is mixed-K without CoopMK (host syncs); "
                "set EXL3_MOE_COOP_MIXEDK=1 or EXL3_MOE_MIXEDK_NOSYNC=1")
    return None


def config_reason(model) -> str | None:
    """Model-level conditions for recording (None if they hold). Logged once per reason."""
    if getattr(model, "loaded_tp", False):
        return "tensor-parallel load"
    if getattr(model, "pipeline", None) is not None:
        return "pipeline-parallel load"
    if getattr(model, "_get_prefetch_layers", None):
        return "input-dependent prefetch modules run host work inside the forward"
    device = model_device(model)
    if device is None:
        return "modules are not all on one device (or none is loaded)"
    if device.type != "cuda":
        return f"device {device} is not CUDA"
    if not _cpp_graphs_disabled():
        return "EXL3_GRAPHS=0 is required (per-module graphs would nest inside the capture)"
    return _moe_reason(model)


def _warn_once(reason: str) -> None:
    if reason not in _WARNED:
        _WARNED.add(reason)
        print(f" !! MINICPM5_GRAPH=1: {reason}; running the eager forward")


def forward(model, input_ids: torch.Tensor, params: dict | None, eager):
    """Model.forward for one call: the graph when it applies, else eager(input_ids, params)"""
    if params is None or not enabled():
        return eager(input_ids, params)
    if _capturing():
        # Never record or replay inside another capture: a nested replay is illegal, and a nested recording would
        # switch graphs off for the model. The enclosing capture runs this forward eagerly.
        return eager(input_ids, params)
    reason = call_reason(input_ids, params)
    if reason is None:
        reason = config_reason(model)
        if reason is not None:
            _warn_once(reason)
    if reason is not None:
        return eager(input_ids, params)
    return _engine(model, input_ids, params, eager, model_device(model))


def invalidate(model) -> None:
    """Drop every graph of the model (unload: the graphs hold addresses of weights and cache pages)"""
    state = getattr(model, _STATE_ATTR, None)
    if state is not None:
        state["entries"].clear()
    setattr(model, _STATE_ATTR, None)


def stats(model) -> dict:
    state = getattr(model, _STATE_ATTR, None) or {}
    return {
        "graphs": len(state.get("entries", ())),
        "captures": state.get("captures", 0),
        "replays": state.get("replays", 0),
        "off": state.get("off"),
    }


class _Entry:
    """Static buffers and recorded output of one graph key"""

    def __init__(self, key, device: torch.device, B: int, T: int, width: int, has_pos: bool):
        self.key = key
        self.device = device
        self.in_ids = torch.zeros((B, T), dtype = torch.long, device = device)
        self.bt = torch.zeros((B, width), dtype = torch.int32, device = device)
        self.seqlens = torch.zeros((B,), dtype = torch.int32, device = device)
        self.pos = torch.zeros((B,), dtype = torch.int32, device = device) if has_pos else None
        self.out = None
        self.tapbufs: list[torch.Tensor] = []
        self.spec = None        # (logits shape, dtype, [(tap shape, dtype)]) seen by the last eager forward
        self.graph = None
        self.warm = 0


def _state(model, cache) -> dict:
    state = getattr(model, _STATE_ATTR, None)
    if state is None:
        state = {"entries": OrderedDict(), "cache": None, "captures": 0, "replays": 0, "off": None}
        setattr(model, _STATE_ATTR, state)
    ref = state["cache"]
    if ref is None or ref() is not cache:
        # A new cache object has new page addresses: every recorded graph is stale
        state["entries"].clear()
        try:
            state["cache"] = weakref.ref(cache)
        except TypeError:
            state["cache"] = lambda: cache
    return state


def _copy_in(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.copy_(src, non_blocking = src.device.type == "cpu" and src.is_pinned())


def _stage(entry: _Entry, input_ids, params: dict) -> None:
    """Copy this call's inputs into the entry's static buffers (stream-ordered, ahead of the replay)"""
    _copy_in(entry.in_ids, input_ids)
    _copy_in(entry.bt, get_for_device(params, "block_table", entry.device))
    _copy_in(entry.seqlens, get_for_device(params, "cache_seqlens", entry.device))
    if entry.pos is not None:
        _copy_in(entry.pos, get_for_device(params, "positions", entry.device))


def _run_params(entry: _Entry, pass_params: dict) -> dict:
    """A fresh forward parameter dict whose paged tensors are the static buffers"""
    p = dict(pass_params)
    p["block_table"] = entry.bt
    p["cache_seqlens"] = entry.seqlens
    p["positions"] = entry.pos
    return p


def _record(entry: _Entry, eager, pass_params: dict) -> None:
    """The forward into the static outputs: logits and exported taps, both by in-place copy"""
    p = _run_params(entry, pass_params)
    y = eager(entry.in_ids, p)
    entry.out.copy_(y)
    taps = p.get("export_states") or []
    if len(taps) != len(entry.tapbufs):
        raise RuntimeError(f"expected {len(entry.tapbufs)} exported states, got {len(taps)}")
    for dst, src in zip(entry.tapbufs, taps):
        dst.copy_(src)


def _capture_graph(entry: _Entry, eager, pass_params: dict, state: dict):
    shape, dtype, tap_specs = entry.spec
    entry.out = torch.empty(shape, dtype = dtype, device = entry.device)
    entry.tapbufs = [torch.empty(s, dtype = d, device = entry.device) for s, d in tap_specs]
    graph = _new_graph()
    _capture(graph, lambda: _record(entry, eager, pass_params))
    graph.replay()          # capture only records; this replay runs the forward once into the static outputs
    entry.graph = graph
    state["captures"] += 1
    B, T, width, taps = entry.key[0], entry.key[1], entry.key[2], entry.key[3]
    print(f" -- MINICPM5_GRAPH: recorded B={B} T={T} width={width} taps={list(taps)} ({len(state['entries'])} keys)")
    return entry.out.clone(), [t.clone() for t in entry.tapbufs]


def _dev_index(device: torch.device) -> int:
    return device.index if device.index is not None else -1


def _engine(model, input_ids: torch.Tensor, params: dict, eager, device: torch.device):
    state = _state(model, params["cache"])
    if state["off"]:
        return eager(input_ids, params)

    B, T = (int(s) for s in input_ids.shape)
    width = int(params["block_table"].shape[1])
    taps = export_taps(params)
    has_pos = params.get("positions") is not None
    key = graph_key(
        B, T, width, taps, torch.get_default_dtype(), _dev_index(device), has_pos, params.get("recurrent_history"),
    )
    entries = state["entries"]
    entry = entries.get(key)
    if entry is None:
        entry = _Entry(key, device, B, T, width, has_pos)
        entries[key] = entry
        while len(entries) > MAX_GRAPHS:
            entries.popitem(last = False)
    else:
        entries.move_to_end(key)

    pass_params = {k: params[k] for k in _PASS_KEYS if k in params}
    _stage(entry, input_ids, params)
    if entry.graph is not None:
        entry.graph.replay()
        state["replays"] += 1
        out, taps_out = entry.out.clone(), [t.clone() for t in entry.tapbufs]
    elif entry.warm < WARMUP:
        entry.warm += 1
        p = _run_params(entry, pass_params)
        out = eager(entry.in_ids, p)
        taps_out = list(p.get("export_states") or [])
        entry.spec = (tuple(out.shape), out.dtype, [(tuple(t.shape), t.dtype) for t in taps_out])
    else:
        try:
            out, taps_out = _capture_graph(entry, eager, pass_params, state)
        except Exception as exc:
            detail = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
            state["off"] = f"graph capture failed (B={B} T={T} width={width}): {detail}"
            _warn_once(state["off"] + "; graphs are off for this model")
            return eager(input_ids, params)

    if taps_out:
        params.setdefault("export_states", []).extend(taps_out)
    return out
