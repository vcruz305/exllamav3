# Qwen4-35B-A3B (`qwen4_moe`) on exllamav3: port status and GPU commands

Serving recipe (RTX 4090 and DGX Spark): <https://github.com/vcruz305/Qwen4-35B-A3B-SAGE-EXL3-recipe>

Base: `vcruz305/exllamav3` `master` @ `c702887ba7be368e1714339dd755a7c3c9b263d5`. Branch `feat/qwen4-moe-fast`.
GPU results below are from DGX Spark (GB10, `sm_121`, CUDA 13.0, torch 2.13.0+cu130) and RTX 4090 (`sm_89`, CUDA 12.8, torch 2.10.0+cu128).

## Status

| Item | State | Evidence |
|---|---|---|
| `Qwen4MoeForConditionalGeneration` registered (`qwen4_moe.py`, `architectures.py`); `qwen4_moe_vision` accepted in `qwen3_vl.py`; `tokenizer-compat/tokenizer.json` fallback in `tokenizer.py` | done | `tests/qwen4_moe/test_config_parse_cpu.py`, live load on `sm_89` and `sm_121` |
| Config parse of the pinned `Qwen4-35B-A3B` config.json (dims, layer_types, PLE, MTP, vision, indexer) | done | same |
| n-gram row width from the table (128 for qwen4_moe, 160 kept for Flash-Next): codec, embedding (both EXL3 trellis and unquantized BF16 `shard_N.weight`), converter, reader | done | `test_ngram_codec_golden_cpu.py`, `test_ngram_source_cpu.py` |
| n-gram codec and hash bit-exact vs reference | done (CPU) | `sage_golden.npz`, mutation check (7 mutations caught) |
| Sigmoid GDN output norm, decode (fp32 and bf16 core output, fp32 gate) | done, GPU-verified (`sm_121`, `sm_89`) | `tests/kernels/norm/test_gated_norm_decode.py`: BC decode max_abs 1.24e-3 (fp32 weight) and 9.4e-4 (bf16 weight); eager decode is one `gated_rms_norm` launch, the torch expression it replaces is 9 |
| One-row MoE, silu + standard softmax router (Optimization B) | done, GPU-verified (`sm_121`, `sm_89`) | `tests/kernels/moe/test_moe_row.py`: rel 8.9e-4 (mcg), 7.4e-4 (mul1), selection matches; the silu_softcap / DS3 regression rel 6.8e-4. Qwen4 shape, ABAB medians of 3 rounds: 46.0 us one-row vs 67.3 us routing_std + CoopMK |
| Shared expert on the one-row path | done, GPU-verified (`sm_121`, `sm_89`) | `BlockSparseMLP._moe_row_forward` gated rel 1.9e-8 (fp32 out), 3.1e-4 (half out); `add_sigmoid_gate_proj` 2.4e-7; verified end-to-end on live 3.27 bpw and 4.65 bpw packs |
| CoopMK, Qwen4 shape (H 2048, I 512, E 256, top-8) | parity verified (`sm_121`, `sm_89`, mul1) | `tests/kernels/moe/test_coopmk_qwen4.py`: rel 1.02e-3 to 1.19e-3 over plans 1-4, integer and half-integer K |
| Whole-token CUDA graph for qwen4 decode (Optimization C) | **not implemented** | blockers below |
| Quantized KV Q4/Q6/Q8 and MTP (Optimization D) | done, GPU-verified (`sm_121`, `sm_89`) | Verified live at 262,144 context (`Q4` and `FP16` KV) with `draft_mode: mtp` in TabbyAPI |

### C2 (whole-token graph): blockers

Audit of the qwen4 decode path, host-sync sites by file: `modules/attn.py:1134,1187` pick the QSA kernel mode and
`max_kv_len` from host reads of `cache_seqlens`, so a captured step would bake in one context length. The PLE n-gram rows
are gathered on the host (`RowTable.lookup`, the table streams from disk or host RAM each forward), so the PLE injection has to be
staged into a static buffer before replay. `modules/block_sparse_mlp.py` has 12 host-sync sites on its general path; the
one-row path has none. The model has no generic whole-step graph: a Qwen4 version needs static-bounded QSA decode,
a PLE stage that runs before the captured step, and static step metadata.

## Build

Requires torch matching CUDA. Set the arch explicitly so the extension is precompiled for the device.

RTX 4090 (`sm_89`, CUDA 12.8):
```
git clone -b feat/qwen4-moe-fast https://github.com/vcruz305/exllamav3.git exllamav3-qwen4-moe && cd exllamav3-qwen4-moe
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST=8.9+PTX pip install --no-build-isolation -v .
python -c "import torch; print(torch.cuda.get_device_capability())"   # expect (8, 9)
```

DGX Spark (`sm_121`, CUDA 13.0):
```
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST=12.1a pip install --no-build-isolation -v .
python -c "import torch; print(torch.cuda.get_device_capability())"   # expect (12, 1)
```

## Tests

CPU (any host, no GPU): `python -m pytest tests/qwen4_moe -q -p no:cacheprovider` (49 tests).

GPU (`sm_121` and `sm_89`):
```
python -m pytest tests/kernels/norm/test_gated_rms_norm.py tests/kernels/norm/test_gated_norm_decode.py -q
python -m pytest tests/kernels/moe/test_moe_row.py tests/kernels/moe/test_coopmk_qwen4.py -q -s
python -m pytest tests/modules/embedding/test_embedding_table.py -q
```

Known pre-existing failures outside this branch (`EXL3_MOE_ROW=0` reproduces identically): `tests/kernels/moe/test_moe_half_rates.py` (6 of 6) and `tests/kernels/moe/test_moe_fused_det.py` (11 of 14) pass 35 positional arguments to `ext.exl3_moe`, while `bindings.cpp` takes 36.

## Pack prerequisite (the n-gram sidecar)

```
python util/convert_ngram.py -i <Qwen4-35B-A3B HF dir> -o <pack>/ngram_embedding.safetensors -ngb 5 -d 0
```
The converter prints `(41 words/row, row_dim 128)` for K=5 and the table is about 12.22 GiB. The sidecar metadata must read `"row_dim": "128"`.

## Benchmark (to run, A/B interleaved, at least 3 repeats)

```
PACK=<pack dir>
# base vs branch: build the base (c702887) in a second worktree and run the same command in each
python eval/perf.py -m $PACK -cs 24576 -max_length 8192 -dr 3

# n-gram residency (default streams from disk; lock needs RLIMIT_MEMLOCK of about 12.2 GiB)
EXL3_NGRAM_LOCK=1 python eval/perf.py -m $PACK -cs 24576 -max_length 8192 -dr 3

# CoopMK on sm_89 (mixed-K packs only)
EXL3_MOE_COOP_MIXEDK=1 python eval/perf.py -m $PACK -cs 24576 -max_length 8192 -dr 3

# MTP drafting (acceptance and tok/s; the MTP head's semantics are verified only by acceptance rate)
python eval/perf.py -m $PACK -cs 24576 -max_length 8192 -dr 3 -mtp

# KV quantization: check top-1 and KLD against FP16 before any speed claim
python eval/perf.py -m $PACK -cs 24576 -max_length 8192 -dr 3 -cq 8,8
```

For the sigmoid-norm change, count gated-norm kernel launches per decode token with nsys (`cuda_gpu_kern_sum`) on the base and the branch. The fallback had about 6-8 launches per GDN layer, 30 layers.
