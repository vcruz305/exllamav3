"""Regenerate tests/qwen4_moe/fixtures/sage_golden.npz from the SAGE-EXL3 reference.

The fixture pins what the reference computes, so the CPU tests need no SAGE checkout:

  * the mul1 codebook (sha256 of the fp16 table),
  * n-gram trellis rows at ROW_DIM 128 (qwen4_moe) and 160 (Flash-Next), K = 3 and 5: decode states and fp16
    decoded rows, from ``sage_exl3.qwen4_35b_a3b.ngram`` (``quantize_ngram_rows`` / ``dequant_ngram_rows``),
  * the n-gram hash for the Qwen4-35B-A3B config: head sizes, offsets, multipliers and row ids, from
    ``sage_exl3.qwen4_35b_a3b.forward`` (``Qwen4Dims.from_config``, ``ngram_head_params``, ``ple_hash_row_ids``),
  * the GDN sigmoid-gated RMSNorm, from ``forward.rms_norm_gated``.

Run once and commit the .npz. The SAGE tree is read only; bytecode writing is disabled so nothing lands in it:

    PYTHONDONTWRITEBYTECODE=1 python tests/qwen4_moe/tools/make_sage_golden.py \\
        --sage-src /path/to/SAGE-EXL3/src \\
        --config tests/qwen4_moe/fixtures/Qwen4-35B-A3B.config.json
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "fixtures", "sage_golden.npz"))

NGRAM_CASES = [(128, 5), (128, 3), (160, 5)]  # (row_dim, K): qwen4_moe at K=5 and K=3, Flash-Next width at K=5
PLE_LAYER_INDEX = 0  # the first PLE layer's index among PLE layers (transformers ngram head sizes)


def _bits(x: np.ndarray) -> np.ndarray:
    """fp16 / bf16 values as their raw 16-bit patterns (int16), so comparisons are exact."""
    return np.ascontiguousarray(x).view(np.int16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sage-src", required=True, help="SAGE-EXL3 src/ directory (contains sage_exl3/)")
    ap.add_argument("--config", required=True, help="Qwen4-35B-A3B config.json")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    sys.path.insert(0, args.sage_src)
    from sage_exl3.qwen4_35b_a3b import forward as F  # noqa: E402
    from sage_exl3.qwen4_35b_a3b import ngram as NG  # noqa: E402

    with open(args.config, encoding="utf8") as f:
        cfg = json.load(f)
    dims = F._as_dims(cfg)
    rng = np.random.default_rng(20261204)
    out = {}

    # --- codebook -------------------------------------------------------------------------------
    table = NG.mul1_codebook_table()
    out["codebook_sha256"] = np.array(hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest())

    # --- n-gram trellis codec ---------------------------------------------------------------------
    heads = 16
    n_rows = 32  # two rows per head: exercises every head's bias
    for dim, k in NGRAM_CASES:
        tag = f"d{dim}k{k}"
        head_ids = np.arange(n_rows, dtype=np.int64) % heads
        rows = (rng.standard_normal((n_rows, dim)) * 0.07).astype(np.float32)
        packed, bias16 = NG.quantize_ngram_rows(rows, k, dim, head_ids=head_ids, heads=heads)
        states = NG._decode_states(packed, k, dim)
        decoded = NG.dequant_ngram_rows(packed, bias16, head_ids, k, dim)
        out[f"{tag}_packed"] = _bits(packed)
        out[f"{tag}_bias"] = _bits(bias16)
        out[f"{tag}_ids"] = head_ids
        out[f"{tag}_states"] = states.astype(np.int64)
        out[f"{tag}_out"] = _bits(decoded)

    # --- n-gram hash for the Qwen4-35B-A3B config ----------------------------------------------------
    params = F.ngram_head_params(dims, PLE_LAYER_INDEX)
    out["head_sizes"] = np.array(params["vocab_sizes"], dtype=np.int64)
    out["head_offsets"] = np.array(params["offsets"], dtype=np.int64)
    out["multipliers"] = np.array(params["multipliers"], dtype=np.int64)
    out["total_vocab_size"] = np.array(params["total_vocab_size"], dtype=np.int64)
    out["padded_vocab_size"] = np.array(params["padded_vocab_size"], dtype=np.int64)
    out["eos_token_id"] = np.array(dims.eos_token_id, dtype=np.int64)
    out["heads_per_ngram"] = np.array(dims.heads_per_ngram, dtype=np.int64)
    out["ngram_size"] = np.array(dims.ngram_size, dtype=np.int64)

    # token ids: random vocabulary ids, with EOS placed to exercise segment resets
    ids = rng.integers(0, dims.vocab_size, size=(2, 20), dtype=np.int64)
    ids[0, 0] = dims.eos_token_id
    ids[0, 7] = dims.eos_token_id
    ids[1, 3] = dims.eos_token_id
    ids[1, 4] = dims.eos_token_id
    row_ids = F.ple_hash_row_ids(
        torch.from_numpy(ids), dims.eos_token_id, params["multipliers"], params["offsets"],
        params["vocab_sizes"], dims.heads_per_ngram,
    ).numpy().astype(np.int64)
    out["hash_input_ids"] = ids
    out["hash_row_ids"] = row_ids

    # --- GDN sigmoid-gated RMSNorm ----------------------------------------------------------------
    o = (rng.standard_normal((4, 3, 128)) * 2.0).astype(np.float32)
    z = (rng.standard_normal((4, 3, 128)) * 2.0).astype(np.float32)
    w_bf16 = torch.from_numpy((rng.standard_normal(128) * 0.5 + 1.0).astype(np.float32)).to(torch.bfloat16)
    eps = 1e-6
    ref = F.rms_norm_gated(torch.from_numpy(o), torch.from_numpy(z), w_bf16, eps)
    out["gn_o"] = o
    out["gn_z"] = z
    out["gn_w_bits"] = w_bf16.view(torch.int16).numpy()
    out["gn_eps"] = np.array(eps, dtype=np.float64)
    out["gn_out"] = ref.numpy().astype(np.float32)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes, {len(out)} arrays)")
    print(f"  head_sizes sum={int(out['total_vocab_size'])} padded={int(out['padded_vocab_size'])}")
    print(f"  codebook sha256={str(out['codebook_sha256'])}")


if __name__ == "__main__":
    main()
