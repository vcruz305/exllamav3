"""N-gram codec, hash and gated-norm parity against the SAGE-EXL3 reference (CPU only).

Expected values come from tests/qwen4_moe/fixtures/sage_golden.npz, which tools/make_sage_golden.py writes from
sage_exl3.qwen4_35b_a3b (ngram.py, forward.py). Comparisons are bit-exact on the integer and fp16 outputs.
"""

import hashlib
import os

import numpy as np
import pytest
import torch

from _stubs import install as _install_stubs

_install_stubs()

from exllamav3.modules.quant.exl3_lib.ngram_codec import (  # noqa: E402
    ROW_DIM, check_row_dim, dequant_rows, mul1_codebook, pack_rows, ring_dim, unpack_rows, words_per_row,
)

GOLD = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "sage_golden.npz"))
CASES = [(128, 5), (128, 3), (160, 5)]  # (row_dim, K)
pytestmark = pytest.mark.nogpu
CPU = torch.device("cpu")


def _packed(dim, k):
    return torch.from_numpy(GOLD[f"d{dim}k{k}_packed"].astype(np.int16))


def _bias(dim, k):
    return torch.from_numpy(GOLD[f"d{dim}k{k}_bias"].astype(np.int16)).view(torch.float16)


@pytest.mark.parametrize("dim,k", CASES)
def test_codebook_matches_sage_table_bit_for_bit(dim, k):
    table = mul1_codebook(CPU).numpy()
    assert hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest() == str(GOLD["codebook_sha256"])


@pytest.mark.parametrize("dim,k", CASES)
def test_unpack_states_match_sage(dim, k):
    packed = _packed(dim, k)
    states, scales = unpack_rows(packed, k)
    assert np.array_equal(states.numpy(), GOLD[f"d{dim}k{k}_states"])
    assert torch.equal(scales.view(torch.int16), packed[:, 0])


@pytest.mark.parametrize("dim,k", CASES)
def test_pack_rows_reproduces_sage_words(dim, k):
    # encoder side: the codec's pack must emit SAGE's exact u16 words for the same decoded states
    packed = _packed(dim, k)
    states, scales = unpack_rows(packed, k)
    repacked = pack_rows(states, scales, k)
    assert torch.equal(repacked, packed)


@pytest.mark.parametrize("dim,k", CASES)
def test_dequant_rows_bit_exact_vs_sage_dequant_ngram_rows(dim, k):
    packed = _packed(dim, k)
    ids = torch.from_numpy(GOLD[f"d{dim}k{k}_ids"])
    bias = _bias(dim, k)
    # the torch codec returns fp32; SAGE's reference returns fp16 (one final round to nearest even)
    out = dequant_rows(packed, k, mul1_codebook(CPU), bias.float()[ids]).half()
    assert np.array_equal(out.view(torch.int16).numpy(), GOLD[f"d{dim}k{k}_out"])


@pytest.mark.parametrize("dim,k", CASES)
def test_row_words_and_ring_width_agree(dim, k):
    words = GOLD[f"d{dim}k{k}_packed"].shape[1]
    assert words == words_per_row(k, dim)
    assert ring_dim(words, k) == dim


def test_flash_next_default_is_kept():
    assert ROW_DIM == 160
    assert words_per_row(5) == 1 + 160 * 5 // 16 == 51


@pytest.mark.parametrize("dim,k,ok", [
    (128, 5, True), (160, 5, True), (256, 8, True), (128, 1, True),
    (130, 5, False), (8, 2, False), (272, 5, False), (128, 0, False), (128, 9, False),
])
def test_check_row_dim_accepts_only_decodable_rings(dim, k, ok):
    if ok:
        check_row_dim(dim, k)
    else:
        with pytest.raises(ValueError):
            check_row_dim(dim, k)


# --- n-gram hash (ple_hash_row_ids / ngram_head_params) ----------------------------------------------------------

def test_head_params_for_the_qwen4_config():
    sizes = GOLD["head_sizes"]
    offs = GOLD["head_offsets"]
    assert sizes.shape == (16,) and offs.shape == (16,)
    assert int(GOLD["total_vocab_size"]) == 160_003_086
    assert int(GOLD["padded_vocab_size"]) == 160_003_584 == 128 * 1_250_028
    assert np.array_equal(offs, np.concatenate([[0], np.cumsum(sizes)[:-1]]))
    assert (sizes > 10_000_000).all() and (sizes < 10_000_400).all()


def test_hash_row_ids_match_sage_including_eos_segments():
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    eos = int(GOLD["eos_token_id"])
    emb = NGramEmbedding(
        config = None, key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        ngram_size = int(GOLD["ngram_size"]), heads_per_ngram = int(GOLD["heads_per_ngram"]),
        ple_embed_dim = 2048, eos_token_id = eos,
    )
    assert emb.head_dim == 128 and emb.num_heads == 16
    emb.layer_multipliers = torch.from_numpy(GOLD["multipliers"])
    emb.head_offsets = torch.from_numpy(GOLD["head_offsets"])
    emb.head_vocab_sizes = torch.from_numpy(GOLD["head_sizes"])
    ids = torch.from_numpy(GOLD["hash_input_ids"])
    history = torch.cat([torch.full((ids.shape[0], emb.context_len), eos, dtype = torch.long), ids], dim = 1)
    got = emb.compute_ngram_ids(history, ids.shape[1]).numpy()
    assert np.array_equal(got, GOLD["hash_row_ids"])


def test_embedding_row_width_follows_ple_embed_dim():
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    for ple_dim, width in ((2048, 128), (2560, 160)):
        emb = NGramEmbedding(config = None, key = "x", ngram_size = 3, heads_per_ngram = 8,
                             ple_embed_dim = ple_dim, eos_token_id = 248044)
        assert emb.head_dim == width


class _FakeTable:
    def __init__(self, num_rows, row_words):
        self.num_rows = num_rows
        self.row_words = row_words
        self.on_disk = True


@pytest.mark.parametrize("ple_dim,row_words,K", [(2048, 41, 5), (2560, 51, 5), (2048, 25, 3)])
def test_set_table_derives_K_from_the_row_width(ple_dim, row_words, K):
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    emb = NGramEmbedding(config = None, key = "x", ngram_size = 3, heads_per_ngram = 8,
                         ple_embed_dim = ple_dim, eos_token_id = 248044)
    dim = ple_dim // 16
    emb._set_table(_FakeTable(160_003_584, row_words), quantized = True)
    assert emb.K == K and emb.head_dim == dim
    assert emb.weights_numel() == 160_003_584 * dim


def test_set_table_rejects_a_row_width_that_does_not_match_the_head_width():
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    emb = NGramEmbedding(config = None, key = "x", ngram_size = 3, heads_per_ngram = 8,
                         ple_embed_dim = 2048, eos_token_id = 248044)
    with pytest.raises(AssertionError):
        emb._set_table(_FakeTable(10, 51), quantized = True)  # 51 words = 160-wide rows, not 128
