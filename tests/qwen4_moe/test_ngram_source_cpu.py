"""Converter and reader row width: the source table's width, and a quantized table's header (CPU only).

These write small safetensors files in the layouts the converter reads and writes, and check that the row width comes
from the file (not from a Flash-Next constant), for both 128 (qwen4_moe) and 160 (Flash-Next) wide tables.
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from _stubs import install as _install_stubs

_install_stubs()

from exllamav3.conversion.ngram import NgramSource, NgramTableReader  # noqa: E402
from exllamav3.modules.quant.exl3_lib.ngram_codec import pack_rows, words_per_row  # noqa: E402

PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
pytestmark = pytest.mark.nogpu


def _write_source(model_dir, dim, rows_per_shard=4, shards=2):
    tensors = {}
    for s in range(shards):
        tensors[f"{PREFIX}.shard_{s}.weight"] = torch.randn(rows_per_shard, dim).to(torch.bfloat16)
    base = "model.language_model.layers.1.ple.ple_embedding"
    tensors[f"{base}.ngram_heads_offsets"] = torch.arange(16, dtype=torch.int64)
    tensors[f"{base}.ngram_heads_vocab_sizes"] = torch.full((16,), 3, dtype=torch.int64)
    tensors[f"{base}.layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    name = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(model_dir, name))
    index = {"metadata": {}, "weight_map": {k: name for k in tensors}}
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w", encoding="utf8") as f:
        json.dump(index, f)


@pytest.mark.parametrize("dim", [128, 160])
def test_source_row_width_comes_from_the_shards(tmp_path, dim):
    _write_source(str(tmp_path), dim)
    src = NgramSource(str(tmp_path))
    assert src.row_dim == dim
    assert src.num_rows == 2 * 4
    assert src.num_heads == 16
    assert src.rows_per_shard == 4


def test_source_rejects_a_width_the_decoder_cannot_run(tmp_path):
    _write_source(str(tmp_path), 130)
    with pytest.raises(ValueError):
        NgramSource(str(tmp_path))


def _write_table(path, packed_by_shard, dim, K, metadata_row_dim=True):
    tensors = {}
    for s, packed in enumerate(packed_by_shard):
        tensors[f"{PREFIX}.shard_{s}.trellis"] = packed.contiguous()
    tensors[f"{PREFIX}.head_bias"] = torch.zeros(16, dim, dtype=torch.float16)
    tensors[f"{PREFIX}.head_offsets"] = torch.arange(16, dtype=torch.int64)
    tensors[f"{PREFIX}.head_vocab_sizes"] = torch.full((16,), 3, dtype=torch.int64)
    tensors[f"{PREFIX}.layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    meta = {"format": "exl3_ngram_trellis", "codebook": "mul1", "K": str(K), "version": "1",
            "rows": str(sum(p.shape[0] for p in packed_by_shard)),
            "shard_rows": str(packed_by_shard[0].shape[0])}
    if metadata_row_dim:
        meta["row_dim"] = str(dim)
    save_file(tensors, path, metadata=meta)


@pytest.mark.parametrize("dim,K", [(128, 5), (160, 5)])
def test_reader_serves_packed_rows_and_takes_the_width_from_the_header(tmp_path, dim, K):
    words = words_per_row(K, dim)
    gen = torch.Generator().manual_seed(dim + K)
    rows = [torch.randint(-32768, 32767, (4, words), generator=gen, dtype=torch.int32).to(torch.int16)
            for _ in range(2)]
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, rows, dim, K)
    reader = NgramTableReader(path)
    try:
        assert reader.K == K and reader.row_dim == dim
        assert reader.num_rows == 8 and reader.row_words == words
        want = torch.cat(rows)
        got = reader.read_rows_packed(torch.tensor([0, 3, 4, 7]))
        assert torch.equal(got, want[[0, 3, 4, 7]])
    finally:
        reader.close()


def test_reader_derives_the_width_when_the_header_has_none(tmp_path):
    dim, K = 128, 5
    rows = [torch.zeros((4, words_per_row(K, dim)), dtype=torch.int16)]
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, rows, dim, K, metadata_row_dim=False)
    reader = NgramTableReader(path)
    try:
        assert reader.row_dim == 128
    finally:
        reader.close()


def test_reader_rejects_a_header_whose_width_disagrees_with_its_words(tmp_path):
    rows = [torch.zeros((4, words_per_row(5, 128)), dtype=torch.int16)]
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, rows, 160, 5)  # header says 160-wide, the words are 128-wide
    with pytest.raises(AssertionError):
        NgramTableReader(path)


def test_encoder_packs_128_wide_rows_that_the_reader_decodes(tmp_path):
    # the converter's pack_rows, at the qwen4_moe width, must round-trip through the reader's unpack
    dim, K = 128, 5
    gen = torch.Generator().manual_seed(11)
    states = torch.randint(0, 65536, (4, dim), generator=gen, dtype=torch.int64)
    scales = torch.rand(4, generator=gen).to(torch.float16) + 0.5
    packed = pack_rows(states, scales, K)
    assert packed.shape == (4, words_per_row(K, dim))
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, [packed], dim, K)
    reader = NgramTableReader(path)
    try:
        got = reader.read_rows_packed(torch.arange(4))
        assert torch.equal(got, packed)
    finally:
        reader.close()
