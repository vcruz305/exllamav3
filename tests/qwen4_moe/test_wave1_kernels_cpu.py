"""Wave-1 low-level speedups, checked on a CPU host.

Host RAM gather (row_table.py): a small RAM lookup (T <= 16 rows) finds its shard cut points with bisect instead of a
torch searchsorted chain. Its output and its cut points are checked bit-for-bit against the original routing. The disk
routing and its pread calls are pinned as characterization tests and must not change.
"""

import os
import random

import pytest
import torch

from _stubs import install as _install_stubs

_install_stubs()

from exllamav3.loader.safetensors import DiskTensorHandle  # noqa: E402
from exllamav3.modules import row_table  # noqa: E402

pytestmark = pytest.mark.nogpu

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROW_TABLE_PY = os.path.join(REPO, "exllamav3", "modules", "row_table.py")


def _read(path):
    with open(path, encoding = "utf8") as f:
        return f.read()


# ------------------------------------------------------------------------------------------------------------------
# Host RAM gather for small lookups (row_table.py)
# ------------------------------------------------------------------------------------------------------------------

def _ram_table(shard_rows, width, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    stores = []
    for r in shard_rows:
        if dtype == torch.int16:
            t = torch.randint(-32768, 32767, (r, width), generator = g, dtype = torch.int32).to(torch.int16)
        else:
            t = torch.randn(r, width, generator = g).to(dtype)
        stores.append(t)
    table = row_table.RowTable("wave1_ram", [f"k{i}" for i in range(len(stores))])
    table._set_stores(stores)
    return table, torch.cat(stores)


def _sorted_ids(total, count, seed):
    rng = random.Random(seed)
    return torch.tensor(sorted(rng.sample(range(total), min(count, total))), dtype = torch.int64)


def _boundary_ids(shard_rows):
    rps = shard_rows[0]
    total = sum(shard_rows)
    cand = {0, total - 1}
    for s in range(1, len(shard_rows)):
        cand |= {s * rps - 1, s * rps}
    return torch.tensor(sorted(c for c in cand if 0 <= c < total), dtype = torch.int64)


LAYOUTS = [[40], [16, 16, 7], [16, 16]]


@pytest.mark.parametrize("shard_rows", LAYOUTS, ids = ["one-shard", "three-shards-short-last", "two-shards"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int16], ids = ["bf16", "fp16", "int16"])
@pytest.mark.parametrize("T", [1, 2, 6, 15, 16, 17, 33])
def test_ram_gather_is_bit_exact_for_small_and_large_T(shard_rows, dtype, T):
    table, full = _ram_table(shard_rows, 128, dtype, seed = T)
    for uids in (_sorted_ids(table.num_rows, T, seed = T + 1), _boundary_ids(shard_rows)[:T]):
        out = torch.empty((uids.numel(), 128), dtype = dtype)
        table._gather_rows(uids, out)
        assert torch.equal(out.view(torch.int16), full[uids].view(torch.int16))


@pytest.mark.parametrize("n_shards,rps", [(2, 16), (3, 16), (4, 5)])
@pytest.mark.parametrize("small", [True, False])
def test_shard_cuts_equal_the_searchsorted_cuts(n_shards, rps, small):
    rng = random.Random(n_shards * 100 + rps)
    total = rps * (n_shards - 1) + rps // 2 + 1         # the last shard is short
    for _ in range(300):
        n = rng.randint(0, min(total, 24))
        uids = torch.tensor(sorted(rng.choices(range(total), k = n)), dtype = torch.int64)   # duplicates too
        ref = torch.searchsorted(uids, torch.arange(1, n_shards, dtype = torch.int64) * rps).tolist() + [n]
        assert row_table._shard_cuts(uids, rps, n_shards, small) == ref


def test_small_ram_gather_finds_its_cuts_without_a_torch_searchsorted(monkeypatch):
    table, full = _ram_table([16, 16, 7], 128, torch.bfloat16, seed = 5)
    uids = _boundary_ids([16, 16, 7])
    out = torch.empty((uids.numel(), 128), dtype = torch.bfloat16)

    def no_searchsorted(*args, **kwargs):
        raise AssertionError("small RAM gathers must cut by bisect, not torch.searchsorted")

    monkeypatch.setattr(torch, "searchsorted", no_searchsorted)
    table._gather_rows(uids, out)
    assert torch.equal(out.view(torch.int16), full[uids].view(torch.int16))


def test_lookup_with_inverse_map_is_bit_exact_for_small_ram_tables():
    try:
        torch.empty((1,), pin_memory = True)       # lookup() stages through pinned host memory
    except RuntimeError as e:
        pytest.skip(f"pinned host memory unavailable on this host: {e}")
    table, full = _ram_table([16, 16, 7], 128, torch.bfloat16, seed = 3)
    ids = torch.tensor([5, 20, 5, 38, 0, 16, 15, 31], dtype = torch.int64)

    def resolve(history, pin):
        uniq, inv = torch.unique(history, sorted = True, return_inverse = True)
        pin.uids[: uniq.numel()] = uniq
        pin.inverse[: history.numel()] = inv
        return pin.uids[: uniq.numel()], False

    out = table.lookup(ids, ids.numel(), resolve, lambda rows, pin, U: rows, torch.device("cpu"))
    assert torch.equal(out.view(torch.int16), full[ids].view(torch.int16))


class _PreadRecorder:
    """Stands in for ext.ngram_gather_cpu: records each call and serves the rows with pread."""

    def __init__(self):
        self.calls = []

    def __call__(self, fd, base_offset, row_bytes, uids, uid_base, out):
        self.calls.append((int(uids.numel()), int(uid_base), int(base_offset), int(row_bytes)))
        for i in range(uids.numel()):
            off = base_offset + (int(uids[i]) - int(uid_base)) * row_bytes
            data = os.pread(fd, row_bytes, off)
            assert len(data) == row_bytes
            out[i].view(torch.uint8).copy_(torch.frombuffer(bytearray(data), dtype = torch.uint8))


def _disk_table(tmp_path, shard_rows, width = 128, dtype = torch.bfloat16, seed = 0):
    g = torch.Generator().manual_seed(seed)
    handles, tensors = [], []
    for s, r in enumerate(shard_rows):
        t = torch.randn(r, width, generator = g).to(dtype).contiguous()
        path = tmp_path / f"wave1_shard{s}.bin"
        path.write_bytes(t.view(torch.uint8).numpy().tobytes())
        handles.append(DiskTensorHandle(key = f"k{s}", filename = str(path), abs_offset = 0,
                                        shape = [r, width], dtype = dtype))
        tensors.append(t)
    table = row_table.RowTable("wave1_disk", [f"k{s}" for s in range(len(shard_rows))])
    table._set_stores(handles)
    return table, torch.cat(tensors), handles


def _expected_disk_calls(uids, shard_rows, row_bytes, hinted):
    rps = shard_rows[0]
    ids = uids.tolist()
    calls = []
    for s in range(len(shard_rows)):
        last = s == len(shard_rows) - 1
        seg = [u for u in ids if u >= s * rps and (last or u < (s + 1) * rps)]
        if not seg:
            continue
        if hinted and len(seg) <= row_table.INLINE_MAX_ROWS:
            calls += [(1, s * rps, 0, row_bytes)] * len(seg)      # one pread per row, in line
        else:
            calls.append((len(seg), s * rps, 0, row_bytes))       # one batched call per shard segment
    return calls


@pytest.mark.skipif(os.name == "nt", reason = "the recorder reads with POSIX pread, as ngram_gather_cpu does on Linux")
@pytest.mark.parametrize("hinted,T", [(False, 3), (True, 3), (True, 17), (False, 17)])
def test_disk_gather_routing_and_calls_are_unchanged(tmp_path, monkeypatch, hinted, T):
    shard_rows = [16, 16, 7]
    table, full, handles = _disk_table(tmp_path, shard_rows)
    try:
        table.hinted = hinted
        rec = _PreadRecorder()
        searches = []
        real_searchsorted = torch.searchsorted

        def spy(*args, **kwargs):
            searches.append(1)
            return real_searchsorted(*args, **kwargs)

        monkeypatch.setattr(row_table.ext, "ngram_gather_cpu", rec, raising = False)
        monkeypatch.setattr(torch, "searchsorted", spy)
        uids = _sorted_ids(sum(shard_rows), T, seed = T)
        out = torch.empty((uids.numel(), 128), dtype = torch.bfloat16)
        table._gather_rows(uids, out)
        assert torch.equal(out.view(torch.int16), full[uids].view(torch.int16))
        assert rec.calls == _expected_disk_calls(uids, shard_rows, handles[0].row_bytes, hinted)
        assert len(searches) == 1, "disk streaming keeps its searchsorted cut points"
    finally:
        for h in handles:
            h.close()


def test_row_table_small_ram_cut_uses_bisect_and_the_shared_path_keeps_searchsorted():
    # One searchsorted remains, in the shared cut helper that the disk branch and the large-T RAM branch use.
    text = _read(ROW_TABLE_PY)
    assert text.count("torch.searchsorted(") == 1
    assert "bisect.bisect_left(" in text
    assert "INLINE_MAX_ROWS = 16" in text
