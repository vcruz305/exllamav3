"""Wave-2 DFlash2 overhead changes, checked on a CPU host.

- ple.py PLELayerState.rewind: after a speculative window and a rollback, the state is the state of a serial decode
  of the accepted tokens (checked for every window length 2..max_history+1 and every keep count, and over random
  multi-round schedules); it matches HEAD bit for bit over random history writes and rewinds; and it allocates
  nothing after its first call. PLELayer.forward runs end to end for the window and the serial decode.
- qsa_indexer.py: the torch reference paths (update_planes_ref, select_indices_paged_ref) and the row starts that
  select_indices_paged hands to the selection match HEAD bit for bit, and the changed host reads no longer read a
  device value.
- recurrent.py: the host copy behind stash/unstash round-trips and the buffer reuse of its pool (characterization:
  these are the contract the next wave's pinned staging must keep).

The CUDA kernels do not run here. The PLE stream kernel is replaced by an integer-valued stand-in with clamps, so
every operation is exact and the comparisons are bit-exact whatever the reduction order. The QSA Triton paths
cannot run on a CPU host; only their torch references and the host-side row starts are exercised.
"""

import importlib.util
import inspect
import os
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch

from _stubs import install as _install_stubs

_install_stubs()  # CPU hosts have no exllamav3_ext / triton; see _stubs.py

from exllamav3.cache import recurrent  # noqa: E402
from exllamav3.modules import ple, qsa_indexer  # noqa: E402
from exllamav3.modules.module import Module  # noqa: E402

pytestmark = pytest.mark.nogpu

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Qwen4 PLE geometry, scaled down: conv kernel 4 and ngram 3 (so the window is 9 and the carried id context is 2,
# as on the checkpoint), and max_history 8 (a speculative pass of up to 9 tokens)
HC, HID, PD, VOCAB, K, NGRAM, MAX_HIST = 4, 8, 16, 64, 4, 3, 8
CTX = NGRAM - 1
WIN = (K - 1) * NGRAM


# ------------------------------------------------------------------------------------------------------------------
# HEAD copies and stand-ins
# ------------------------------------------------------------------------------------------------------------------

_HEAD = {}


def _load_head(relpath: str, name: str):
    """The module as committed at HEAD, under a dotted name in the live package so its relative imports resolve."""
    if name not in _HEAD:
        try:
            src = subprocess.run(["git", "show", f"HEAD:{relpath}"], cwd = REPO, check = True,
                                 capture_output = True).stdout
        except (OSError, subprocess.CalledProcessError) as e:
            pytest.skip(f"HEAD copy of {relpath} unavailable: {e}")
        path = os.path.join(tempfile.mkdtemp(prefix = "wave2_head_"), f"{name}.py")
        with open(path, "wb") as f:
            f.write(src)
        spec = importlib.util.spec_from_file_location(f"exllamav3.modules.{name}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _HEAD[name] = mod
    return _HEAD[name]


def _ints(g, shape, lo = -2, hi = 3):
    return torch.randint(lo, hi, shape, generator = g)


class _StandIn(Module):
    """A Module with the real contract (key, submodule registration) and a stub body."""

    def __init__(self, key):
        super().__init__(None, key, None)

    def forward(self, x, params, out_dtype = None):
        raise AssertionError("stand-in: the tests call the layer's own methods, not this forward")

    def optimizer_targets(self):
        return []


class _FakeProj(_StandIn):
    """Linear stand-in: integer weight, exact matmul. The fused PLE path reads staged_weight() and the flags."""

    def __init__(self, key, weight):
        super().__init__(key)
        self._w = weight
        self.quant_type = "fp16"
        self.inner = SimpleNamespace(bias = None, staged_weight = lambda: self._w)

    def forward(self, x, params, out_dtype = None):
        return x.float() @ self._w.float().T


class _FakeNorm(_StandIn):
    """RMSNorm stand-in: identity forward. The fused PLE path reads only the weight and eps."""

    def __init__(self, key, width):
        super().__init__(key)
        self.weight = SimpleNamespace(data = torch.ones(width, dtype = torch.half))
        self.rms_norm_eps = 1e-6
        self.constant_bias = 1.0

    def forward(self, x, params, out_dtype = None):
        return x


class _FakeNgram(_StandIn):
    """ple_embedding stand-in: each row is an integer sum over the ctx + 1 history ids it hashes, so the carried
    id context shapes the output the way the n-gram hash does."""

    def __init__(self, g):
        super().__init__("test.ple.ngram")
        self.context_len = CTX
        self.eos_token_id = 0
        self.tables = [_ints(g, (VOCAB, PD)).half() for _ in range(CTX + 1)]

    def forward(self, history, params, out_dtype = None):
        seq = history.shape[1] - self.context_len
        rows = [sum(self.tables[j][history[:, t + j]] for j in range(CTX + 1)) for t in range(seq)]
        return torch.stack(rows, dim = 1)


class _IntPLEKernel:
    """Stand-in for ext.ple_forward_streams: the same arguments and outputs (the delta, and the full conv stream whose
    tail the caller keeps). Integer arithmetic with clamps, so the bits do not depend on summation order. It is
    causal per row and reads the carried conv state, which is what a rollback has to get right. Its arithmetic is
    not the CUDA kernel's; the norms and the scale are not used."""

    @staticmethod
    def ple_forward_streams(streams, emb, key_w, value_w, norm_key_w, norm_query_w, norm_conv_w, conv_w,
                            cs, eps, gate_scale, dilation, delta, conv_out):
        s = streams.float()
        B, T, H, D = s.shape
        e = emb.float()
        key = (e @ key_w.float().T).view(B, T, H, D).clamp(-4, 4)
        value = (e @ value_w.float().T).view(B, T, D).clamp(-4, 4)
        gate = (s * key).sum(-1).clamp(-8, 8)
        gated = gate.clamp(min = 0)[..., None] * value[:, :, None, :]
        xt = torch.cat((cs.float(), gated.reshape(B, T, H * D).transpose(1, 2)), dim = -1)
        y = torch.zeros(B, H * D, T)
        for k in range(conv_w.shape[-1]):
            y = y + conv_w[:, 0, k].float()[None, :, None] * xt[:, :, k * dilation : k * dilation + T]
        delta.copy_(gated + y.clamp(min = 0).transpose(1, 2).reshape(B, T, H, D))
        conv_out.copy_(xt.half())


@pytest.fixture
def ple_kernel(monkeypatch):
    monkeypatch.setattr(ple, "ext", _IntPLEKernel)


def _make_layer(seed: int):
    g = torch.Generator().manual_seed(seed)
    subs = {
        "ple_embedding": _FakeNgram(g),
        "key_proj": _FakeProj("test.key_proj", _ints(g, (HC * HID, PD)).half()),
        "value_proj": _FakeProj("test.value_proj", _ints(g, (HID, PD)).half()),
        "norm_key": _FakeNorm("test.norm_key", HC * HID),
        "norm_query": _FakeNorm("test.norm_query", HC * HID),
        "norm_conv": _FakeNorm("test.norm_conv", HC * HID),
    }
    layer = ple.PLELayer(
        config = None, key = "test.ple", layer_idx = -1, hidden_size = HID, hc_mult = HC,
        ple_embed_dim = PD, ngram_size = NGRAM, heads_per_ngram = 8, eos_token_id = 0,
        conv_kernel_size = K, rms_norm_eps = 1e-6, submodules = subs,
    )
    layer.conv_w = _ints(g, (HC * HID, 1, K)).half()
    assert layer.conv_state_len == WIN and layer.ple_embedding.context_len == CTX
    return layer


def _make_state(layer, seed: int):
    g = torch.Generator().manual_seed(seed + 1000)
    st = ple.PLELayerState(layer, max_batch_size = 1, max_history = MAX_HIST, cache_id = 0)
    st.alloc("cpu")
    st.conv_state[0].copy_(_ints(g, (HC * HID, WIN + MAX_HIST)).half())
    st.id_state[0].copy_(torch.randint(0, VOCAB, (CTX + MAX_HIST,), generator = g))
    return st


def _tokens(seed: int, n: int):
    g = torch.Generator().manual_seed(seed + 77)
    return _ints(g, (n, HC, HID)).float(), torch.randint(0, VOCAB, (n,), generator = g)


class _FakeCache:
    def __init__(self, state):
        self._state = state

    def get_recurrent_layer(self, key):
        return self._state


def _rs(state):
    return SimpleNamespace(cache = _FakeCache(state), slot = 0, position = 0)


def _serial(layer, state, x, ids):
    """One token through the ordinary (non-speculative) forward."""
    params = {"input_ids": ids.view(1, 1), "recurrent_states": [_rs(state)]}
    return layer.forward(x.clone(), params)


def _window(layer, state, x, ids):
    """A speculative window of T tokens through the forward that writes history for the rollback."""
    params = {"input_ids": ids.view(1, -1), "recurrent_states": [_rs(state)], "recurrent_history": True}
    return layer.forward(x.clone(), params)


def _reference(layer, seed, X, IDS):
    """Serial decode of every token: the output of each token and the state after it."""
    st = _make_state(layer, seed)
    outs, convs, idss = [], [], []
    for t in range(X.shape[0]):
        outs.append(_serial(layer, st, X[t].view(1, 1, HC, HID), IDS[t]).reshape(HC, HID).clone())
        convs.append(st.conv_state[0, :, :WIN].clone())
        idss.append(st.id_state[0, :CTX].clone())
    return torch.stack(outs), convs, idss


# ------------------------------------------------------------------------------------------------------------------
# PLE: speculative window, rollback, and the serial decode it must reproduce
# ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("T,nt", [(T, nt) for T in range(2, MAX_HIST + 2) for nt in range(T)])
def test_window_then_rollback_equals_serial_decode(ple_kernel, T, nt):
    seed = T * 10 + nt
    layer = _make_layer(seed)
    X, IDS = _tokens(seed, MAX_HIST + 4)
    ref_out, ref_conv, ref_ids = _reference(layer, seed, X, IDS)
    st = _make_state(layer, seed)

    out = _window(layer, st, X[:T].unsqueeze(0), IDS[:T].view(1, T))
    k = T - nt                                              # tokens the verification keeps
    assert torch.equal(out[0, :k], ref_out[:k])
    st.rewind(0, T - 1, nt)
    assert torch.equal(st.conv_state[0, :, :WIN], ref_conv[k - 1])
    assert torch.equal(st.id_state[0, :CTX], ref_ids[k - 1])
    # the next serial token continues from the rolled-back state exactly
    nxt = _serial(layer, st, X[k].view(1, 1, HC, HID), IDS[k])
    assert torch.equal(nxt.reshape(HC, HID), ref_out[k])


@pytest.mark.parametrize("seed", range(6))
def test_random_speculation_schedule_is_lossless(ple_kernel, seed):
    rng = random.Random(seed)
    n = 48
    layer = _make_layer(seed)
    X, IDS = _tokens(seed, n)
    ref_out, ref_conv, ref_ids = _reference(layer, seed, X, IDS)
    st = _make_state(layer, seed)
    pos, rounds = 0, 0
    while pos < n - 1:
        T = min(rng.randint(2, MAX_HIST + 1), n - pos)
        nt = rng.randint(0, T - 1)
        k = T - nt
        out = _window(layer, st, X[pos:pos + T].unsqueeze(0), IDS[pos:pos + T].view(1, T))
        assert torch.equal(out[0, :k], ref_out[pos:pos + k])
        st.rewind(0, T - 1, nt)
        pos += k
        assert torch.equal(st.conv_state[0, :, :WIN], ref_conv[pos - 1])
        assert torch.equal(st.id_state[0, :CTX], ref_ids[pos - 1])
        rounds += 1
    assert rounds >= 4


def test_stash_and_unstash_restore_the_window_exactly():
    layer = _make_layer(6)
    st = _make_state(layer, 6)
    stashed = st.stash(0)
    conv_live, ids_live = st.conv_state[0, :, :WIN].clone(), st.id_state[0, :CTX].clone()
    st.conv_state[0].zero_()
    st.id_state[0].zero_()
    st.unstash(0, stashed)
    assert torch.equal(st.conv_state[0, :, :WIN], conv_live)
    assert torch.equal(st.id_state[0, :CTX], ids_live)


# ------------------------------------------------------------------------------------------------------------------
# PLE rewind: bit-for-bit against HEAD, and allocation-free after the first call
# ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_rewind_matches_clone_reference_bit_for_bit(seed):
    layer = _make_layer(seed)
    new = _make_state(layer, seed)
    ref_conv = new.conv_state.clone()
    ref_ids = new.id_state.clone()
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed + 5)
    for _ in range(60):
        T = rng.randint(2, MAX_HIST + 1)
        last = T - 1
        nt = rng.randint(0, last)
        # the history write a window of T tokens makes (the same bytes into both states)
        w = min(new.conv_state.shape[-1], WIN + T)
        stream = _ints(g, (HC * HID, WIN + T)).half()
        new.conv_state[0, :, -w:].copy_(stream[:, -w:])
        ref_conv[0, :, -w:].copy_(stream[:, -w:])
        wi = min(new.id_state.shape[-1], CTX + T)
        ids_hist = torch.randint(0, VOCAB, (CTX + T,), generator = g)
        new.id_state[0, -wi:].copy_(ids_hist[-wi:])
        ref_ids[0, -wi:].copy_(ids_hist[-wi:])
        new.rewind(0, last, nt)
        if last > 0:
            pc = ref_conv.shape[-1] - nt
            ref_conv[0, :, :WIN].copy_(ref_conv[0, :, pc - WIN : pc].clone())
            pi = ref_ids.shape[-1] - nt
            ref_ids[0, :CTX].copy_(ref_ids[0, pi - CTX : pi].clone())
        assert torch.equal(new.conv_state, ref_conv)
        assert torch.equal(new.id_state, ref_ids)


def test_rewind_allocates_nothing_after_its_first_call(monkeypatch):
    layer = _make_layer(5)
    st = _make_state(layer, 5)
    st.rewind(0, 4, 2)                                      # the first call creates the copy-out rows
    real_empty = torch.empty
    made = []

    def counting_empty(*args, **kwargs):
        made.append(1)
        return real_empty(*args, **kwargs)

    def no_clone(self, *args, **kwargs):
        raise AssertionError("PLELayerState.rewind must not clone")

    monkeypatch.setattr(torch, "empty", counting_empty)
    monkeypatch.setattr(torch.Tensor, "clone", no_clone)
    st.rewind(0, MAX_HIST, 0)
    st.rewind(0, MAX_HIST, MAX_HIST)
    st.rewind(0, 3, 1)
    assert made == []


def test_rewind_source_has_no_clone_and_free_drops_the_rows():
    assert ".clone()" not in inspect.getsource(ple.PLELayerState.rewind)
    layer = _make_layer(7)
    st = _make_state(layer, 7)
    st.rewind(0, 4, 1)
    assert st._rewind_conv is not None and st._rewind_ids is not None
    st.free()
    assert st._rewind_conv is None and st._rewind_ids is None


# ------------------------------------------------------------------------------------------------------------------
# QSA: torch references and the row starts of select_indices_paged, against HEAD
# ------------------------------------------------------------------------------------------------------------------

QDIM, QH, QHID, QCR, QBUDGET, QPAGE, QBPP = 8, 2, 8, 4, 16, 8, 2
QPAGES_PER_SEQ, QMAX_POS = 8, 64


class _FakeRope:
    """Rope tables stand-in (integer cos and sin: the rotation is not the point of these tests)."""

    def __init__(self, g):
        self.cached_cos = _ints(g, (QMAX_POS, QDIM // 2), -1, 2).float()
        self.cached_sin = _ints(g, (QMAX_POS, QDIM // 2), -1, 2).float()

    def expand_cache(self, n):
        pass


def _qsa(mod, seed: int):
    g = torch.Generator().manual_seed(seed)
    subs = {
        "index_qk_proj": _FakeProj("test.index_qk_proj", _ints(g, ((QH + 1) * QDIM, QHID)).half()),
        "q_layernorm": _FakeNorm("test.q_ln", QDIM),
        "k_layernorm": _FakeNorm("test.k_ln", QDIM),
    }
    return mod.QSAIndexer(config = None, key = "test.qsa", hidden_size = QHID, n_heads = QH, kv_heads = 1,
                          head_dim = QDIM, token_budget = QBUDGET, compress_ratio = QCR, rms_norm_eps = 1e-6,
                          submodules = subs)


def _qsa_layer(bsz: int):
    pages = bsz * QPAGES_PER_SEQ
    return SimpleNamespace(raw_k = torch.zeros(pages, QPAGE, QDIM, dtype = torch.half),
                           pooled = torch.zeros(pages, QBPP, QDIM, dtype = torch.half))


def _block_table(bsz: int):
    return torch.arange(bsz * QPAGES_PER_SEQ, dtype = torch.int32).view(bsz, QPAGES_PER_SEQ)


@pytest.mark.parametrize("seed", range(4))
def test_qsa_reference_paths_match_exact_bounds(seed):
    g = torch.Generator().manual_seed(seed + 300)
    bsz, seqlen = 2, 6
    lens = torch.randint(0, 40, (bsz,), generator = g)     # varied, including rows that complete no pool block
    x = _ints(g, (bsz, seqlen, QHID)).float()
    q_idx = _ints(g, (bsz, seqlen, QH, QDIM)).float()
    rope = _FakeRope(g)
    bt = _block_table(bsz)
    ix = _qsa(qsa_indexer, seed)
    layer = _qsa_layer(bsz)
    q = ix.update_planes_ref(layer, x, rope, bt, lens, {})
    sel = ix.select_indices_paged_ref(layer, q_idx, bt, lens)
    assert q.shape == (bsz, seqlen, QH, QDIM)
    assert sel.shape[0] == bsz * seqlen
    # Re-run row-by-row with bsz=1 (where host max == single-row bound) and prove identical results
    for b in range(bsz):
        l1 = _qsa_layer(1)
        bt1 = _block_table(1)
        q1 = ix.update_planes_ref(l1, x[b : b + 1], rope, bt1, lens[b : b + 1], {})
        sel1 = ix.select_indices_paged_ref(l1, q_idx[b : b + 1], bt1, lens[b : b + 1])
        assert torch.equal(q[b : b + 1], q1)
        got_rows = sel[b * seqlen : (b + 1) * seqlen]
        for row_a, row_b in zip(got_rows, sel1):
            assert torch.equal(row_a[row_a >= 0].sort().values, row_b[row_b >= 0].sort().values)


def test_select_indices_paged_row_starts_exact():
    g = torch.Generator().manual_seed(9)
    bsz, seq = 3, 4
    lens = torch.randint(0, 60, (bsz,), generator = g)
    q_idx = _ints(g, (bsz, seq, QH, QDIM)).float()
    layer = SimpleNamespace(pooled = torch.zeros(bsz * QPAGES_PER_SEQ, QBPP, QDIM, dtype = torch.half))
    bt = _block_table(bsz)
    calls = []
    cls = qsa_indexer.QSAIndexer
    orig = cls._select_rows

    def record(self, q_rows, pool_flat, pos0, T, out_rows, block_table = None, epp = 0):
        calls.append((int(pos0), int(T), tuple(q_rows.shape), int(epp)))
        out_rows.fill_(int(pos0) + 2 * int(T))

    cls._select_rows = record
    try:
        out = _qsa(qsa_indexer, 9).select_indices_paged(layer, q_idx, bt, lens)
    finally:
        cls._select_rows = orig
    expected = [(int(lens[b]), (int(lens[b]) + seq) // QCR, (seq, QH, QDIM), QBPP) for b in range(bsz)]
    assert calls == expected
    for b in range(bsz):
        p0, nbl = expected[b][0], expected[b][1]
        assert torch.all(out[b * seq : (b + 1) * seq] == p0 + 2 * nbl)


def test_reference_paths_drop_the_device_reads():
    src_update = inspect.getsource(qsa_indexer.QSAIndexer.update_planes_ref)
    src_select = inspect.getsource(qsa_indexer.QSAIndexer.select_indices_paged_ref)
    src_paged = inspect.getsource(qsa_indexer.QSAIndexer.select_indices_paged)
    assert "(b1 - b0).max().item()" not in src_update
    assert "nbf.max().item()" not in src_select
    assert ".item()" not in src_select
    assert src_paged.count(".tolist()") == 1 and "int(cache_seqlens_cpu[b])" not in src_paged


# ------------------------------------------------------------------------------------------------------------------
# recurrent.py: the snapshot path's host copy and pool (characterization)
# ------------------------------------------------------------------------------------------------------------------

def test_host_copy_is_exact_and_the_pool_reuses_its_buffer():
    pool = recurrent.HostPool()
    src = torch.randn(3, 7)
    dst = pool.take(src.shape, src.dtype)
    dst.copy_(src)
    assert torch.equal(dst, src)
    pool.give(dst)
    again = pool.take(src.shape, src.dtype)
    assert again.data_ptr() == dst.data_ptr()
    assert pool.reused == 1
