# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the gfx1201 JIT body tests share: the import/skip bootstrap and GPU
selection, the host Philox and the kernels' dropout keep, NaN-slack operands, the
A-2 keep masks, varlen batches and the principal-diagonal cases, and the fp64
references (forward O and LSE; backward dQ, dK, dV, dB, LSE and Delta) with
their checks.

A test module imports `torch`, `np` and `pytestmark` from here first; the
kernel modules import after it, since it puts the FlyDSL kernel tree on sys.path.
Without a gfx1201 device or `AOTRITON_FLYDSL_KERNEL_ROOT` the importing module
is skipped before anything imports flydsl. Under pytest-xdist each worker takes
GPU (worker index % device count).
"""

import os
import sys

import pytest

KERNEL_ROOT = os.environ.get("AOTRITON_FLYDSL_KERNEL_ROOT")
if KERNEL_ROOT and KERNEL_ROOT not in sys.path:
    sys.path.append(KERNEL_ROOT)

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

if (not KERNEL_ROOT
        or not torch.cuda.is_available()
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201")):
    pytest.skip("needs a gfx1201 device and AOTRITON_FLYDSL_KERNEL_ROOT", allow_module_level=True)
pytestmark = []

_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _WORKER:
    torch.cuda.set_device(int(_WORKER[2:]) % torch.cuda.device_count())

import fmha_utils as fmha  # noqa: E402
import philox  # noqa: E402

TL = fmha.WINDOW_TOPLEFT
BR = fmha.WINDOW_BOTRIGHT
PRINCIPAL_DIAGONAL = (fmha.VARLEN_PRINCIPAL_DIAGONAL_TOP_LEFT, fmha.VARLEN_PRINCIPAL_DIAGONAL_BOTTOM_RIGHT)
LSE_LAYOUTS = {"ht": fmha.VARLEN_LSE_LAYOUT_HT, "th": fmha.VARLEN_LSE_LAYOUT_TH}
DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16}

# Tolerances, all gfx942's (modules/flash/flyc/gfx942):
# forward O against fp64 and LSE on rows that see a key (jit_common.py there);
FWD_ATOL = 1.5e-2
FWD_LSE_ATOL = 1e-4
# dQ and dB: max abs error relative to the largest reference value, floored at
# 1e-3 (test_bwd_dq_wide.py: a lone visible key makes dQ exactly 0, and
# dP - Delta then cancels in fp32);
DQ_REL_TOL = 1e-2
DQ_SCALE_FLOOR = 1e-3
# dK and dV: max abs error relative to the largest reference value, floored at
# 1 (test_bwd_dkdv_wide.py).
DKDV_REL_TOL = 1e-2

# Dropout: a 64-bit seed, so both Philox key words are live.
SEED, OFF1, OFF2, DROP_P = 0x123456789ABCDEF0, 1000, 77, 0.2

_M32 = 0xFFFFFFFF


def dtype_of(name):
    return DTYPES[name]


def dropout_kwargs():
    """The launch kwargs of the dropout stream `dropout_keep` models."""
    return dict(dropout_p=DROP_P,
                philox_seed=SEED,
                philox_offset1=torch.tensor([OFF1], dtype=torch.int64, device="cuda"),
                philox_offset2=OFF2)


# ---------------------------------------------------------------- dropout


def philox_4x32_10(seed, offsets):
    """Philox-4x32-10 with tl.randint4x's wiring (`philox.py`'s 32-bit width, the
    one gfx1201 uses): counter (offset lo, offset hi, 0, 0), key (seed lo, seed hi)."""
    u = np.uint64
    off = np.asarray(offsets, dtype=np.uint64)
    c0, c1 = off & u(_M32), (off >> u(32)) & u(_M32)
    c2, c3 = np.zeros_like(c0), np.zeros_like(c0)
    k0, k1 = u(seed & _M32), u((seed >> 32) & _M32)
    mul_a, mul_b = u(0xD2511F53), u(0xCD9E8D57)
    for _ in range(10):
        p0, p2 = c0, c2
        c0 = ((mul_b * p2) >> u(32)) ^ c1 ^ k0
        c2 = ((mul_a * p0) >> u(32)) ^ c3 ^ k1
        c1 = (mul_b * p2) & u(_M32)
        c3 = (mul_a * p0) & u(_M32)
        k0 = (k0 + u(0x9E3779B9)) & u(_M32)
        k1 = (k1 + u(0xBB67AE85)) & u(_M32)
    return np.stack([c.astype(np.uint32).view(np.int32) for c in (c0, c1, c2, c3)], -1)


def dropout_keep(planes, n_rows, n_cols, rows=None, cols=None):
    """The kernels' dropout keep, `[planes, rows, cols]` bool, of the stream
    `dropout_kwargs` sets (`philox.grid_plane` / `grid_offset`): plane `z * H + h`
    starts at offset1 + offset2 + plane * n_rows * stride, element (row, col) is
    slot col % 4 of offset + row * stride + col // 4, stride = ceil(n_cols / 4);
    `n_rows`, `n_cols` are max_seqlen_q, max_seqlen_k. `rows`, `cols` (default
    all) cut the leading block: a varlen sequence's rows are local."""
    rows = n_rows if rows is None else rows
    cols = n_cols if cols is None else cols
    stride = -(-n_cols // 4)
    zh = np.arange(planes, dtype=np.uint64)[:, None, None]
    m = np.arange(rows, dtype=np.uint64)[None, :, None]
    g = np.arange(-(-cols // 4), dtype=np.uint64)[None, None, :]
    offs = np.uint64(OFF1 + OFF2) + zh * np.uint64(n_rows * stride) + m * np.uint64(stride) + g
    rand = philox_4x32_10(SEED, offs).reshape(planes, rows, -1)[:, :, :cols]
    return torch.from_numpy(rand > philox.dropout_threshold(DROP_P)).cuda()


def dense_keep(b, h, sq, sk):
    """`dropout_keep` of a dense call, `[b, h, sq, sk]`."""
    return dropout_keep(b * h, sq, sk).view(b, h, sq, sk)


# ---------------------------------------------------------------- operands


def operand(*shape, dt=torch.bfloat16, nan_slack=False):
    """A random `shape` tensor. `nan_slack`: a (..., D) view of a (..., ceil8(D))
    tensor whose slack is NaN (the 8xD contract)."""
    if not nan_slack:
        return torch.randn(*shape, device="cuda", dtype=dt)
    *lead, d = shape
    full = torch.full((*lead, -(-d // 8) * 8), float("nan"), device="cuda", dtype=dt)
    view = full[..., :d]
    view.copy_(torch.randn(*shape, device="cuda", dtype=dt))
    return view


def assert_written(tag, **outs):
    """Every element a kernel owns is written: outputs start NaN-filled, so a NaN
    left here (outside the slack columns, which the views exclude) is a skipped write."""
    for name, t in outs.items():
        n = int(torch.isnan(t).sum())
        assert n == 0, f"{tag}: {name} keeps {n} NaN (unwritten elements)"


# ---------------------------------------------------------------- masks


def resolve(side_value, sentinel_value, numeric_shift):
    """One side of A-2: a sentinel resolves to its own value, a number shifts."""
    if side_value in (TL, BR):
        return sentinel_value
    return side_value + numeric_shift


def keep_mask(window, p, sq, sk, device="cuda"):
    """`[sq, sk]` boolean keep mask from the A-2 predicate (docs/Generalized Sliding
    Window Attention.md); `p` 1 measures numeric windows from the bottom-right diagonal."""
    wl, wr = window
    d = sk - sq
    left = resolve(wl, sq, -p * d)
    right = resolve(wr, d if wr == BR else 0, p * d)
    i = torch.arange(sq, device=device).view(sq, 1)
    j = torch.arange(sk, device=device).view(1, sk)
    return (j >= i - left) & (j <= i + right)


def band(causal_type, window, p, sq, sk, device="cuda"):
    """`[sq, sk]` keep mask of a build's causal_type (1/2: the causal sentinels, 3:
    `window` under principal diagonal `p`), or None when nothing is masked."""
    if causal_type == 0:
        return None
    if causal_type in (1, 2):
        s = TL if causal_type == 1 else BR
        return keep_mask((s, s), 0, sq, sk, device)
    return keep_mask(window, p, sq, sk, device)


# ---------------------------------------------------------------- shapes

# (causal_type, window): none, top-left, bottom-right, two numeric bands.
WINDOWS = ((0, None), (1, None), (2, None), (3, (100, 37)), (3, (-1, 3)))
# Sq < Sk: keys no row sees under top-left causal and the bands; Sq > Sk: rows
# that see no key.
SHAPES = ((333, 517), (517, 333))
# (seqlen_q, seqlen_k) per sequence: decode, shorter and longer K, ragged tiles.
SEQS = ((1, 300), (64, 320), (130, 130), (300, 37), (37, 200))

# Principal-diagonal cases (VarlenBits bit 18, `principal_diagonal_choice`): with
# d = seqlen_k - seqlen_q per sequence and p the bit, a numeric bound becomes
# L = wl - p*d, R = wr + p*d; sentinels are not shifted. The windows put L below 0,
# R past seqlen_k, a band off the diagonal and bands that miss every key of some
# rows; the shapes are decode, chunked prefill, square and Sq > Sk, dense and
# mixed in one varlen batch (PD_SEQS).
PD_WINDOWS = ((BR, 0), (8, 0), (0, 8), (4, 4), (-1, 3))
PD_SHAPES = ((1, 200), (48, 200), (150, 150), (200, 70), "varlen")
PD_SEQS = ((1, 130), (37, 160), (96, 96), (150, 40), (20, 3))


def varlen_batch(seqs, p=0, lse_layout=fmha.VARLEN_LSE_LAYOUT_HT):
    """`(cu_q, cu_k, varlen)` of a compact batch of (seqlen_q, seqlen_k) `seqs`,
    numeric windows measured from principal diagonal `p`; cu_* are Python lists."""
    lq = [a for a, _ in seqs]
    lk = [c for _, c in seqs]
    cu_q = [0] + [int(x) for x in np.cumsum(lq)]
    cu_k = [0] + [int(x) for x in np.cumsum(lk)]
    varlen = fmha.varlen_compact(torch.tensor(cu_q, device="cuda", dtype=torch.int32),
                                 torch.tensor(cu_k, device="cuda", dtype=torch.int32),
                                 max(lq),
                                 max(lk),
                                 lse_tokens=sum(lq),
                                 lse_layout=lse_layout)
    varlen["bits"] |= PRINCIPAL_DIAGONAL[p]
    return cu_q, cu_k, varlen


def dense_varlen(p):
    """A dense call's VarlenBits word with principal diagonal `p`."""
    return fmha.varlen_dense(principal_diagonal=PRINCIPAL_DIAGONAL[p])


# ---------------------------------------------------------------- forward reference


def fwd_reference(q, k, v, scale, bias=None, keep=None, mask=None):
    """fp64 `(O, LSE)` over `[..., sq, D]`, K and V already repeated to Q's heads; a
    row that sees no key has O = 0, LSE = -inf. `mask` is a keep mask, `keep` dropout's."""
    s = (q.double() @ k.double().transpose(-1, -2)) * scale
    if bias is not None:
        s = s + bias.double()
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    w = torch.softmax(s, dim=-1).nan_to_num()
    if keep is not None:
        w = w * keep / (1 - DROP_P)
    return w @ v.double(), torch.logsumexp(s, dim=-1)


def check_fwd(tag, out, lse, ref, ref_lse, atol=FWD_ATOL, lse_atol=FWD_LSE_ATOL):
    """Live rows against fp64; rows that see no key: O exactly 0, LSE +inf. `lse`
    None skips the LSE."""
    assert not bool(torch.isnan(out).any()), f"{tag}: {int(torch.isnan(out).sum())} NaN in O"
    # Rows seeing one key copy V/(1-p): the dtype's half ulp at |O| >= 4 is past FWD_ATOL.
    atol = max(atol, 2 ** -7 * ref.abs().max().item())
    err = (out.double() - ref).abs().max().item()
    assert err <= atol, f"{tag}: O off by {err:.3e}"
    dead = ~torch.isfinite(ref_lse)
    n = int((out[dead] != 0).sum())
    assert n == 0, f"{tag}: {n} nonzero elements in rows that see no key"
    if lse is None:
        return
    live = ~dead
    if bool(live.any()):
        lse_err = (lse.double() - ref_lse)[live].abs().max().item()
        assert lse_err <= lse_atol, f"{tag}: LSE off by {lse_err:.3e}"
    assert bool(torch.isinf(lse[dead]).all()) and bool((lse[dead] > 0).all()), f"{tag}: dead-row LSE is not +inf"


# ---------------------------------------------------------------- backward reference


def bwd_reference(q, k, v, do, scale, mask=None, bias=None, keep=None):
    """fp64 gradients over `[..., H, sq, D]` Q/dO and `[..., Hk, sk, D(v)]` K/V (GQA:
    H a multiple of Hk), as a dict:

        dq, dk, dv, ds (= dB)   the gradients; dK/dV folded over each group
        lse                     f32, +inf on rows that see no key (the forward's)
        delta                   f32, rowsum(dO * O) with O rounded to the input
                                dtype, as the forward stores it
        live                    `[..., H, sq]` rows that see a key
        unseen                  `[sk]` keys no row sees (None without a mask)

    The gradients use the f32 Delta the kernel is given, so they are exact for
    the kernel's inputs. `mask` is a `[sq, sk]` keep mask, `keep` dropout's."""
    g = q.shape[-3] // k.shape[-3]
    qd, dod = q.double(), do.double()
    kd = k.double().repeat_interleave(g, -3)
    vd = v.double().repeat_interleave(g, -3)
    s = (qd @ kd.transpose(-1, -2)) * scale
    if bias is not None:
        s = s + bias.double()
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    live = torch.isfinite(lse)
    pm = torch.exp(s - lse[..., None]).nan_to_num(0.0)
    dp = dod @ vd.transpose(-1, -2)
    pd = pm
    if keep is not None:
        pd = pm * keep / (1 - DROP_P)
        dp = dp * keep / (1 - DROP_P)
    o = (pd @ vd).to(q.dtype).double()
    delta = (dod * o).sum(-1).float()
    ds = pm * (dp - delta.double()[..., None])

    def fold(x):
        return x.unflatten(-3, (k.shape[-3], g)).sum(-3)

    return dict(dq=(ds @ kd) * scale,
                dk=fold(ds.transpose(-1, -2) @ qd) * scale,
                dv=fold(pd.transpose(-1, -2) @ dod),
                ds=ds,
                lse=torch.where(live, lse, torch.full_like(lse, float("inf"))).float(),
                delta=delta,
                live=live,
                unseen=None if mask is None else ~mask.any(0))


def dead_lse_variants(lse, live):
    """The LSE as the forward writes it (+inf for rows with no key), then, if any
    row has no key, a finite 0.0 there: the mask alone must zero those rows' P."""
    out = [("inf", lse)]
    if not bool(live.all()):
        out.append(("finite", torch.where(live, lse, torch.zeros_like(lse))))
    return out


def check_dq(tag, got, ref, live=None, rel=DQ_REL_TOL):
    """`got` within `rel` of the largest reference value (floored at DQ_SCALE_FLOOR);
    rows `live` excludes exactly 0. `live` is `got`'s shape without the last axis."""
    assert not bool(torch.isnan(got).any()), f"{tag}: {int(torch.isnan(got).sum())} NaN"
    scale = max(DQ_SCALE_FLOOR, ref.abs().max().item())
    err = (got.double() - ref).abs().max().item() / scale
    assert err <= rel, f"{tag}: off by {err:.3e} of {scale:.3e}"
    if live is not None and not bool(live.all()):
        n = int((got[~live] != 0).sum())
        assert n == 0, f"{tag}: {n} nonzero elements in rows that see no key"


def check_dkdv(tag, got, ref, unseen=None, rel=DKDV_REL_TOL):
    """`got` / `ref` are `[..., sk, D]`: max abs error within `rel` of
    max(1, max |ref|); keys no row sees (`unseen`, `[sk]`) exactly 0."""
    assert not bool(torch.isnan(got).any()), f"{tag}: {int(torch.isnan(got).sum())} NaN"
    scale = max(1.0, ref.abs().max().item())
    err = (got.double() - ref).abs().max().item()
    assert err <= rel * scale, f"{tag}: max abs error {err:.3e} against ref scale {scale:.3e}"
    if unseen is not None and bool(unseen.any()):
        stray = got.double()[..., unseen, :].abs().max().item()
        assert stray == 0.0, f"{tag}: keys seen by no row carry {stray:.3e}, expected 0"
