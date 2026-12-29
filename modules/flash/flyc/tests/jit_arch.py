# SPDX-License-Identifier: Apache-2.0

"""Which arch the JIT suites build for, and when they skip.

The arch is the first GPU's, and a suite runs wherever its dispatcher has a
row for it. Knob overrides are arch-specific, so a test variant that sets
some names the arch it belongs to and skips elsewhere.
"""

import os

import pytest


def device_arch():
    """The first GPU's arch without feature suffixes ("gfx950"), or None."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def require(dispatcher):
    """This GPU's arch; skips the calling module unless `dispatcher` serves it.

    Call it before importing anything that imports flydsl: a skip mark does not
    stop module-level imports, so a host without FlyDSL would fail collection.
    """
    if not os.environ.get("AOTRITON_FLYDSL_KERNEL_ROOT"):
        pytest.skip("needs AOTRITON_FLYDSL_KERNEL_ROOT", allow_module_level=True)
    arch = device_arch()
    if arch is None:
        pytest.skip("needs a GPU", allow_module_level=True)
    if arch not in dispatcher.arches():
        pytest.skip(f"{dispatcher.__name__} has no {arch} row", allow_module_level=True)
    return arch


def overrides(arch, variant):
    """`variant`'s knob overrides on `arch`, or a skip.

    `variant` is None (the policy's choice, every arch) or `(owner, overrides)`.
    """
    if variant is None:
        return None
    owner, knobs = variant
    if owner != arch:
        pytest.skip(f"knob variant {knobs} is {owner}'s")
    return knobs


def build(dispatcher, arch, meta, variant=None, **runtime):
    """`(fn, knobs)`: `meta` planned for `arch` and built, overrides checked.

    `runtime` is the call's runtime values (`max_seqlen_k=...`) for a dispatcher
    whose per-call rules read them (`tuning_fwd.plan`).
    """
    pins = overrides(arch, variant)
    meta, knobs = dispatcher.plan(arch, meta, overrides=pins, **runtime)
    for name, value in (pins or {}).items():
        assert getattr(knobs, name) == value, f"{name}={value} override ignored: {getattr(knobs, name)}"
    return dispatcher.builder(arch, meta, knobs), knobs


# The arches whose host requires a bias or dB row pitch, `stride(2)`, of at
# least ceil8(Sk): the 8xD contract of Q/K/V's head-dim pitch, the bias's last
# axis as D (gfx1201's `host._check_score_pitch`). The others check no pitch.
SCORE_PITCH_ARCHES = ("gfx1201",)


def score_tensor(t, arch=None):
    """`t`, a bias or dB `(..., Sk)`, laid out for `arch` (default: this GPU's).

    On an arch in `SCORE_PITCH_ARCHES`, a copy viewed from a `(..., ceil8(Sk))`
    tensor whose slack is NaN, so a read of it would show; elsewhere `t` itself,
    the layout those arches have always been tested with. Pitch a broadcast
    bias before `expand()`, which keeps the row pitch.
    """
    if (arch or device_arch()) not in SCORE_PITCH_ARCHES:
        return t
    torch = pytest.importorskip("torch")
    sk = t.shape[-1]
    full = torch.full((*t.shape[:-1], -(-sk // 8) * 8), float("nan"), device=t.device, dtype=t.dtype)
    out = full[..., :sk]
    out.copy_(t)
    return out
