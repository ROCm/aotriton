# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx950's candidates for the shared coverage sweep (`flyc/devtools/coverage_worker.py`)."""

# The fused single-pass backward: one build per KV rung, and the policy's pick.
from gfx950.tuning_fused_bwd import KV_LADDER as FUSED_KV_LADDER  # noqa: F401
from gfx950.tuning_fused_bwd import prefer_fused  # noqa: F401
from gfx950.tuning_fwd import Gfx950Knobs

# dQ overrides that drop the dB store (the sweep passes no dB).
DQ_NO_DB = {"store_db": False}


def dq_no_db_args(bias):
    """dQ launch arguments for no dB: none, the knob above drops the store."""
    return {}


def fwd_variants(meta, floor, cross_exact):
    """Forward candidates beyond the policy's builds, as `[(name, overrides)]`.

    `meta` is the group's planned metadata (gfx950's geometries do not
    depend on it). `floor` pins the D floor the per-call rules give the
    group's head dim.
    `cross_exact`: every geometry with the exact KV walk both on and off.
    """
    out = [("exact_kv_tiles", dict(floor, exact_kv_tiles=True))]
    walks = (("_exact", True), ("_padded", False)) if cross_exact else (("", None),)
    for w, bm, bn, gr in Gfx950Knobs._SUPPORTED_GEOMETRIES:
        for suffix, exact in walks:
            pins = dict(floor, num_waves=w, block_m=bm, block_n=bn, head_dim_granule=gr)
            if exact is not None:
                pins["exact_kv_tiles"] = exact
            out.append((f"geom_w{w}_m{bm}_n{bn}_g{gr}{suffix}", pins))
    return out


def split_variants(meta):
    """Split-backward variants beyond the policy's (`--dkdv_variants` adds more)."""
    return []
