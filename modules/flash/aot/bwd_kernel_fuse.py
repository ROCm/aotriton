# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
ATI description of the flash bwd_kernel_fuse kernel.

An ALTERNATIVE fused bwd backend (computes dQ/dK/dV/dB in one kernel), NOT called
by the triton_split metro. It cites the metro's sub-kernels for the merged operand
vocabulary (citation mode (b), rev0 §4.4), declaring only what differs:
BLOCK_DMODEL capped <= 256 (legacy CHOICE_FILTERS), Out (whose stride names differ
from bwd_preprocess's, rev1 §5), and its own perf (no NUM_XCDS). Stacked-@ form
over ../kernel/bwd_kernel_fuse.py.
"""

import itertools
from dataclasses import dataclass

import numpy as np

import aotriton.template_instantiation as ati
from aotriton.gpu_targets import AOTRITON_ARCH_WARPSIZE
from ._common import flash_disabled, block_dmodel_values, check_value, GFX1250_ARCHES


def _block_dmodel_values_capped():
    # The fused bwd kernel caps BLOCK_DMODEL at 256 (from the retired legacy
    # rule file bwd_kernel_fuse.py: `BLOCK_DMODEL: lambda x: x <= 256`).
    return [d for d in block_dmodel_values() if d <= 256]


def _fuse_disabled(f):
    """The cited bwd predicate, plus gfx1250: its tuning excluded this kernel."""
    if f.arch in GFX1250_ARCHES:
        return True
    return flash_disabled(f, gfx950_bad_hdims={48, 80})


@dataclass
class BwdKernelFusePerf:
    BLOCK_M: np.int16 = 16
    BLOCK_N: np.int16 = 16


def gen_autotune_configs(f):
    """Generate architecture-aware fused-backward tuning configurations."""
    arch = f.arch
    dtype = check_value(f, ['Q'])
    wave64 = AOTRITON_ARCH_WARPSIZE[arch] == 64
    wave32 = AOTRITON_ARCH_WARPSIZE[arch] == 32
    block_sizes = [16, 32, 64] if dtype != '*fp32:16' else [16, 32]
    waves_per_eu = [1, 2, 3, 4]
    num_warps = [4, 8] if wave32 else [2, 4]

    for block_m, block_n, waves, warps in itertools.product(
            block_sizes, block_sizes, waves_per_eu, num_warps):
        if block_m < block_n:
            continue  # Duplicate
        if wave64 and block_m == 64 and block_n == 64 and warps == 4:
            continue  # No optimal kernel according to the 0.8b tuning database
        if wave32 and block_m == 32 and block_n == 32 and warps != 4:
            continue  # Timeout
        kw = {
            'BLOCK_M': block_m,
            'BLOCK_N': block_n,
            'waves_per_eu': waves,
        }
        yield ati.tune.Config(kw, num_stages=1, num_warps=warps)


@ati.start
# Cite the bwd metro's key sub-kernels for the merged operand practices (mode b).
# Not bwd_preprocess: its FP32_OUT derive on Out would travel here (an inherited
# override on Out, the representative of T_io below, bakes T_io), and the fused
# kernel never takes an fp32 Out. Everything else it shares is on dk_dv.
@ati.cite('op_attn_bwd.triton_split.bwd_kernel_dk_dv')
@ati.cite('op_attn_bwd.triton_split.bwd_kernel_dq')
# Out declared locally: its strides stride_o{z,h,m,k} differ from bwd_preprocess's
# stride_o{z,h,m,n} (rev1 §5); the dtype T_io comes from the cites.
@ati.tensor('Out', 'T_io', strides='stride_o?', contiguous=-1)
# Local override: cap BLOCK_DMODEL at <= 256 (legacy CHOICE_FILTERS) -> 11 values.
@ati.scalar('BLOCK_DMODEL', options=_block_dmodel_values_capped())
# Own perf schema (no NUM_XCDS, unlike dk_dv/dq).
@ati.tune.schema(BwdKernelFusePerf)
@ati.tune.configs(gen_autotune_configs)
@ati.tune.binning(max_seqlen_q=ati.tune.binning.le,
                  max_seqlen_k=ati.tune.binning.le)
@ati.tune.fallback(PADDED_HEAD=False)
# Overrides the cited bwd kernels' predicate, which _fuse_disabled still calls.
@ati.disable(when=_fuse_disabled,
             I_understand_this_overrides_cited_disable=True)
@ati.source('../kernel/bwd_kernel_fuse.py')
def bwd_kernel_fuse():
    pass
