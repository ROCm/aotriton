# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
ATI description of bwd_kernel_dq_exact, the dQ kernel of the exact backward
(../kernel/bwd_kernel_dq_exact.py). Untuned: one configuration, the fastest of a
sweep on gfx950 (bf16, hdim 128, causal, GQA 32/8, seqlen 1023 to 8192).
Compiled only where every variant compiles without VGPR spills: gfx950, bf16,
BLOCK_DMODEL <= 128, no bias.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import aotriton.template_instantiation as ati
from ._common import check_value
from .bwd_kernel_dq import _bwd_disabled


def exact_disabled(f):
    return (_bwd_disabled(f) or f.arch != 'gfx950' or check_value(f, ['Q']) != '*bf16:16'
            or f.choices.BLOCK_DMODEL > 128 or f.choices.BIAS_TYPE != 0)


@dataclass
class BwdKernelDqExactPerf:
    BLOCK_M: np.int16 = 128
    BLOCK_N: np.int16 = 32
    NUM_XCDS: np.int8 = 8
    DEFAULT_COMPILER_OPTIONS: ClassVar[dict] = {'waves_per_eu': 1, 'num_warps': 4, 'num_stages': 1}


@ati.start
@ati.cite('op_attn_bwd.triton_split')
@ati.tensor('DQ', 'T_io', strides='stride_dq?', contiguous=-1)
@ati.tune.schema(BwdKernelDqExactPerf)
@ati.disable(when=exact_disabled, I_understand_this_overrides_cited_disable=True)
@ati.source('../kernel/bwd_kernel_dq_exact.py')
def bwd_kernel_dq_exact():
    pass
