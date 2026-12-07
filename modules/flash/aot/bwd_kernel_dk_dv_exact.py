# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
ATI description of bwd_kernel_dk_dv_exact, the dK/dV kernel of the exact backward
(../kernel/bwd_kernel_dk_dv_exact.py). Untuned: one configuration, the fastest of
a sweep on gfx950 (bf16, hdim 128, causal, GQA 32/8, seqlen 1023 to 8192).
Compiled for the same functionals as bwd_kernel_dq_exact.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import aotriton.template_instantiation as ati
from .bwd_kernel_dq_exact import exact_disabled


@dataclass
class BwdKernelDkDvExactPerf:
    BLOCK_M: np.int16 = 64
    BLOCK_N: np.int16 = 32
    NUM_XCDS: np.int8 = 8
    DEFAULT_COMPILER_OPTIONS: ClassVar[dict] = {'waves_per_eu': 1, 'num_warps': 2, 'num_stages': 1}


@ati.start
@ati.cite('op_attn_bwd.triton_split.bwd_kernel_dk_dv')
@ati.tune.schema(BwdKernelDkDvExactPerf)
@ati.disable(when=exact_disabled, I_understand_this_overrides_cited_disable=True)
@ati.source('../kernel/bwd_kernel_dk_dv_exact.py')
def bwd_kernel_dk_dv_exact():
    pass
