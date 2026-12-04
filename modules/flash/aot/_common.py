# Copyright © 2023-2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os

# Shared across the flash kernel descriptions (attn_fwd / bwd_kernel_* / bwd_preprocess*).
MAIN_DTYPES = ['*fp16:16', '*bf16:16', '*fp32:16']

# The arches that use gfx1250's tech-preview tuning database.
GFX1250_ARCHES = ('gfx1250', 'gfx1250-strict')

# Arches whose attention forward may write an fp32 Out for fp16/bf16 inputs.
# The tuning build scripts set it empty: those functionals reuse the input dtype's tuning.
FP32_OUT_ARCHES = tuple(a.strip() for a in os.getenv('AOTRITON_FLASH_FP32_OUT_ARCHES',
                                                     default='gfx942,gfx950').split(',')
                        if a.strip())


def out_dtype_disabled(f, io='Q'):
    """True unless Out has the dtype of tensor `io`, or is fp32 for fp16/bf16 `io`
    on FP32_OUT_ARCHES. Kernels without an Out axis inherit it through whole-metro
    cites (bwd_kernel_dq), and it excludes nothing there."""
    if 'Out' not in f.compact_choices:
        return False
    if check_value(f, ['Out']) == check_value(f, [io]):
        return False
    return check_value(f, ['Out']) != '*fp32:16' or f.arch not in FP32_OUT_ARCHES


def block_dmodel_values():
    """The BLOCK_DMODEL axis values, overridable via AOTRITON_FLASH_BLOCK_DMODEL."""
    env = os.getenv('AOTRITON_FLASH_BLOCK_DMODEL',
                    default='16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 512')
    return [int(d) for d in env.split(',')]


def flash_disabled(f, *, gfx950_bad_hdims=()):
    """True if functional `f` must be excluded for compiler/numerical correctness.

    The single functional-disable predicate shared by the fwd and bwd ATI
    descriptions. `gfx950_bad_hdims` is the per-kernel set of BLOCK_DMODEL values
    the gfx950 compiler has a known numerical error on (fwd: {16}; bwd: {48, 80});
    everything else (causal+matrix-bias unsupported, RDNA 3/3.5 hdim>256, gfx1250
    NPOT hdim, gfx1250 hdim>256; gfx1250 includes gfx1250-strict) is common."""
    causal = f.choices.CAUSAL_TYPE
    hdim = f.choices.BLOCK_DMODEL
    bias_type = f.choices.BIAS_TYPE
    if causal != 0 and bias_type != 0:
        return True
    if f.arch.startswith(('gfx110', 'gfx115')) and hdim > 256:
        return True
    if f.arch == 'gfx950' and hdim in gfx950_bad_hdims:
        return True
    if f.arch in GFX1250_ARCHES and hdim > 256:  # no accurate candidate found beyond this
        return True
    if f.arch in GFX1250_ARCHES and hdim & (hdim - 1) != 0:  # NPOT head dims unsupported
        return True
    return False


def _empty_generator():
    return
    yield  # makes this a generator function


def check_value(functional, repr_name):
    if not isinstance(repr_name, list):
        repr_name = [repr_name]
    tc = functional.compact_choices
    for aname in repr_name:
        if aname in tc:
            return tc[aname].triton_compile_signature
    assert False, f'Cannot find {repr_name=} in {functional=}'

# NOTE: LutSancheck lives in modules/flash/aot/sancheck.py (sibling module),
# which imports check_value/_empty_generator from here directly. They stay
# defined here rather than in sancheck.py since aiter_fwd.py/aiter_bwd.py also
# depend on check_value from here.
