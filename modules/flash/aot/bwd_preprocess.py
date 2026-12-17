# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
ATI description of bwd_preprocess (auxiliary bwd kernel).

Cites a bwd key kernel for the shared-operand practices (varlen_bits, seqinfo_q0,
seqinfo_q1, max_seqlen_q, hdim_vo — GAPS inherited by apparel name). Declares only
its own tensors + features + schema-only perf. Apparel renames (rev1 §4.3):
Delta -> D, D_HEAD -> BLOCK_DMODEL. Stacked-@ form over ../kernel/bwd_preprocess.py.

This description is deliberately unchanged by the varlen_bits port even though the
kernel it describes absorbed bwd_preprocess_varlen: the merged Triton kernel names
its arguments exactly as bwd_kernel_dk_dv does, so the GAPs above re-resolve by name
with no edit here. That is the whole reason the merged signature mirrors the cited
kernel's Q-side subset rather than either predecessor's.
"""

from dataclasses import dataclass

import numpy as np

import aotriton.template_instantiation as ati
from ._common import block_dmodel_values, check_value, MAIN_DTYPES


@dataclass
class BwdPreprocessPerf:
    BLOCK_M: np.int16 = 128


def _fp32_out(f):
    """FP32_OUT is set. The disable reading it travels to bwd_kernel_dq through
    its whole-metro @ati.cite; dq has no FP32_OUT axis, so there it reads as unset."""
    c = f.choice.get('FP32_OUT')
    return c is not None and c.triton_compile_signature == 1


def _fp32_out_redundant(f):
    """FP32_OUT=1 on fp32 inputs compiles the same kernel as FP32_OUT=0."""
    return _fp32_out(f) and '*fp32' in check_value(f, ['Out'])


@ati.start
# Cite a bwd key kernel (citing the whole metro would be circular — the metro calls
# this preprocess). The 3-segment cite resolves via the flat kernel registry.
# The cited bwd_kernel_dk_dv carries _bwd_disabled (reads CAUSAL_TYPE/BLOCK_DMODEL/
# BIAS_TYPE), which are not in this preprocess kernel's choice space, so it is
# replaced by preprocess's own, unrelated, exclusion (rev0 §4.5).
@ati.disable(when=_fp32_out_redundant, I_understand_this_overrides_cited_disable=True)
@ati.cite('op_attn_bwd.triton_split.bwd_kernel_dk_dv')
@ati.type_var('T_io', dtype=MAIN_DTYPES, signature_name='Out')
# DO is declared first so it, not Out, is T_io's representative argument: the
# derive below retypes Out, and a derived representative would bake T_io.
@ati.tensor('DO',  'T_io', strides='stride_do?', contiguous=-1)
@ati.tensor('Out', 'T_io', strides='stride_o?', contiguous=-1)
@ati.tensor('Delta', 'LazyTensor:*fp32:16', rank=2, wires_to='D')
@ati.scalar('D_HEAD', options=block_dmodel_values(), wires_to='BLOCK_DMODEL')
@ati.scalar('PADDED_HEAD', options=[False, True])
# fp32 Out for fp16/bf16 inputs (DO stays in the input dtype). The op passes Out
# relabeled as the input dtype, so T_io still keys the functional and FP32_OUT
# says what is really behind the Out pointer.
@ati.scalar('FP32_OUT', options=[0, 1])
@ati.derives('Out', to=lambda f: '*fp32:16', when=_fp32_out)
@ati.tune.schema(BwdPreprocessPerf)         # schema-only -> untunable
@ati.tune.fallback(PADDED_HEAD=False)
@ati.source('../kernel/bwd_preprocess.py')
def bwd_preprocess():
    pass
