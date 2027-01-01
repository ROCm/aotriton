# SPDX-License-Identifier: MIT
"""Check the gfx1151 forward selector without building GPU images."""
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace as NS

import pytest

from aotriton.codegen.autotune import AutotuneCodeGenerator
from aotriton.codegen.parser import Parser


def image(waves, preload=True):
    return NS(perf_cdict=dict(PERSISTENT_TYPE=0, GRID_CU_MULTIP=2, BLOCK_M=32,
                              BLOCK_N=32, PRE_LOAD_V=preload, NUM_XCDS=1),
              copt_dict=dict(waves_per_eu=waves, num_warps=8, num_stages=1))


@pytest.fixture
def generator():
    Parser(Path(__file__).resolve().parents[2] / 'modules').load_family_aot('flash')
    gen = object.__new__(AutotuneCodeGenerator)
    gen._args = NS(build_for_tuning=False, external_tuning_database=None)
    gen._view = NS(empty=False)
    gen._f = NS(family='flash', name='attn_fwd', arch='gfx1151',
                choices=NS(BLOCK_DMODEL=256, PADDED_HEAD=False, CAUSAL_TYPE=0,
                           BIAS_TYPE=0, ENABLE_DROPOUT=False),
                compact_choices={'Q': NS(triton_compile_signature='*bf16:16')})
    # Deliberately put the alternative first and a different tile in between.
    gen._sigs = [image(3), image(3, preload=False), image(1)]
    return gen


@pytest.mark.parametrize('target,field,value', [
    ('_args', 'build_for_tuning', True),
    ('_args', 'external_tuning_database', 'custom'),
    ('_view', 'empty', True),
    ('_f', 'arch', 'gfx1150'),
    ('_f', 'arch', 'gfx1152'),
    ('_f', 'name', 'bwd_kernel_dq'),
    ('_f', 'compact_choices', {'Q': NS(triton_compile_signature='*fp16:16')}),
    ('choices', 'PADDED_HEAD', True),
    ('choices', 'BLOCK_DMODEL', 128),
    ('choices', 'CAUSAL_TYPE', 3),
    ('choices', 'BIAS_TYPE', 1),
    ('choices', 'ENABLE_DROPOUT', True),
])
def test_other_lookups_unchanged(generator, target, field, value):
    obj = generator._f.choices if target == 'choices' else getattr(generator, target)
    setattr(obj, field, value)
    assert generator.codegen_lut_return('original') == 'return original;'


def test_missing_image(generator):
    generator._sigs.pop(0)
    assert generator.codegen_lut_return('original') == 'return original;'


def test_generated_selector(generator, tmp_path):
    cxx = shutil.which('c++')
    if not cxx:
        pytest.skip('requires a host C++ compiler')
    code = generator.codegen_lut_return('original')
    source = tmp_path / 'lookup.cc'
    source.write_text("""
struct Params {
    int Max_seqlen_q, Max_seqlen_k, Num_head_q, Num_head_k;
    int Batch = 1, Varlen_bits = 0, Fp32_out = 0;
};
constexpr int pick(Params params, int original = 2) {
    """ + code + """
}
static_assert(pick({41, 4137, 18, 18}) == 0);
static_assert(pick({33, 4096, 16, 16}) == 0);
static_assert(pick({63, 8192, 32, 32}) == 0);
static_assert(pick({41, 4137, 18, 18}, 1) == 1);
static_assert(pick({32, 4137, 18, 18}) == 2);
static_assert(pick({64, 4137, 18, 18}) == 2);
static_assert(pick({41, 4095, 18, 18}) == 2);
static_assert(pick({41, 8193, 18, 18}) == 2);
static_assert(pick({41, 4137, 15, 15}) == 2);
static_assert(pick({41, 4137, 33, 33}) == 2);
static_assert(pick({41, 4137, 18, 6}) == 2);
static_assert(pick({41, 4137, 18, 18, 2}) == 2);
static_assert(pick({41, 4137, 18, 18, 1, 1}) == 2);
static_assert(pick({41, 4137, 18, 18, 1, 0, 1}) == 2);
""")
    subprocess.run([cxx, '-std=c++17', '-fsyntax-only', str(source)], check=True)
