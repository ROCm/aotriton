# SPDX-License-Identifier: Apache-2.0

"""The flyc forward's per-call rules (`variants`, read by `tuning_fwd`).

No GPU and no FlyDSL: the rules, the tuning policy and the AOT/JIT entries are
all pure Python. The rule semantics themselves are ATI's, tested in
`python/test/test_runtime_rules.py`.

For every gfx950 forward functional, `verify` checks that what AOT would compile
and select agrees with what JIT applies at every cell of the common refinement.
"""

import itertools

import pytest

import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
import tuning_fwd
from aotriton.template_instantiation.ir.runtime_rules import builds, verify
from fmha_meta import CAUSAL_BOTTOM_RIGHT, CAUSAL_NONE, CAUSAL_WINDOW, RUNTIME_VALUES, FmhaInputMetadata


# ---------------------------------------------------------------------------
# The gfx950 forward policy
# ---------------------------------------------------------------------------

def _functionals():
    axes = itertools.product((32, 64, 96, 128, 160, 192, 224, 256, 384, 512),
                             (False, True),
                             (CAUSAL_NONE, CAUSAL_BOTTOM_RIGHT, CAUSAL_WINDOW),
                             (False, True),
                             (False, True))
    for block_dmodel, padded_head, causal_type, bias, dropout in axes:
        if bias and causal_type != CAUSAL_NONE:
            continue
        yield FmhaInputMetadata(num_heads=1,
                                dtype_str='bf16',
                                causal_type=causal_type,
                                block_dmodel=block_dmodel,
                                padded_head=padded_head,
                                bias=bias,
                                dropout=dropout)


@pytest.mark.parametrize('meta', list(_functionals()), ids=lambda m: (
    f'd{m.block_dmodel}{"p" if m.padded_head else ""}-c{m.causal_type}'
    f'{"-bias" if m.bias else ""}{"-drop" if m.dropout else ""}'))
def test_gfx950_fwd_aot_builds_agree_with_jit(meta):
    found = verify(tuning_fwd.variants('gfx950', meta), RUNTIME_VALUES)
    result = tuning_fwd.aot_builds('gfx950', meta)
    if isinstance(result, tuple):
        assert len(found) == 1 and found[0][0] == [{}]
        return
    result = list(result)
    assert [boxes for boxes, _, _ in result] == [boxes for boxes, _ in found]
    # Every build resolves, and no two share knobs (one image each).
    knobs = [tuple(sorted(k.items())) for _, _, k in result]
    assert len(set(knobs)) == len(knobs)


def _aot(block_dmodel, padded_head, causal_type=CAUSAL_NONE, **features):
    meta = FmhaInputMetadata(num_heads=1,
                             dtype_str='bf16',
                             causal_type=causal_type,
                             block_dmodel=block_dmodel,
                             padded_head=padded_head,
                             **features)
    result = tuning_fwd.aot_builds('gfx950', meta)
    return [result] if isinstance(result, tuple) else list(result)


def test_gfx950_fwd_build_counts():
    # D floor x {granule 32 at <= 32 keys, default, padded walk from 129 keys, family A}
    assert len(_aot(128, True)) == 8
    # {granule 32, default, family A with the padded walk}
    assert len(_aot(128, False)) == 3
    # {default, BLOCK_M 64 for short Q}; JIT's causal bottom-right takes the window rules.
    assert len(_aot(128, False, CAUSAL_WINDOW)) == 2
    assert len(_aot(128, False, CAUSAL_BOTTOM_RIGHT)) == 2
    # Windows with dropout: granule 32 everywhere, one build.
    assert len(_aot(128, False, CAUSAL_WINDOW, dropout=True)) == 1
    # No rule for no-mask dropout at tile 128.
    assert len(_aot(128, False, dropout=True)) == 1
    # Tile 64: {BLOCK_M 64 for short Q, default, family A for long Q over short K}
    assert len(_aot(64, False)) == 3
    # Tile 192: {default, family A for long Q over short K}
    assert len(_aot(192, False)) == 2
    # Tile 256 with dropout: {BLOCK_M 64 for short Q, default, padded walk from 256 keys}
    assert len(_aot(256, False, dropout=True)) == 3
    # No rule at the other tiles.
    assert len(_aot(32, False)) == 1
    assert len(_aot(512, False)) == 1


def _jit(head_dim, causal_type, **values):
    meta = FmhaInputMetadata(num_heads=8,
                             dtype_str='bf16',
                             causal_type=causal_type,
                             block_dmodel=None,
                             head_dim=head_dim)
    return tuning_fwd.plan('gfx950', meta, **values)[1]


def test_gfx950_fwd_jit_padded_head_walk():
    assert _jit(100, CAUSAL_NONE, max_seqlen_q=64, max_seqlen_k=128).exact_kv_tiles is True
    assert _jit(100, CAUSAL_NONE, max_seqlen_q=64, max_seqlen_k=129).exact_kv_tiles is False
    assert _jit(100, CAUSAL_NONE, max_seqlen_q=64, max_seqlen_k=129).hdim_qk_floor == 96
    # Windows keep the exact walk at every length.
    assert _jit(100, CAUSAL_WINDOW, max_seqlen_q=4096, max_seqlen_k=4096).exact_kv_tiles is True
    assert _jit(128, CAUSAL_BOTTOM_RIGHT, max_seqlen_q=64, max_seqlen_k=64).hdim_qk_floor == 0


def test_gfx950_fwd_jit_none_override_pins_nothing():
    """`None` is "the policy decides" however the override is spelled, so the
    sequence-length rule on that knob still applies."""
    from gfx950.tuning_fwd import FmhaKnobs
    values = dict(max_seqlen_q=64, max_seqlen_k=256)
    expected = _jit(100, CAUSAL_NONE, **values)
    assert expected.exact_kv_tiles is False
    for overrides in ({'exact_kv_tiles': None}, FmhaKnobs(exact_kv_tiles=None)):
        assert _jit(100, CAUSAL_NONE, overrides=overrides, **values) == expected


def test_gfx950_fwd_jit_sequence_length_optima():
    def geometry(*args, **values):
        k = _jit(*args, **values)
        return k.num_waves, k.block_m, k.head_dim_granule, k.exact_kv_tiles
    # No mask: granule 32 at <= 32 keys, family A walking the padding at long Q and K.
    assert geometry(128, CAUSAL_NONE, max_seqlen_q=64, max_seqlen_k=32) == (4, 128, 32, True)
    assert geometry(128, CAUSAL_NONE, max_seqlen_q=64, max_seqlen_k=33) == (4, 128, 64, True)
    assert geometry(128, CAUSAL_NONE, max_seqlen_q=256, max_seqlen_k=512) == (8, 256, 64, False)
    assert geometry(128, CAUSAL_NONE, max_seqlen_q=255, max_seqlen_k=512) == (4, 128, 64, True)
    # Windows (JIT's causal bottom-right too): BLOCK_M 64 for short Q.
    for causal_type in (CAUSAL_WINDOW, CAUSAL_BOTTOM_RIGHT):
        assert geometry(128, causal_type, max_seqlen_q=32, max_seqlen_k=64) == (4, 64, 64, True)
        assert geometry(128, causal_type, max_seqlen_q=33, max_seqlen_k=64) == (4, 128, 64, True)
        assert geometry(128, causal_type, max_seqlen_q=4096, max_seqlen_k=4096) == (4, 128, 64, True)


def test_gfx950_fwd_jit_needs_the_values_its_rules_read():
    with pytest.raises(ValueError, match="'max_seqlen_k', 'max_seqlen_q'"):
        _jit(100, CAUSAL_NONE)
    # Pinning the knob a rule decides makes the rule moot (padded causal
    # bottom-right with dropout: the exact-walk rule is the only one reading a
    # sequence length).
    meta = FmhaInputMetadata(num_heads=8,
                             dtype_str='bf16',
                             causal_type=CAUSAL_BOTTOM_RIGHT,
                             dropout=True,
                             block_dmodel=None,
                             head_dim=100)
    _, knobs = tuning_fwd.plan('gfx950', meta, overrides={'exact_kv_tiles': False})
    assert knobs.exact_kv_tiles is False


def test_gfx1201_fwd_has_one_build():
    # A functional no rule names (dropout) keeps one build.
    meta = FmhaInputMetadata(num_heads=1,
                             dtype_str='bf16',
                             causal_type=CAUSAL_NONE,
                             block_dmodel=128,
                             padded_head=True,
                             dropout=True)
    assert isinstance(tuning_fwd.aot_builds('gfx1201', meta), tuple)


def test_gfx1201_gqa_packing_rules():
    """GQA head packing by the call's GQA ratio: packed only for a ratio the
    rules name; an MHA call needs no sequence length for them."""
    meta = FmhaInputMetadata(num_heads=16, dtype_str='bf16', causal_type=CAUSAL_NONE, block_dmodel=None, head_dim=128)
    runtime = dict(max_seqlen_q=16, max_seqlen_k=1024)
    assert tuning_fwd.plan('gfx1201', meta, gqa_group=8, **runtime)[1].q_heads_per_block == 8
    assert tuning_fwd.plan('gfx1201', meta, gqa_group=2, **runtime)[1].q_heads_per_block == 2
    assert tuning_fwd.plan('gfx1201', meta, gqa_group=3, **runtime)[1].q_heads_per_block == 1
    assert tuning_fwd.plan('gfx1201', meta, gqa_group=8, max_seqlen_q=4096)[1].q_heads_per_block == 1
    # The ratio from the metadata's head counts.
    gqa = FmhaInputMetadata(num_heads=16,
                            num_kv_heads=4,
                            dtype_str='bf16',
                            causal_type=CAUSAL_NONE,
                            block_dmodel=None,
                            head_dim=128)
    assert tuning_fwd.plan('gfx1201', gqa, **runtime)[1].q_heads_per_block == 4
    assert tuning_fwd.plan('gfx1201', meta)[1].q_heads_per_block == 1


def test_gfx1201_gqa_packing_yields_to_pinned_geometry():
    """A call that pins the block's geometry keeps one head per block, where the
    packing rules would split waves the pinned geometry does not have."""
    import tuning_dq

    runtime = dict(max_seqlen_q=16, max_seqlen_k=1024, gqa_group=8)
    fwd = FmhaInputMetadata(num_heads=16, dtype_str='bf16', causal_type=CAUSAL_NONE, block_dmodel=None, head_dim=64)
    assert tuning_fwd.plan('gfx1201', fwd, **runtime)[1].q_heads_per_block == 8
    assert tuning_fwd.plan('gfx1201', fwd, overrides=dict(row_subtiles=2), **runtime)[1].q_heads_per_block == 1
    dq = FmhaInputMetadata(num_heads=16, dtype_str='bf16', causal_type=CAUSAL_NONE, block_dmodel=None, head_dim=128)
    assert tuning_dq.plan('gfx1201', dq, **runtime)[1].q_heads_per_block == 8
    assert tuning_dq.plan('gfx1201', dq, overrides=dict(num_waves=4), **runtime)[1].q_heads_per_block == 1
