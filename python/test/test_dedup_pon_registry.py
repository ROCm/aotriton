# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DedupPonRegistry: a flyc kernel's knob sets split into each arch's common
pairs and each image's own, and the `#P` section the runtime rebuilds from
them (FlycKernel::invoke, include/aotriton/_internal/flyc_kernel.h)."""

import re

import pytest

from aotriton.utils import parse_pon
from aotriton.utils.registry import DedupPonRegistry

A = {'flyc_source': 'gfx950/fwd.py', 'block_m': 128, 'num_waves': 4, 'xcd_map': None}
B = {'flyc_source': 'gfx950/fwd.py', 'block_m': 64, 'num_waves': 4, 'xcd_map': None}


def _unpack(registry):
    """The C++ side's view: index -> string, as FlycKernelCluster reads it."""
    table, packed = registry.get_data()
    text = ''.join(s + '\0' for s in re.findall(r'"(.*?)\\0"', packed))
    offsets = [int(o) for o in table.split(', ')]
    return [text[o:text.index('\0', o)] for o in offsets]


def _stem_p(registry, arch, index):
    """`#P` the way FlycKernel::invoke joins its two views."""
    strings = _unpack(registry)
    common, specific = strings[registry.arch_common_index(arch)], strings[index]
    return ';'.join(s for s in (common, specific) if s)


def test_split_and_index_order():
    r = DedupPonRegistry()
    a = r.register('gfx950', A)
    b = r.register('gfx950', B)
    assert r.register('gfx950', dict(reversed(list(A.items())))) == a, 'equal knob sets share an index'
    assert (r.arch_common_index('gfx950'), a, b) == (0, 1, 2), 'arch-common reserved first'
    r.finalize()
    strings = _unpack(r)
    assert strings[0] == "flyc_source='gfx950/fwd.py';num_waves=4;xcd_map=None"
    assert strings[a] == 'block_m=128'
    assert strings[b] == 'block_m=64'
    for index, knobs in ((a, A), (b, B)):
        assert r.psel_section(index) == _stem_p(r, 'gfx950', index)
        assert parse_pon(r.psel_section(index)) == knobs


def test_one_knob_set_is_all_common():
    r = DedupPonRegistry()
    a = r.register('gfx950', A)
    r.finalize()
    assert _unpack(r)[a] == ''
    assert r.psel_section(a) == _stem_p(r, 'gfx950', a)
    assert parse_pon(r.psel_section(a)) == A


def test_arches_split_separately():
    r = DedupPonRegistry()
    a950 = r.register('gfx950', A)
    b950 = r.register('gfx950', B)
    a1201 = r.register('gfx1201', A | {'flyc_source': 'gfx1201/fwd.py'})
    b1201 = r.register('gfx1201', A | {'flyc_source': 'gfx1201/fwd.py', 'num_waves': 8})
    assert r.arch_common_index('gfx1201') == 3
    r.finalize()
    strings = _unpack(r)
    assert 'block_m=128' in strings[r.arch_common_index('gfx1201')]
    assert 'num_waves' not in strings[r.arch_common_index('gfx1201')]
    for arch, index in (('gfx950', a950), ('gfx950', b950), ('gfx1201', a1201), ('gfx1201', b1201)):
        assert r.psel_section(index) == _stem_p(r, arch, index)


def test_key_missing_from_one_knob_set_is_specific():
    r = DedupPonRegistry()
    a = r.register('gfx950', A)
    b = r.register('gfx950', {k: v for k, v in A.items() if k != 'xcd_map'})
    r.finalize()
    assert 'xcd_map' not in _unpack(r)[0]
    assert parse_pon(r.psel_section(a)) == A
    assert 'xcd_map' not in parse_pon(r.psel_section(b))


def test_order_of_use():
    r = DedupPonRegistry()
    r.register('gfx950', A)
    with pytest.raises(AssertionError):
        r.psel_section(1)
    r.finalize()
    with pytest.raises(AssertionError):
        r.register('gfx950', B)
    with pytest.raises(AssertionError):
        r.psel_section(r.arch_common_index('gfx950'))
