# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""utils/compat_altwheel_yaml.py, the stand-in for the PyYAML API altwheel uses on hosts
without PyYAML: the yaml altwheel reads and writes is strings only, and the stand-in must agree
with PyYAML on everything it accepts and refuse (not misread) the rest."""

from pathlib import Path

import pytest
import yaml

from aotriton.utils import compat_altwheel_yaml as compat

ROOT = Path(__file__).resolve().parents[2]       # the checkout: aotriton may be installed elsewhere
REPO_YAMLS = sorted([*(ROOT / '.ci').glob('*.yaml'), ROOT / 'docs' / 'AltWheelExample.yaml'])

DOCS = [
    'a: x\nb: two\n',
    '# comment\nvenvs:   # trailing\n  a: x # c\n  b: "q # not a comment"\n  c: \'it\'\'s\'\n',
    'rules:\n  - gmatches:\n      family: sparse_*\n    venv: vllm\n  - rmatches:\n      arch: gfx110.\n    venv: navi3x\n',
    'rules:\n- a: x\n  b: y\n- c: z\n',                                    # sequence at the key's indent
    'k:\n  - a\n  - b c\n',
    'rules:\n  - "matches":\n      arch: gfx1100\n    venv: x\n  - \'rmatches\':\n      arch: y\n    "venv": z\n',   # quoted keys
    'url: triton @ git+https://github.com/ROCm/triton@a/b/c#0123456789abcdef0123456789abcdef01234567\n',
    "m: 'triton==3.9.0; python_version >= \"3.10\"'\n",
    '"quoted key": x\n\'single\': y\nplain key: z\n',
    'empty_map: {}\nempty_seq: []\nempty_value:\nafter: x\n',
    'esc: "a\\tb\\n\\u00e9 \\"q\\" # still inside"\n',
    'a: "x\\" # inside" # outside\nb: \'it\'\'s # inside\' # outside\nc: "back\\\\" # outside\n',
    'path: /abs/x.whl\nwin: C:\\x\nurl2: http://h:80/p?q=1#frag\nre: ^gfx110[0-3]$\n',
    '---\na: x\n',
    '',
    '# only a comment\n',
    # strings in PyYAML, so strings here: not booleans, nulls or numbers
    'a: oN\nb: nO\nc: 1.2.3\nd: 1e3\ne: 0o17\nf: 089\ng: yes_\nh: Truee\ni: +\nj: -x\nk: 3d\nl: .5x\n',
]


@pytest.mark.parametrize('text', DOCS)
def test_agrees_with_pyyaml(text):
    assert compat.safe_load(text) == yaml.safe_load(text)


@pytest.mark.parametrize('path', REPO_YAMLS, ids=lambda p: p.name)
def test_repo_yamls(path):
    assert compat.safe_load(path.read_text()) == yaml.safe_load(path.read_text())
    assert compat.safe_load(path.open()) == yaml.safe_load(path.read_text())    # a stream too


@pytest.mark.parametrize('word', sorted(compat._NOT_STRINGS) + [
    '1', '-3', '+7', '3.12', '.5', '1.', '1_000', '0x1F', '0b101', '0755', '1:30', '1e+3', '.inf', '-.INF', '.nan',
])
def test_what_yaml_reads_as_another_type_must_be_quoted(word):
    # PyYAML reads each of these as a bool, null or number (except 1e+3, which it keeps a string:
    # refused anyway would be wrong, so it is not in the list) -- the stand-in must not guess
    if yaml.safe_load(f'a: {word}')['a'].__class__ is str:
        assert compat.safe_load(f'a: {word}') == {'a': word}
    else:
        with pytest.raises(compat.YAMLError, match='write it in quotes'):
            compat.safe_load(f'a: {word}')
        assert compat.safe_load(f'a: "{word}"') == {'a': word}                  # quoted: a string
        assert compat.safe_load(f"a: '{word}'") == {'a': word}


@pytest.mark.parametrize('text', [
    'a: &x y\nb: *x\n',
    'a: !!str y\n',
    'a: |\n  text\n',
    'a: >\n  text\n',
    'a: first\n  continued\n',
    'a: 1\n---\nb: 2\n',
    '? complex\n: key\n',
    '\ta: x\n',
    'a: "unterminated\n',
    'a: "two" "quoted"\n',
    "a: 'two' 'quoted'\n",
    'a: [x, y]\n',
    'a: {x: y}\n',
    'a: "bad \\q escape"\n',
    '%YAML 1.2\na: x\n',
    'a: x\n b: y\n',                                                       # bad indentation
    'a:\n  - - nested\n',
    '- x\n- y\n  more\n',
])
def test_refuses_what_it_cannot_read(text):
    with pytest.raises(compat.YAMLError):
        compat.safe_load(text)


DATA = [
    {'venvs': {'default': 'triton @ file:///cache/wheels/triton-3.4.0+git6b70e716-cp310-cp310-linux_x86_64.whl',
               'p': 'python:/opt/py/bin/python',
               'm': 'triton==3.9.0; python_version >= "3.10"',
               'pin': 'triton @ git+https://x/y@a/b#0123456789abcdef0123456789abcdef01234567'},
     'rules': [{'rmatches': {'arch': '^gfx110[0-3]$'}, 'venv': 'navi3x'},
               {'matches': {'arch': 'gfx1100'}, 'venv': 'x'}]},
    {'tricky': ['yes', 'no', 'null', '~', '1', '1.5', 'true', '', ' lead', 'trail ', 'a: b', 'a #b', '- x', '? y',
                '@at', '&a', '*a', '!t', '|', '>', 'k: v # c', 'ünï', 'tab\there', 'multi\nline', "it's", '0x1F'],
     'empty': {}, 'empty_list': []},
    [{'a': 'x', 'b': ['y', 'z']}, 'w'],
    {'k': {'nested': {'deep': [{'x': 'y'}]}}},
]


@pytest.mark.parametrize('data', DATA)
def test_dump_round_trips(data):
    text = compat.safe_dump(data)
    assert yaml.safe_load(text) == data                  # PyYAML reads what we wrote
    assert compat.safe_load(text) == data                # and so do we


def test_dump_quotes_every_string_a_reader_could_mistake():
    text = compat.safe_dump({'k': ['yes', '1', '1.5', 'null', '0x1F', 'plain', 'a/b']})
    assert text == 'k:\n  - "yes"\n  - "1"\n  - "1.5"\n  - "null"\n  - "0x1F"\n  - plain\n  - a/b\n'


@pytest.mark.parametrize('value', [1, 1.5, float('inf'), True, None, object()])
def test_dump_writes_strings_only(value):
    with pytest.raises(compat.YAMLError):
        compat.safe_dump({'a': value})
    with pytest.raises(compat.YAMLError):
        compat.safe_dump({value: 'x'})


def test_dump_keeps_order():
    assert list(yaml.safe_load(compat.safe_dump({'z': 'x', 'a': 'y'}))) == ['z', 'a']
    with pytest.raises(compat.YAMLError):
        compat.safe_dump({'z': 'x'}, sort_keys=True)
