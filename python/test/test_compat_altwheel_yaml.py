# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""utils/compat_yaml.py, the stand-in for the PyYAML API altwheel uses on hosts
without PyYAML: it must agree with PyYAML on everything it accepts, and refuse
(not misread) everything else."""

import textwrap
from pathlib import Path

import pytest
import yaml

from aotriton.utils import compat_yaml

ROOT = Path(compat_yaml.__file__).resolve().parents[2]
REPO_YAMLS = sorted([*(ROOT / '.ci').glob('*.yaml'), ROOT / 'docs' / 'AltWheelExample.yaml'])

DOCS = [
    'a: 1\nb: two\nc: [1, 2, three]\nd: {x: 1, y: "z: w"}\n',
    '# comment\nvenvs:   # trailing\n  a: x # c\n  b: "q # not a comment"\n  c: \'it\'\'s\'\n',
    'rules:\n  - gmatches:\n      family: sparse_*\n    venv: vllm\n  - matches: {arch: gfx1100}\n    venv: navi3x\n',
    'rules:\n- a: 1\n  b: 2\n- c: 3\n',                                   # sequence at the key's indent
    'k:\n  - - 1\n    - 2\n  - [3, 4]\n',
    'x: ~\ny: null\nz:\nt: true\nf: False\nyes_: yes\nn: -3\nfl: 3.12\nv: 1.2.3\ns: "007"\n',
    'url: triton @ git+https://github.com/ROCm/triton@a/b/c#0123456789abcdef0123456789abcdef01234567\n',
    "m: 'triton==3.9.0; python_version >= \"3.10\"'\n",
    '"quoted key": 1\n\'single\': 2\nplain key: 3\n',
    'empty_map: {}\nempty_seq: []\n',
    '- 1\n- two\n- {a: b}\n',
    '---\na: 1\n',
    'just a scalar\n',
    '',
    '# only a comment\n',
    'esc: "a\\tb\\n\\u00e9 \\"q\\""\n',
    'a: "x\\" # inside" # outside\nb: \'it\'\'s # inside\' # outside\nc: "back\\\\" # outside\n',
    'path: /abs/x.whl\nwin: C:\\x\nurl2: http://h:80/p?q=1#frag\n',
    'a:\n  b:\n    c: [x, {y: [1, 2]}]\n',
]


@pytest.mark.parametrize('text', DOCS)
def test_agrees_with_pyyaml(text):
    assert compat_yaml.safe_load(text) == yaml.safe_load(text)


@pytest.mark.parametrize('path', REPO_YAMLS, ids=lambda p: p.name)
def test_repo_yamls(path):
    assert compat_yaml.safe_load(path.read_text()) == yaml.safe_load(path.read_text())
    assert compat_yaml.safe_load(path.open()) == yaml.safe_load(path.read_text())   # a stream too


@pytest.mark.parametrize('text', [
    'a: &x 1\nb: *x\n',
    'a: !!str 1\n',
    'a: |\n  text\n',
    'a: >\n  text\n',
    'a: first\n  continued\n',
    'a: 1\n---\nb: 2\n',
    '? complex\n: key\n',
    '\ta: 1\n',
    'a: 0x1F\n',
    'a: 0755\n',
    'a: .inf\n',
    'a: 1_000\n',
    'a: "unterminated\n',
    'a: [1, 2\n',
    'a: {x: 1\n',
    '%YAML 1.2\na: 1\n',
    'a: 1\n b: 2\n',                                                     # bad indentation
])
def test_refuses_what_it_cannot_read(text):
    with pytest.raises(compat_yaml.YAMLError):
        compat_yaml.safe_load(text)


DATA = [
    {'venvs': {'default': 'triton @ file:///cache/wheels/triton-3.4.0+git6b70e716-cp310-cp310-linux_x86_64.whl',
               'p': 'python:/opt/py/bin/python',
               'm': 'triton==3.9.0; python_version >= "3.10"',
               'pin': 'triton @ git+https://x/y@a/b#0123456789abcdef0123456789abcdef01234567'},
     'rules': [{'rmatches': {'arch': '^gfx110[0-3]$'}, 'venv': 'navi3x'},
               {'matches': {'arch': 'gfx1100'}, 'venv': 'x'}]},
    {'tricky': ['yes', 'no', 'null', '~', '1', '1.5', 'true', '', ' lead', 'trail ', 'a: b', 'a #b', '- x', '? y',
                '@at', '&a', '*a', '!t', '|', '>', 'k: v # c', 'ünï', 'tab\there'],
     'nums': [1, -2, 3.5], 'flags': [True, False, None], 'empty': {}, 'empty_list': []},
    [{'a': 1, 'b': [1, 2]}, [3, [4, 5]], 'x'],
    'scalar',
    {'k': {'nested': {'deep': [{'x': 1}]}}},
]


@pytest.mark.parametrize('data', DATA)
def test_dump_round_trips(data):
    text = compat_yaml.safe_dump(data)
    assert yaml.safe_load(text) == data                  # PyYAML reads what we wrote
    assert compat_yaml.safe_load(text) == data           # and so do we
    assert compat_yaml.safe_load(yaml.safe_dump(data, sort_keys=False)) == data   # we read what it wrote


def test_dump_multiline_string():
    data = {'k': 'multi\nline', 'l': ['a\n', '\n']}
    text = compat_yaml.safe_dump(data)
    assert yaml.safe_load(text) == data and compat_yaml.safe_load(text) == data


def test_dump_refuses_what_reads_back_as_another_type():
    for value in (float('inf'), float('-inf'), float('nan')):
        with pytest.raises(compat_yaml.YAMLError):
            compat_yaml.safe_dump({'x': value})


def test_dump_keeps_order_and_writes_streams(tmp_path):
    import io
    data = {'z': 1, 'a': 2}
    out = io.StringIO()
    compat_yaml.safe_dump(data, out, sort_keys=False)
    assert out.getvalue() == compat_yaml.safe_dump(data)
    assert list(yaml.safe_load(out.getvalue())) == ['z', 'a']
    with pytest.raises(compat_yaml.YAMLError):
        compat_yaml.safe_dump(data, sort_keys=True)
    with pytest.raises(compat_yaml.YAMLError):
        compat_yaml.safe_dump({'a': object()})
