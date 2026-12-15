# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The three venvs.* entry forms of the resolved altwheel config, as read by
aotriton.altwheel (CMake's reader) and RootGenerator (the generator's)."""

import re
import subprocess
import sys
import textwrap
import warnings
from argparse import Namespace
from pathlib import Path

import pytest

from aotriton import altwheel
from aotriton.utils import compat_packages
from aotriton.codegen.root import REL_PYTHON, RootGenerator

WHL = '/w/triton-3.4.0-cp313-cp313-linux_x86_64.whl'
GH = 'https://github.com/ROCm/triton'
SHA = '0123456789abcdef0123456789abcdef01234567'
MARKER = 'triton==3.9.0; python_version >= "3.10"'


@pytest.mark.parametrize('raw, mode, value', [
    (f'triton @ file://{WHL}', 'requirement', f'triton @ file://{WHL}'),
    ('python:/opt/venv/bin/python', 'python', '/opt/venv/bin/python'),
    ('triton>=3.9', 'requirement', 'triton>=3.9'),
    (MARKER, 'requirement', MARKER),
    ('triton @ https://h/triton-3.9.0-cp313-cp313-linux_x86_64.whl',
     'requirement',
     'triton @ https://h/triton-3.9.0-cp313-cp313-linux_x86_64.whl'),
    (f'triton @ git+{GH}@main#{SHA}', 'requirement', f'triton @ git+{GH}@main#{SHA}'),
])
def test_entry_forms(raw, mode, value):
    entry = altwheel.parse_entry('v', raw)
    assert (entry.mode, entry.value) == (mode, value)


@pytest.mark.parametrize('name, raw, message', [
    ('v', '/w/triton.tar.gz', 'PEP 508'),
    ('v', WHL, 'PEP 508'),                                          # a bare wheel path
    ('v', 'triton-3.4.0-cp313-cp313-linux_x86_64.whl', 'wheel file'),
    ('v', 'pep508:triton>=3.9', 'PEP 508'),                         # the old prefix
    ('v', 'python:bin/python', 'absolute'),
    ('v', 'pep508:/w/x.whl', 'PEP 508'),
    ('v', 'pep508:', 'PEP 508'),
    ('v', 'triton @ file:rel/x.whl', 'absolute'),
    ('v', ['a.whl'], 'expected a string'),
    ('a/b', WHL, 'name'),
])
def test_entry_errors(name, raw, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        altwheel.parse_entry(name, raw)


def _config(tmp_path, venvs):
    path = tmp_path / 'altwheel.yaml'
    path.write_text('venvs:\n' + ''.join(f"  {k}: '{v}'\n" for k, v in venvs.items()))
    return path


def _cli(*args):
    return subprocess.run([sys.executable, '-m', 'aotriton.altwheel', *map(str, args)],
                          capture_output=True,
                          text=True)


def test_cli(tmp_path):
    path = _config(tmp_path, {'default': f'triton @ file://{WHL}', 'm': MARKER})
    assert _cli(path).stdout == 'default;m'
    assert _cli(path, '--venv', 'm', '--field', 'mode').stdout == 'requirement'
    assert _cli(path, '--venv', 'm', '--field', 'value').stdout == MARKER
    assert _cli(path, '--venv', 'm').stdout == MARKER
    missing = _cli(path, '--venv', 'nope')
    assert missing.returncode != 0 and 'venvs.nope' in missing.stderr
    bad = _cli(_config(tmp_path, {'default': '/w/triton.tar.gz'}))
    assert bad.returncode != 0 and 'PEP 508' in bad.stderr


def _load(tmp_path, monkeypatch, venvs):
    monkeypatch.setenv('VIRTUAL_ENV', str(tmp_path / 'venv'))
    gen = object.__new__(RootGenerator)
    gen._args = Namespace(build_dir=tmp_path / 'build' / 'v3src')
    gen._load_altwheel_config({'venvs': venvs})
    return gen


def test_root_mapping(tmp_path, monkeypatch):
    gen = _load(tmp_path,
                monkeypatch,
                {'default': 'python:/opt/py/bin/python',
                 'w': f'triton @ file://{WHL}',
                 'p': 'triton>=3.9'})
    main = tmp_path / 'venv' / REL_PYTHON
    altvenvs = tmp_path / 'build' / 'altvenvs'
    assert gen._venvpython == {'default': Path('/opt/py/bin/python'),
                               'w': altvenvs / 'w' / REL_PYTHON,
                               'p': altvenvs / 'p' / REL_PYTHON}
    # flyc compiles need flydsl + aotriton: always the main venv.
    assert gen._main_python == main


def test_root_default_falls_back_to_main_venv(tmp_path, monkeypatch):
    gen = _load(tmp_path, monkeypatch, {'w': f'triton @ file://{WHL}'})
    assert gen._venvpython['default'] == gen._main_python == tmp_path / 'venv' / REL_PYTHON


def test_root_accepts_bare_requirement(tmp_path, monkeypatch):
    gen = _load(tmp_path, monkeypatch, {'default': 'triton==3.9.0'})
    assert gen._venvpython['default'] == tmp_path / 'build' / 'altvenvs' / 'default' / REL_PYTHON


def test_root_rejects_bare_non_requirement(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='PEP 508'):
        _load(tmp_path, monkeypatch, {'default': '/w/triton.tar.gz'})


# --- PEP 508 requirements: parse_requirement / parse_git_requirement / CLI ---
# Every case runs with `packaging` and with utils/compat_packages.py, the stand-in
# for hosts without python3-packaging.

SHA2 = 'fedcba9876543210fedcba9876543210fedcba98'


@pytest.fixture(params=['packaging', 'fallback'])
def parser_mode(request, monkeypatch):
    if request.param == 'fallback':
        monkeypatch.setattr(altwheel, 'Requirement', compat_packages.Requirement)
        monkeypatch.setattr(altwheel, 'InvalidRequirement', compat_packages.InvalidRequirement)
    elif not altwheel.Requirement.__module__.startswith('packaging'):
        pytest.skip('packaging is not installed')
    return request.param


# (text, origin, ref, sha) for every valid git requirement
GIT_VALID = [
    (f'triton @ git+{GH}@aotriton-hyperjump', GH, 'aotriton-hyperjump', None),
    (f'triton @ git+{GH}@aotriton-hyperjump#{SHA}', GH, 'aotriton-hyperjump', SHA),
    (f'triton @ git+{GH}@{SHA}', GH, SHA, SHA),
    (f'triton @ git+{GH}@{SHA}#{SHA.upper()}', GH, SHA, SHA),
    (f'flydsl @ git+https://github.com/ROCm/FlyDSL@v0.4.2', 'https://github.com/ROCm/FlyDSL', 'v0.4.2', None),
    (f'llvm @ git+https://github.com/ROCm/llvm-project@aotriton/0.16b/dev#{SHA}',
     'https://github.com/ROCm/llvm-project', 'aotriton/0.16b/dev', SHA),
    (f'triton @ git+ssh://git@github.com/ROCm/triton@main', 'ssh://git@github.com/ROCm/triton', 'main', None),
    (f'triton @ git+file:///srv/mirror/triton@v3.9.0', 'file:///srv/mirror/triton', 'v3.9.0', None),
    (f'triton @ git+{GH}@main ; python_version >= "3.10"', GH, 'main', None),
]

GIT_INVALID = [
    ('triton @ git+git@github.com:ROCm/triton@main', 'scp-style'),
    (f'triton @ git+{GH}', 'no ref'),
    ('triton @ git+ssh://git@github.com/ROCm/triton', 'no ref'),
    (f'triton @ git+{GH}@', 'empty ref'),
    (f'triton @ git+{GH}@main#abc123', '40-digit'),
    (f'triton @ git+{GH}@{SHA}#{SHA2}', 'different'),
    (f'git+{GH}@main', 'invalid PEP 508'),
    ('triton==3.9.0', 'not a git requirement'),
    ('triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl', 'not a git requirement'),
]


@pytest.mark.parametrize('text, origin, ref, sha', GIT_VALID)
def test_git_requirement(parser_mode, text, origin, ref, sha):
    req = altwheel.parse_git_requirement(text)
    assert (req.origin, req.ref, req.sha) == (origin, ref, sha)
    assert req.name == text.split()[0]


@pytest.mark.parametrize('text, message', GIT_INVALID)
def test_git_requirement_errors(parser_mode, text, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        altwheel.parse_git_requirement(text)


# (text, name, url, specifier, marker)
REQ_VALID = [
    ('triton', 'triton', None, None, None),
    ('triton==3.9.0', 'triton', None, '==3.9.0', None),
    ('triton >= 3.9', 'triton', None, '>=3.9', None),
    ('triton==3.9.0; python_version >= "3.10"', 'triton', None, '==3.9.0', 'python_version >= "3.10"'),
    ('torch[device-gfx942]==2.12.0+rocm7.14.1', 'torch', None, '==2.12.0+rocm7.14.1', None),
    ('triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl',
     'triton', 'file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl', None, None),
    ('triton @ https://h/t.whl ; python_version >= "3.10"', 'triton', 'https://h/t.whl', None,
     'python_version >= "3.10"'),
]


@pytest.mark.parametrize('text, name, url, specifier, marker', REQ_VALID)
def test_requirement(parser_mode, text, name, url, specifier, marker):
    req = altwheel.parse_requirement(text)
    assert (req.name, req.url) == (name, url)
    if url is not None or parser_mode == 'packaging':
        assert req.marker == marker
    if parser_mode == 'packaging':
        assert req.specifier == specifier


@pytest.mark.parametrize('text', ['', '   ', '/w/x.whl', '==3.9', 'triton @',
                                  'tri ton', 'triton 3.9'])
def test_requirement_errors(parser_mode, text):
    with pytest.raises(ValueError, match='PEP 508'):
        altwheel.parse_requirement(text)


def test_fallback_leaves_index_specifier_to_pip(monkeypatch, capsys):
    monkeypatch.setattr(compat_packages, '_warned', False)
    compat_packages.Requirement('triton')
    assert capsys.readouterr().err == ''    # nothing left unchecked
    compat_packages.Requirement('triton>=3.9; python_version >= "3.10"')
    assert 'left for pip' in capsys.readouterr().err
    compat_packages.Requirement('triton>=3.9')
    assert capsys.readouterr().err == ''    # once per process


_NO_PACKAGES = (
    "import sys, runpy; "
    "[sys.modules.__setitem__(m, None) for m in ('yaml', 'packaging', 'packaging.requirements')]; "
    "sys.path.insert(0, sys.argv[1]); "                 # what running the file does: its directory first
    "path = sys.argv[2]; sys.argv = sys.argv[2:]; "
    "runpy.run_path(path, run_name='__main__')")


def _script(*args, no_packages=False):
    """The CLI the way a build host runs it: a plain file, no aotriton importable; with
    no_packages, on a host that has neither packaging nor PyYAML."""
    import os
    path = Path(altwheel.__file__)
    cmd = ([sys.executable, '-c', _NO_PACKAGES, str(path.parent), str(path)] if no_packages
           else [sys.executable, str(path)])
    return subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, cwd='/',
                          env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})


@pytest.mark.parametrize('no_packages', [False, True], ids=['packages', 'no_packages'])
def test_requirement_cli(no_packages):
    req = f'triton @ git+{GH}@aotriton-hyperjump#{SHA}'
    kw = dict(no_packages=no_packages)
    for field, expected in [('name', 'triton'), ('origin', GH), ('ref', 'aotriton-hyperjump'),
                            ('sha', SHA), ('url', f'git+{GH}@aotriton-hyperjump#{SHA}')]:
        out = _script('--requirement', req, '--field', field, **kw)
        assert (out.returncode, out.stdout) == (0, expected), (field, out.stderr)
    assert _script('--requirement', req, '--is_git', **kw).returncode == 0
    assert _script('--requirement', 'triton==3.9.0', '--is_git', **kw).returncode == 1
    assert _script('--requirement', 'triton==3.9.0', **kw).returncode == 0
    # no sha: empty output, not an error
    assert _script('--requirement', f'triton @ git+{GH}@main', '--field', 'sha', **kw).stdout == ''
    bad = _script('--requirement', 'git@github.com:o/r@main', '--field', 'ref', **kw)
    assert bad.returncode != 0 and 'not a git requirement' in bad.stderr
    bad = _script('--requirement', '/w/x.whl', **kw)
    assert bad.returncode != 0 and 'PEP 508' in bad.stderr


@pytest.mark.parametrize('no_packages', [False, True], ids=['packages', 'no_packages'])
def test_script_reads_config(tmp_path, no_packages):
    path = _config(tmp_path, {'default': f'triton @ file://{WHL}'})
    out = _script(path, '--venv', 'default', no_packages=no_packages)
    assert (out.returncode, out.stdout) == (0, f'triton @ file://{WHL}'), out.stderr


# --- the source format (.ci/AltWheelExample.yaml) ---

def _source(raw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = altwheel.parse_source_entry(raw)
    return e.commit, e.origin, e.pat_environ, e.requirement


@pytest.mark.parametrize('raw, expected', [
    (f'triton @ git+{GH}@main#{SHA}', (SHA, GH, '', '')),
    (f'triton @ git+{GH}@{SHA}', (SHA, GH, '', '')),
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': 'GITHUB_TOKEN'}, (SHA, GH, 'GITHUB_TOKEN', '')),
    ('triton==3.9.0', ('', '', '', 'triton==3.9.0')),
    ({'pep508': 'triton==3.9.0'}, ('', '', '', 'triton==3.9.0')),
    ('triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl',
     ('', '', '', 'triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl')),
])
def test_source_entry(raw, expected):
    assert _source(raw) == expected


@pytest.mark.parametrize('raw, message', [
    (f'triton @ git+{GH}@main', 'does not pin a commit'),
    ({'pep508': 'triton==3.9.0', 'pat_environ': 'T'}, 'only applies to a git+'),
    ({'pep508': 'triton==3.9.0', 'typo': 1}, 'expected the keys'),
    ({'origin': GH}, 'expected the keys'),
    ({'hash': SHA, 'origin': GH}, 'expected the keys'),            # the old map
    (SHA, 'bare commit hash'),                                      # the old string
    ({'pep508': '/w/x.whl'}, 'PEP 508'),
    (['a'], 'expected a requirement string or a map'),
    (None, 'empty'),
])
def test_source_entry_errors(raw, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        altwheel.parse_source_entry(raw)


# --- CLI edge cases of the source-format commands ---

def _src(tmp_path, text):
    path = tmp_path / 'src.yaml'
    path.write_text(textwrap.dedent(text))
    return path


def test_failed_resolve_keeps_the_yaml(tmp_path):
    text = f'venvs:\n  default: "triton @ git+{GH}@main#{SHA}"\n'
    path = _src(tmp_path, text)
    r = _script('--resolve', path, '--wheel_dir', tmp_path, '--container_wheel_dir', '/c', '--python', '3.12')
    assert r.returncode != 0 and 'no wheel found' in r.stderr
    assert path.read_text() == textwrap.dedent(text)            # not emptied by the failure


def test_failed_make_effective_writes_nothing(tmp_path):
    out = tmp_path / 'eff.yaml'
    r = _script('--make_effective', '--out', out, '--source', _src(tmp_path, 'venvs:\n  x: ""\n'), '--fallback', 'triton==3.9.0')
    assert r.returncode != 0 and not out.exists()


@pytest.mark.parametrize('text, message', [
    ('venvs:\n  default: triton==3.9.0\n  gfx950:\n', 'empty'),            # not a `pip wheel ''` job
    ('venvs:\n  default: triton==3.9.0\n  1: triton==3.9.0\n', 'must match'),
    ('- a\n- b\n', 'mapping at the top level'),
    ('venvs: [a]\n', 'venvs must be a mapping'),
])
def test_source_yaml_errors(tmp_path, text, message):
    out = tmp_path / 'eff.yaml'
    r = _script('--make_effective', '--out', out, '--source', _src(tmp_path, text), '--fallback', 'triton==3.9.0')
    assert r.returncode != 0 and message in r.stderr and 'Traceback' not in r.stderr, r.stderr


def test_python_entry_tolerates_whitespace():
    assert altwheel.parse_entry('v', ' python:/opt/py/bin/python ').value == '/opt/py/bin/python'
