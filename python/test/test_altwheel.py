# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The three venvs.* entry forms of the resolved altwheel config, as read by
aotriton.altwheel (CMake's reader) and RootGenerator (the generator's)."""

import re
import subprocess
import sys
import warnings
from argparse import Namespace
from pathlib import Path

import pytest

from aotriton import altwheel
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


@pytest.mark.parametrize('raw, value', [
    (WHL, WHL),
    ('rel/triton-3.4.0-cp313-cp313-linux_x86_64.whl', 'rel/triton-3.4.0-cp313-cp313-linux_x86_64.whl'),
    ('triton-3.4.0-cp313-cp313-linux_x86_64.whl', 'triton-3.4.0-cp313-cp313-linux_x86_64.whl'),
    ('pep508:triton>=3.9', 'triton>=3.9'),
    (f'pep508:{MARKER}', MARKER),
])
def test_entry_deprecated_forms(raw, value):
    with pytest.warns(DeprecationWarning, match='deprecated'):
        entry = altwheel.parse_entry('v', raw)
    assert (entry.mode, entry.value) == ('requirement', value)


@pytest.mark.parametrize('name, raw, message', [
    ('v', '/w/triton.tar.gz', 'PEP 508'),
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
# Every case runs with `packaging` and with the stdlib fallback
# (ALTWHEEL_FORCE_FALLBACK=1, used by hosts without python3-packaging).

SHA2 = 'fedcba9876543210fedcba9876543210fedcba98'


@pytest.fixture(params=['packaging', 'fallback'])
def parser_mode(request, monkeypatch):
    if request.param == 'fallback':
        monkeypatch.setenv('ALTWHEEL_FORCE_FALLBACK', '1')
    else:
        if altwheel.Requirement is None:
            pytest.skip('packaging is not installed')
        monkeypatch.delenv('ALTWHEEL_FORCE_FALLBACK', raising=False)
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
    monkeypatch.setenv('ALTWHEEL_FORCE_FALLBACK', '1')
    monkeypatch.setattr(altwheel, '_warned_loose', False)
    req = altwheel.parse_requirement('triton>=3.9; python_version >= "3.10"')
    assert not req.checked
    assert 'left for pip' in capsys.readouterr().err
    altwheel.parse_requirement('triton>=3.9')
    assert capsys.readouterr().err == ''   # once per process
    assert altwheel.parse_requirement('triton').checked


def _script(*args, env=None):
    """The CLI the way a build host runs it: a file, no aotriton importable."""
    import os
    path = Path(altwheel.__file__)
    return subprocess.run([sys.executable, '-I', str(path), *map(str, args)],
                          capture_output=True,
                          text=True,
                          cwd='/',
                          env={**os.environ, **(env or {})})


@pytest.mark.parametrize('env', [{}, {'ALTWHEEL_FORCE_FALLBACK': '1'}], ids=['packaging', 'fallback'])
def test_requirement_cli(env):
    req = f'triton @ git+{GH}@aotriton-hyperjump#{SHA}'
    for field, expected in [('name', 'triton'), ('origin', GH), ('ref', 'aotriton-hyperjump'),
                            ('sha', SHA), ('url', f'git+{GH}@aotriton-hyperjump#{SHA}')]:
        out = _script('--requirement', req, '--field', field, env=env)
        assert (out.returncode, out.stdout) == (0, expected), field
    assert _script('--requirement', req, '--is_git', env=env).returncode == 0
    assert _script('--requirement', 'triton==3.9.0', '--is_git', env=env).returncode == 1
    assert _script('--requirement', 'triton==3.9.0', env=env).returncode == 0
    # no sha: empty output, not an error
    assert _script('--requirement', f'triton @ git+{GH}@main', '--field', 'sha', env=env).stdout == ''
    bad = _script('--requirement', 'git@github.com:o/r@main', '--field', 'ref', env=env)
    assert bad.returncode != 0 and 'not a git requirement' in bad.stderr
    bad = _script('--requirement', '/w/x.whl', env=env)
    assert bad.returncode != 0 and 'PEP 508' in bad.stderr


def test_script_reads_config_without_yaml_import_at_load(tmp_path):
    path = _config(tmp_path, {'default': WHL})
    out = _script(path, '--venv', 'default')
    assert (out.returncode, out.stdout) == (0, WHL)


# --- the source format (.ci/AltWheelExample.yaml) ---

def _source(raw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = altwheel.parse_source_entry(raw)
    return e.commit, e.origin, e.pat_environ, e.requirement


@pytest.mark.parametrize('raw, expected', [
    (None, ('', '', '', '')),
    (f'triton @ git+{GH}@main#{SHA}', (SHA, GH, '', '')),
    (f'triton @ git+{GH}@{SHA}', (SHA, GH, '', '')),
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': 'GITHUB_TOKEN'}, (SHA, GH, 'GITHUB_TOKEN', '')),
    ('triton==3.9.0', ('', '', '', 'triton==3.9.0')),
    ({'pep508': 'triton==3.9.0'}, ('', '', '', 'triton==3.9.0')),
    ('triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl',
     ('', '', '', 'triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl')),
    # deprecated spellings
    (SHA, (SHA, '', '', '')),
    ({'hash': SHA, 'origin': GH, 'pat_environ': 'T'}, (SHA, GH, 'T', '')),
])
def test_source_entry(raw, expected):
    assert _source(raw) == expected


@pytest.mark.parametrize('raw, message', [
    (f'triton @ git+{GH}@main', 'does not pin a commit'),
    ({'pep508': 'triton==3.9.0', 'pat_environ': 'T'}, 'only applies to a git+'),
    ({'pep508': 'triton==3.9.0', 'hash': SHA}, 'cannot be combined'),
    ({'pep508': 'triton==3.9.0', 'typo': 1}, 'unknown key'),
    ({'origin': GH}, 'expected "pep508"'),
    ({'pep508': '/w/x.whl'}, 'PEP 508'),
    (['a'], 'expected a requirement string or a map'),
])
def test_source_entry_errors(raw, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        altwheel.parse_source_entry(raw)


def test_source_entry_deprecations():
    for raw in (SHA, {'hash': SHA, 'origin': GH}):
        with pytest.warns(DeprecationWarning, match='deprecated'):
            altwheel.parse_source_entry(raw)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        altwheel.parse_source_entry(f'triton @ git+{GH}@main#{SHA}')


def test_source_entry_cli():
    import json
    entry = json.dumps({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': 'T'})
    for field, expected in [('commit', SHA), ('origin', GH), ('pat_environ', 'T'), ('requirement', '')]:
        out = _script('--source_entry', entry, '--field', field)
        assert (out.returncode, out.stdout) == (0, expected), field
    assert _script('--source_entry', 'null', '--field', 'commit').stdout == ''
    bad = _script('--source_entry', json.dumps(f'triton @ git+{GH}@main'), '--field', 'commit')
    assert bad.returncode != 0 and 'does not pin a commit' in bad.stderr
    assert _script('--source_entry', 'not json', '--field', 'commit').returncode != 0
    assert 'deprecated' not in _script('--source_entry', json.dumps(SHA), '--field', 'commit').stderr
    assert 'deprecated' in _script('--source_entry', json.dumps(SHA), '--field', 'commit', '--warn').stderr
