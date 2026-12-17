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


def test_venvs_command(tmp_path):
    path = _config(tmp_path, {'default': f'triton @ file://{WHL}', 'm': MARKER, 'p': 'python:/opt/py/bin/python'})
    assert _cli('venvs', path).stdout == (f'default\trequirement\ttriton @ file://{WHL}\n'
                                          f'm\trequirement\t{MARKER}\n'
                                          'p\tpython\t/opt/py/bin/python\n')
    bad = _cli('venvs', _config(tmp_path, {'default': '/w/triton.tar.gz'}))
    assert bad.returncode != 0 and 'PEP 508' in bad.stderr


def test_venvs_cmake_include(tmp_path):
    """What CMakeLists.txt includes: names, and per venv mode and value, with a ';' intact."""
    path = _config(tmp_path, {'default': f'triton @ file://{WHL}', 'a.b-c': MARKER, 'p': 'python:/opt/py/bin/python'})
    out = tmp_path / 'venvs.cmake'
    assert _cli('venvs', path, '--cmake', out).returncode == 0
    script = tmp_path / 'check.cmake'
    script.write_text(f'include({out})\n'
                      'message("names=${ALT_VENV_NAMES}")\n'
                      'foreach(n IN LISTS ALT_VENV_NAMES)\n'
                      '  message("${n}|${ALT_VENV_${n}_MODE}|${ALT_VENV_${n}_VALUE}")\n'
                      'endforeach()\n')
    r = subprocess.run(['cmake', '-P', str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = r.stderr.splitlines()
    assert lines[0] == 'names=default;a.b-c;p'
    assert f'a.b-c|requirement|{MARKER}' in lines and 'p|python|/opt/py/bin/python' in lines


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


# (text, name, url): what altwheel reads of a requirement
REQ_VALID = [
    ('triton', 'triton', None),
    ('triton==3.9.0', 'triton', None),
    ('triton >= 3.9', 'triton', None),
    ('triton==3.9.0; python_version >= "3.10"', 'triton', None),
    ('torch[device-gfx942]==2.12.0+rocm7.14.1', 'torch', None),
    ('triton @ file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl',
     'triton', 'file:///w/triton-3.9.0-cp313-cp313-linux_x86_64.whl'),
    ('triton @ https://h/t.whl ; python_version >= "3.10"', 'triton', 'https://h/t.whl'),
]


@pytest.mark.parametrize('text, name, url', REQ_VALID)
def test_requirement(parser_mode, text, name, url):
    req = altwheel.parse_requirement(text)
    assert (req.name, req.url) == (name, url)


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
    path = Path(__file__).resolve().parents[1] / 'altwheel.py'      # the checkout's file, as a host runs it
    cmd = ([sys.executable, '-c', _NO_PACKAGES, str(path.parent), str(path)] if no_packages
           else [sys.executable, str(path)])
    return subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, cwd='/',
                          env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})


@pytest.mark.parametrize('no_packages', [False, True], ids=['packages', 'no_packages'])
def test_pin_command(tmp_path, no_packages):
    req = f'triton @ git+{GH}@aotriton-hyperjump#{SHA}'
    kw = dict(no_packages=no_packages)
    out = _script('pin', req, '--field', 'origin', '--field', 'ref', '--field', 'sha', '--field', 'commit', **kw)
    assert (out.returncode, out.stdout) == (0, f'{GH}\naotriton-hyperjump\n{SHA}\n{SHA}\n'), out.stderr
    assert _script('pin', req, '--field', 'requirement', **kw).stdout == req + '\n'
    # `pip` ignores the #sha1 fragment, so the requirement for it carries the commit as its ref
    assert _script('pin', req, '--field', 'pip', **kw).stdout == f'triton @ git+{GH}@{SHA}\n'
    assert _script('pin', 'triton==3.9.0', '--field', 'pip', **kw).stdout == 'triton==3.9.0\n'
    # only the URL's revision changes: extras and the marker stay
    marked = f'triton[extra] @ git+{GH}@aotriton-hyperjump#{SHA} ; python_version >= "3.10"'
    assert _script('pin', marked, '--field', 'pip', **kw).stdout == \
        f'triton[extra] @ git+{GH}@{SHA} ; python_version >= "3.10"\n'
    assert _script('pin', req, '--is_git', **kw).returncode == 0
    assert _script('pin', 'triton==3.9.0', '--is_git', **kw).returncode == 1
    assert _script('pin', 'triton==3.9.0', **kw).returncode == 0                   # validates only
    # no sha: an empty line, and commit falls back to the ref
    out = _script('pin', f'triton @ git+{GH}@main', '--field', 'sha', '--field', 'commit', **kw)
    assert out.stdout == '\nmain\n'
    bad = _script('pin', 'git@github.com:o/r@main', '--field', 'ref', **kw)
    assert bad.returncode != 0 and 'not a git requirement' in bad.stderr
    bad = _script('pin', '/w/x.whl', **kw)
    assert bad.returncode != 0 and 'PEP 508' in bad.stderr
    assert _script('pin', **kw).returncode != 0                                     # neither requirement nor --file


@pytest.mark.parametrize('text, ok', [
    (f'# comment\n\ntriton @ git+{GH}@main#{SHA}\n', True),
    ('# only a comment\n', False),
    ('triton==3.9.0\nflydsl==1\n', False),                                         # two requirements
])
def test_pin_file(tmp_path, text, ok):
    path = tmp_path / 'pin.txt'
    path.write_text(text)
    out = _script('pin', '--file', path, '--field', 'commit')
    assert (out.returncode == 0) == ok and (not ok or out.stdout == SHA + '\n'), out.stderr
    assert ok or 'exactly one requirement' in out.stderr


@pytest.mark.parametrize('no_packages', [False, True], ids=['packages', 'no_packages'])
def test_venvs_reads_a_config_as_a_plain_file(tmp_path, no_packages):
    path = _config(tmp_path, {'default': f'triton @ file://{WHL}'})
    out = _script('venvs', path, no_packages=no_packages)
    assert (out.returncode, out.stdout) == (0, f'default\trequirement\ttriton @ file://{WHL}\n'), out.stderr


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
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': True}, 'name of an environment variable'),
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': 7}, 'name of an environment variable'),
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': ''}, 'name of an environment variable'),
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': 'MY PAT'}, 'name of an environment variable'),
    ({'pep508': f'triton @ git+{GH}@main#{SHA}', 'pat_environ': 'A-B'}, 'name of an environment variable'),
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


def _pinfile(tmp_path):
    path = tmp_path / 'triton.txt'
    path.write_text('triton==3.9.0\n')
    return path


def test_failed_resolve_keeps_the_yaml(tmp_path):
    text = f'venvs:\n  default: "triton @ git+{GH}@main#{SHA}"\n'
    path = _src(tmp_path, text)
    out = tmp_path / 'resolved.yaml'
    r = _script('resolve', path, '--out', out, '--wheel_dir', tmp_path, '--container_wheel_dir', '/c', '--python', '3.12')
    assert r.returncode != 0 and 'no wheel found' in r.stderr
    assert path.read_text() == textwrap.dedent(text) and not out.exists()   # nothing written


def test_failed_make_effective_writes_nothing(tmp_path):
    out = tmp_path / 'eff.yaml'
    r = _script('effective', '--out', out, '--source', _src(tmp_path, 'venvs:\n  x: ""\n'), '--fallback_file', _pinfile(tmp_path))
    assert r.returncode != 0 and not out.exists()


@pytest.mark.parametrize('text, message', [
    ('venvs:\n  default: triton==3.9.0\n  gfx950:\n', 'empty'),            # not a `pip wheel ''` job
    ('venvs:\n  default: triton==3.9.0\n  1: triton==3.9.0\n', 'must match'),
    ('- a\n- b\n', 'mapping at the top level'),
    ('venvs: [a]\n', 'venvs must be a mapping'),
])
def test_source_yaml_errors(tmp_path, text, message):
    out = tmp_path / 'eff.yaml'
    r = _script('effective', '--out', out, '--source', _src(tmp_path, text), '--fallback_file', _pinfile(tmp_path))
    assert r.returncode != 0 and message in r.stderr and 'Traceback' not in r.stderr, r.stderr


def test_python_entry_tolerates_whitespace():
    assert altwheel.parse_entry('v', ' python:/opt/py/bin/python ').value == '/opt/py/bin/python'


@pytest.mark.parametrize('no_packages', [False, True], ids=['packages', 'no_packages'])
def test_outputs_are_not_rewritten_when_unchanged(tmp_path, no_packages):
    """The venvs include and the effective/resolved yamls are CMake inputs: same content, same mtime."""
    import os
    config = _config(tmp_path, {'default': f'triton @ file://{WHL}'})
    outs = {'venvs.cmake': ['venvs', config, '--cmake', tmp_path / 'venvs.cmake'],
            'eff.yaml': ['effective', '--out', tmp_path / 'eff.yaml', '--source', config,
                         '--fallback_file', _pinfile(tmp_path)]}
    for name, args in outs.items():
        out = tmp_path / name
        assert _script(*args, no_packages=no_packages).returncode == 0
        os.utime(out, ns=(10**9, 10**9))                       # an old mtime a rewrite would replace
        assert _script(*args, no_packages=no_packages).returncode == 0
        assert out.stat().st_mtime_ns == 10**9, name           # untouched
    config.write_text(config.read_text() + "  other: 'triton==3.9.0'\n")
    assert _script(*outs['venvs.cmake'], no_packages=no_packages).returncode == 0
    assert 'other' in (tmp_path / 'venvs.cmake').read_text()    # a real change is written


def test_a_bad_pat_environ_is_an_error_not_a_traceback(tmp_path):
    src = _src(tmp_path, f"""\
        venvs:
          default:
            pep508: "triton @ git+{GH}@main#{SHA}"
            pat_environ: true
        """)
    for args in (['effective', '--out', tmp_path / 'e.yaml', '--source', src, '--fallback_file', _pinfile(tmp_path)],
                 ['plan', src, '--wheel_dir', tmp_path, '--python', '3.12']):
        r = _script(*args)
        assert r.returncode != 0 and 'environment variable' in r.stderr and 'Traceback' not in r.stderr, r.stderr
