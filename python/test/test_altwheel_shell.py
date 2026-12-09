# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The shell half of the altwheel source format: .ci/common-altwheel.sh and
.ci/resolve-triton-hashes.sh.

The scripts use mikefarah's yq, which a unit-test machine may not have, so a
tiny stand-in implementing exactly the expressions they use is put on PATH.
The parsing itself is python/altwheel.py, run the way a build host runs it
(a plain file, python3 -I)."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from aotriton import altwheel

ROOT = Path(altwheel.__file__).resolve().parent.parent
CI = ROOT / '.ci'
SHA = '0123456789abcdef0123456789abcdef01234567'
SHA2 = '4280ed1150881bab98c4ecb3e5becb1b3c70fabe'
GH = 'https://github.com/ROCm/triton'

pytestmark = pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')

YQ = '''#!{python}
"""yq stand-in: -o=json -I=0 <path> <file>; -r '.venvs | keys | .[]' <file>; -i <assignments> <file>."""
import json, sys, yaml
args = sys.argv[1:]
inplace = '-i' in args
args = [a for a in args if a not in ('-i', '-r', '-o=json', '-I=0')]
expr, path = args
doc = yaml.safe_load(open(path)) or {{}}
if inplace:
    for part in expr.split(' | '):
        lhs, rhs = part.split(' = ', 1)
        key = lhs[len('.venvs.'):]
        doc['venvs'][key] = json.loads(rhs)
    yaml.safe_dump(doc, open(path, 'w'))
elif expr == '.venvs | keys | .[]':
    print('\\n'.join(sorted(doc['venvs'])))
else:
    node = doc
    for k in expr.lstrip('.').split('.'):
        node = None if node is None else node.get(k)
    print(json.dumps(node, separators=(',', ':')))
'''


@pytest.fixture
def sh(tmp_path):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    yq = bindir / 'yq'
    yq.write_text(YQ.format(python=sys.executable))
    yq.chmod(0o755)
    env = {**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}'}
    env.pop('ALTWHEEL_FORCE_FALLBACK', None)

    def run(script, **extra):
        return subprocess.run(['bash', '-c', f'set -e; . {CI}/common-altwheel.sh; {script}'],
                              capture_output=True, text=True, env={**env, **extra}, cwd=tmp_path)
    run.env = env
    return run


def _yaml(tmp_path, venvs, name='src.yaml'):
    path = tmp_path / name
    path.write_text(yaml.safe_dump({'venvs': venvs}))
    return path


ENTRIES = {
    'git': f'triton @ git+{GH}@aotriton-hyperjump#{SHA}',
    'bysha': f'triton @ git+https://example.org/t@{SHA2}',
    'fork': {'pep508': f'triton @ git+https://example.org/p@main#{SHA}', 'pat_environ': 'MY_PAT'},
    'index': 'triton==3.9.0',
    'indexmap': {'pep508': 'triton>=3.9; python_version >= "3.10"'},
    'oldhash': SHA2,
    'oldmap': {'hash': SHA, 'origin': 'https://example.org/old', 'pat_environ': 'OLD_PAT'},
}


@pytest.mark.parametrize('key, commit, origin, pat, requirement', [
    ('git', SHA, GH, '', ''),
    ('bysha', SHA2, 'https://example.org/t', '', ''),
    ('fork', SHA, 'https://example.org/p', 'MY_PAT', ''),
    ('index', '', '', '', 'triton==3.9.0'),
    ('indexmap', '', '', '', 'triton>=3.9; python_version >= "3.10"'),
    ('oldhash', SHA2, '', '', ''),
    ('oldmap', SHA, 'https://example.org/old', 'OLD_PAT', ''),
])
@pytest.mark.parametrize('fallback', [False, True], ids=['packaging', 'fallback'])
def test_helpers(sh, tmp_path, key, commit, origin, pat, requirement, fallback):
    src = _yaml(tmp_path, ENTRIES)
    extra = {'ALTWHEEL_FORCE_FALLBACK': '1'} if fallback else {}
    for helper, expected in [('hash', commit), ('origin', origin), ('pat_environ', pat), ('pep508', requirement)]:
        out = sh(f'altwheel_venv_{helper} {src} .venvs.{key}', **extra)
        assert (out.returncode, out.stdout.strip()) == (0, expected), (helper, out.stderr)


def test_absent_entry_is_empty(sh, tmp_path):
    src = _yaml(tmp_path, {'x': ENTRIES['git']})
    assert sh(f'altwheel_venv_hash {src} .venvs.default').stdout.strip() == ''


def test_check_source(sh, tmp_path):
    ok = sh(f'altwheel_check_source {_yaml(tmp_path, ENTRIES)}')
    assert ok.returncode == 0
    assert 'deprecated' in ok.stderr           # oldhash / oldmap
    bad = sh(f'altwheel_check_source {_yaml(tmp_path, {"b": f"triton @ git+{GH}@main"}, "bad.yaml")}')
    assert bad.returncode != 0
    assert 'does not pin a commit' in bad.stderr and 'venvs.b' in bad.stderr


def _wheel(d, name):
    (d / name).write_text('')
    return name


def test_resolve_config(sh, tmp_path):
    wheels = tmp_path / 'wheels'
    wheels.mkdir()
    pyver = '3.12'
    default_whl = _wheel(wheels, f'triton-3.4.0+git{SHA[:8]}-cp312-cp312-linux_x86_64.whl')
    fork_whl = _wheel(wheels, f'triton-3.4.0+git{SHA2[:8]}-cp312-cp312-linux_x86_64.whl')
    _wheel(wheels, f'triton-3.4.0+git{SHA2[:8]}-cp311-cp311-linux_x86_64.whl')   # wrong ABI, never picked
    idx_whl = _wheel(wheels, 'triton-3.9.0-cp312-cp312-linux_x86_64.whl')
    src = _yaml(tmp_path, {'default': ENTRIES['git'], 'fork': ENTRIES['bysha'], 'idx': 'triton==3.9.0'})
    # the cache index a `pip wheel` fetch leaves
    index = sh(f'altwheel_pep508_index {wheels} triton==3.9.0 {pyver}').stdout.strip()
    Path(index).write_text(idx_whl + '\n')
    out = sh(f'altwheel_resolve_config {src} {wheels} /cache/wheels {SHA} {pyver}')
    assert out.returncode == 0, out.stderr
    resolved = yaml.safe_load(src.read_text())['venvs']
    assert resolved == {'default': f'triton @ file:///cache/wheels/{default_whl}',
                        'fork': f'triton @ file:///cache/wheels/{fork_whl}',
                        'idx': f'triton @ file:///cache/wheels/{idx_whl}'}
    # and the CMake/codegen reader accepts exactly that
    entries = altwheel.parse_venvs({'venvs': resolved})
    assert {k: v.mode for k, v in entries.items()} == dict.fromkeys(resolved, 'requirement')


def test_resolve_config_needs_absolute_dir(sh, tmp_path):
    src = _yaml(tmp_path, {'default': ENTRIES['git']})
    out = sh(f'altwheel_resolve_config {src} {tmp_path} relative/dir {SHA} 3.12')
    assert out.returncode != 0 and 'must be absolute' in out.stderr


def test_resolve_config_missing_wheel(sh, tmp_path):
    src = _yaml(tmp_path, {'default': ENTRIES['git']})
    out = sh(f'altwheel_resolve_config {src} {tmp_path} /cache/wheels {SHA} 3.12')
    assert out.returncode != 0 and 'no built wheel' in out.stderr


def _resolve_hashes(sh, src):
    return subprocess.run(['bash', str(CI / 'resolve-triton-hashes.sh'), str(ROOT), str(src)],
                          capture_output=True, text=True, env=sh.env)


def test_resolve_triton_hashes(sh, tmp_path):
    src = _yaml(tmp_path, {'default': ENTRIES['git'], 'fork': ENTRIES['fork'], 'idx': ENTRIES['index'],
                           'old': ENTRIES['oldhash']})
    out = _resolve_hashes(sh, src)
    assert out.returncode == 0, out.stderr
    # default first, then the other commits in key order; the index requirement contributes none
    assert out.stdout.split() == [SHA, SHA, SHA2]


def test_resolve_triton_hashes_rejects_index_default(sh, tmp_path):
    out = _resolve_hashes(sh, _yaml(tmp_path, {'default': ENTRIES['index']}))
    assert out.returncode != 0 and 'must be a git+' in out.stderr


def test_resolve_triton_hashes_rejects_unpinned(sh, tmp_path):
    out = _resolve_hashes(sh, _yaml(tmp_path, {'default': f'triton @ git+{GH}@main'}))
    assert out.returncode != 0 and 'does not pin a commit' in out.stderr


# --- third_party/triton.txt, the default Triton ---

def _tree(tmp_path, pin):
    src = tmp_path / 'tree'
    (src / 'third_party').mkdir(parents=True, exist_ok=True)
    (src / 'third_party' / 'triton.txt').write_text(pin)
    return src


def _hashes_of(sh, src):
    return subprocess.run(['bash', str(CI / 'resolve-triton-hashes.sh'), str(src)],
                          capture_output=True, text=True, env=sh.env)


def test_default_hash_from_pin(sh, tmp_path):
    for pin in (f'# c\ntriton @ git+{GH}@{SHA}\n', f'triton @ git+{GH}@aotriton/x#{SHA}\n'):
        out = _hashes_of(sh, _tree(tmp_path, pin))
        assert (out.returncode, out.stdout.strip()) == (0, SHA), out.stderr


def test_default_hash_pin_without_commit(sh, tmp_path):
    out = _hashes_of(sh, _tree(tmp_path, f'triton @ git+{GH}@main\n'))
    assert out.returncode != 0 and 'does not pin a commit' in out.stderr


def test_default_hash_published_pin(sh, tmp_path):
    out = _hashes_of(sh, _tree(tmp_path, 'triton==3.9.0\n'))
    assert out.returncode != 0 and 'published Triton' in out.stderr


def test_pin_helpers(sh, tmp_path):
    git = tmp_path / 'git.txt'
    git.write_text(f'# c\ntriton @ git+{GH}@main#{SHA}\n')
    idx = tmp_path / 'idx.txt'
    idx.write_text('triton==3.9.0\n')
    pins = f'. {CI}/common-pin.sh;'
    assert sh(f'{pins} pin_is_git {git}').returncode == 0
    assert sh(f'{pins} pin_is_git {idx}').returncode != 0
    for field, expected in [('origin', GH), ('ref', 'main'), ('sha', SHA), ('name', 'triton')]:
        assert sh(f'{pins} pin_requirement_field {git} {field}').stdout == expected
    empty = tmp_path / 'empty.txt'
    empty.write_text('# nothing\n')
    out = sh(f'{pins} pin_requirement_field {empty} sha')
    assert out.returncode != 0 and 'empty' in out.stderr


# --- the git pins: parse_git_pin and the real third_party/*.txt ---

def _pin(sh, text, tmp_path):
    f = tmp_path / 'pin.txt'
    f.write_text(text)
    return sh(f'. {CI}/common-pin.sh; parse_llvm_pin {f}')


@pytest.mark.parametrize('text, lines', [
    (f'llvm @ git+{GH}@aotriton/0.16b/dev#{SHA}\n', [f'git+{GH}', SHA]),
    (f'flydsl @ git+{GH}@{SHA}\n', [f'git+{GH}', SHA]),
    (f'# c\nflydsl @ git+{GH}@v0.4.2\n', [f'git+{GH}', 'v0.4.2']),
    ('git+ssh://git@h/o/r@main\n'.replace('git+', 'x @ git+', 1), ['git+ssh://git@h/o/r', 'main']),
])
def test_parse_git_pin(sh, tmp_path, text, lines):
    out = _pin(sh, text, tmp_path)
    assert (out.returncode, out.stdout.split('\n')[:-1]) == (0, lines), out.stderr


@pytest.mark.parametrize('text, message', [
    (f'git+{GH}@main#{SHA}\n', 'cannot use the pin'),                  # no name
    ('x @ git+git@github.com:o/r@main\n', 'scp-style'),
    (f'x @ git+{GH}@main#abc\n', '40-digit'),
    (f'x @ git+{GH}\n', 'no ref'),
])
def test_parse_git_pin_errors(sh, tmp_path, text, message):
    out = _pin(sh, text, tmp_path)
    assert out.returncode != 0 and message in out.stderr


def test_empty_llvm_pin_is_not_an_error(sh, tmp_path):
    out = _pin(sh, '# nothing\n', tmp_path)
    assert (out.returncode, out.stdout) == (0, '')


@pytest.mark.parametrize('name', ['triton', 'flydsl-compiler', 'flydsl-kernel', 'flydsl-llvm', 'aiter'])
def test_real_pins_are_git_requirements(name):
    pin = [x.strip() for x in (ROOT / 'third_party' / f'{name}.txt').read_text().splitlines()
           if x.strip() and not x.strip().startswith('#')]
    assert len(pin) == 1
    req = altwheel.parse_git_requirement(pin[0])
    assert req.ref
    if name in ('triton', 'flydsl-compiler', 'flydsl-llvm'):
        assert req.sha
