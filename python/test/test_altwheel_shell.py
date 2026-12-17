# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The altwheel SOURCE format (.ci/AltWheelExample.yaml) end to end: python/altwheel.py's
--make_effective/--plan/--resolve, the .ci shell functions that call it, the pin files, and
.ci/build_triton_wheels.sh driven against a fake `docker`.

The scripts run on build hosts without yq, and without PyYAML or python3-packaging
(utils/compat_*.py stand in), so everything here runs the file the way a host does:
`python3 python/altwheel.py`, in a process that cannot import either package."""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from aotriton import altwheel

ROOT = Path(__file__).resolve().parents[2]       # the checkout: aotriton may be installed elsewhere
CI = ROOT / '.ci'
SHA = '0123456789abcdef0123456789abcdef01234567'
SHA2 = '4280ed1150881bab98c4ecb3e5becb1b3c70fabe'
GH = 'https://github.com/ROCm/triton'
PIN = f'triton @ git+{GH}@aotriton/0.14/rc0#{SHA}'

pytestmark = pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')

# Runs `python3 <script> args` as a host without packaging and PyYAML would: those imports fail.
_NO_PACKAGES = textwrap.dedent("""\
    import runpy, sys
    for name in ('yaml', 'packaging', 'packaging.requirements'):
        sys.modules[name] = None
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(__import__('pathlib').Path(script).parent))    # what running the file does
    runpy.run_path(script, run_name='__main__')
    """)


@pytest.fixture(params=['packages', 'no_packages'])
def host(request, tmp_path):
    """A `python3` shim on PATH: with the packages, or on a host that has neither packaging nor PyYAML."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    python3 = bindir / 'python3'
    if request.param == 'no_packages':
        (bindir / 'nopkg.py').write_text(_NO_PACKAGES)
        python3.write_text(f'#!/bin/bash\nexec {sys.executable} {bindir}/nopkg.py "$@"\n')
    else:
        python3.write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    python3.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['PATH'] = f'{bindir}:{env["PATH"]}'

    def run(script, **extra):
        return subprocess.run(['bash', '-c', f'set -e; . {CI}/common-altwheel.sh; {script}'],
                              capture_output=True, text=True, env={**env, **extra}, cwd=tmp_path)
    run.env = env
    run.mode = request.param
    return run


def _write(tmp_path, venvs, name='src.yaml', rules=None):
    path = tmp_path / name
    doc = {'venvs': venvs}
    if rules:
        doc['rules'] = rules
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _wheel(d, name):
    d.mkdir(exist_ok=True)
    (d / name).write_text('')
    return name


def whl(sha, abi='cp312'):
    return f'triton-3.4.0+git{sha[:8]}.aotriton0.16-{abi}-{abi}-linux_x86_64.whl'


ENTRIES = {
    'git': f'triton @ git+{GH}@aotriton-hyperjump#{SHA}',
    'bysha': f'triton @ git+https://example.org/t@{SHA2}',
    'fork': {'pep508': f'triton @ git+https://example.org/p@main#{SHA}', 'pat_environ': 'MY_PAT'},
    'index': 'triton==3.9.0',
}
F = '\x1f'


# --- make_effective ---

def test_effective_precedence(host, tmp_path):
    src = _write(tmp_path, {'default': ENTRIES['bysha'], 'x': ENTRIES['index']}, rules=[{'matches': {'arch': 'a'}, 'venv': 'x'}])
    for override, expected in [('', ENTRIES['bysha']), (ENTRIES['git'], ENTRIES['git'])]:
        out = tmp_path / 'eff.yaml'
        r = host(f'altwheel_effective_yaml {ROOT} {src} {out} "{override}"')
        assert r.returncode == 0, r.stderr
        doc = yaml.safe_load(out.read_text())
        assert doc['venvs']['default'] == expected and doc['venvs']['x'] == 'triton==3.9.0'
        assert doc['rules'] == [{'matches': {'arch': 'a'}, 'venv': 'x'}]       # the rest survives


def test_effective_falls_back_to_the_pin(host, tmp_path):
    (tmp_path / 'third_party').mkdir()
    (tmp_path / 'third_party' / 'triton.txt').write_text(f'# c\n{PIN}\n')
    out = tmp_path / 'eff.yaml'
    for src in ('', _write(tmp_path, {'x': ENTRIES['index']})):
        assert host(f'altwheel_effective_yaml {tmp_path} "{src}" {out}').returncode == 0
        assert yaml.safe_load(out.read_text())['venvs']['default'] == PIN
    assert host(f'altwheel_effective_yaml {tmp_path} "" {out} "triton==3.9.0; python_version >= \\"3.10\\""').returncode == 0
    assert yaml.safe_load(out.read_text())['venvs']['default'] == 'triton==3.9.0; python_version >= "3.10"'


def test_effective_rejects_a_bad_entry(host, tmp_path):
    src = _write(tmp_path, {'b': f'triton @ git+{GH}@main'})
    r = host(f'altwheel_effective_yaml {ROOT} {src} {tmp_path}/eff.yaml')
    assert r.returncode != 0 and 'does not pin a commit' in r.stderr and "'b'" in r.stderr


def test_effective_rejects_the_old_forms(host, tmp_path):
    for entry in (SHA2, {'hash': SHA2, 'origin': GH}):
        src = _write(tmp_path, {'default': entry})
        r = host(f'altwheel_effective_yaml {ROOT} {src} {tmp_path}/eff.yaml')
        assert r.returncode != 0 and ('bare commit hash' in r.stderr or 'expected the keys' in r.stderr)


# --- plan ---

def test_plan(host, tmp_path):
    wheels = tmp_path / 'wheels'
    _wheel(wheels, whl(SHA))
    _wheel(wheels, whl(SHA2, 'cp311'))                      # another ABI: never a hit for 3.12
    idx = _wheel(wheels, 'triton-3.9.0-cp312-cp312-linux_x86_64.whl')
    altwheel.requirement_index(wheels, 'triton==3.9.0', '3.12').write_text(idx + '\n')
    src = _write(tmp_path, {'default': ENTRIES['git'], 'same': ENTRIES['fork'], 'fork': ENTRIES['bysha'],
                            'fork2': ENTRIES['bysha'], 'idx': 'triton==3.9.0', 'idx2': 'triton>=3.9'})
    r = host(f'altwheel_plan {src} {wheels} 3.12')
    assert r.returncode == 0, r.stderr
    # only what still has to be built or fetched; one row per commit however many entries name it
    assert [line.split(F) for line in r.stdout.splitlines()] == [
        ['git', 'fork', SHA2, 'https://example.org/t', ''],
        ['pip', 'idx2', 'triton>=3.9', altwheel.requirement_index(wheels, 'triton>=3.9', '3.12').name],
    ]
    assert 'default: already cached' in r.stderr and 'idx: already cached' in r.stderr


def test_plan_empty_fields_survive_read(host, tmp_path):
    src = _write(tmp_path, {'a': ENTRIES['git'], 'b': 'triton==3.9.0'})
    script = (f'altwheel_plan {src} {tmp_path} 3.12 | while IFS=$\'\\x1f\' read -r type key x y z; do '
              f'echo "[$type][$key][$x][$y][$z]"; done')
    assert host(script).stdout.splitlines() == [f'[git][a][{SHA}][{GH}][]',
                                                f'[pip][b][triton==3.9.0][{altwheel.requirement_index(tmp_path, "triton==3.9.0", "3.12").name}][]']


# --- resolve ---

def test_resolve(host, tmp_path):
    wheels = tmp_path / 'wheels'
    a = _wheel(wheels, whl(SHA))
    b = _wheel(wheels, whl(SHA2))
    idx = _wheel(wheels, 'triton-3.9.0-cp312-cp312-linux_x86_64.whl')
    altwheel.requirement_index(wheels, 'triton==3.9.0', '3.12').write_text(idx)
    src = _write(tmp_path, {'default': ENTRIES['git'], 'fork': ENTRIES['bysha'], 'idx': 'triton==3.9.0'},
                 rules=[{'matches': {'arch': 'gfx1100'}, 'venv': 'fork'}])
    out = tmp_path / 'resolved.yaml'
    r = host(f'altwheel_resolve_config {src} {out} {wheels} /cache/wheels 3.12')
    assert r.returncode == 0, r.stderr
    doc = yaml.safe_load(out.read_text())
    # a real file URI: the '+' of a local version is %2B
    assert doc['venvs'] == {'default': f'triton @ file:///cache/wheels/{a.replace("+", "%2B")}',
                            'fork': f'triton @ file:///cache/wheels/{b.replace("+", "%2B")}',
                            'idx': f'triton @ file:///cache/wheels/{idx}'}
    assert doc['rules'] == [{'matches': {'arch': 'gfx1100'}, 'venv': 'fork'}]
    # and the CMake/codegen reader takes exactly that
    entries = altwheel.parse_venvs(doc)
    assert {k: v.mode for k, v in entries.items()} == dict.fromkeys(doc['venvs'], 'requirement')


def test_resolve_writes_valid_file_uris_for_awkward_paths(host, tmp_path):
    wheels = tmp_path / 'wheels'
    name = _wheel(wheels, whl(SHA))
    src = _write(tmp_path, {'default': ENTRIES['git']})
    out = tmp_path / 'resolved.yaml'
    r = host(f"altwheel_resolve_config {src} {out} {wheels} '/cache/my wheels#1' 3.12")
    assert r.returncode == 0, r.stderr
    url = yaml.safe_load(out.read_text())['venvs']['default']
    assert url == f'triton @ file:///cache/my%20wheels%231/{name.replace("+", "%2B")}'
    assert altwheel.parse_venvs(yaml.safe_load(out.read_text()))['default'].mode == 'requirement'


@pytest.mark.parametrize('args, message', [
    ('/relative/ok.yaml {o} {w} relative/dir 3.12', 'absolute'),
    ('{y} {o} {w} /cache/wheels 3.12', 'no wheel found'),
    ('{y2} {o} {w} /cache/wheels 3.12', 'no venvs.default'),
])
def test_resolve_errors(host, tmp_path, args, message):
    y = _write(tmp_path, {'default': ENTRIES['git']}, 'y.yaml')
    y2 = _write(tmp_path, {'x': ENTRIES['index']}, 'y2.yaml')
    if message == 'absolute':
        args = args.replace('/relative/ok.yaml', str(y))
    r = host('altwheel_resolve_config ' + args.format(w=tmp_path, y=y, y2=y2, o=tmp_path / 'o.yaml'))
    assert r.returncode != 0 and message in r.stderr and not (tmp_path / 'o.yaml').exists()


# --- build_triton_wheels.sh against a fake docker ---

FAKE_DOCKER = '''#!{python}
"""Records every call; `docker run` of a build or a pip wheel drops the wheel the real one would."""
import os, re, sys
argv = sys.argv[1:]
with open(os.environ['FAKE_DOCKER_LOG'], 'a') as log:
    log.write(' '.join(argv) + '\\n')
if argv[:2] == ['images', '-q'] or argv[:1] == ['volume']:
    print('id') if argv[0] == 'images' else None
    sys.exit(0)
if argv[0] != 'run':
    sys.exit(0)
if 'stat' in argv:
    print(f'{{os.getuid()}}:{{os.getgid()}}')
    sys.exit(0)
script = sys.stdin.read() if '-i' in argv else ''
mount = [a for a in argv if a.startswith('type=bind') and 'target=/cache/wheels' in a]
if not mount or 'bash' not in argv:
    sys.exit(0)
wheels = re.search(r'source=([^,]+)', mount[0]).group(1)
args = argv[argv.index('bash') + 2:]
with open(os.environ['FAKE_DOCKER_LOG'], 'a') as log:
    log.write('SCRIPT-ENV ' + ' '.join(f'{{k}}={{os.environ[k]}}' for k in ('MY_PAT',) if k in os.environ) + '\\n')
if 'runc-build-triton-wheel' in script:
    open(os.path.join(wheels, f'triton-3.4.0+git{{args[0][:8]}}.aotriton0.16-cp312-cp312-linux_x86_64.whl'), 'w').close()
elif 'pip wheel' in script:
    name = 'triton-3.9.0-cp312-cp312-linux_x86_64.whl'
    open(os.path.join(wheels, name), 'w').close()
    open(os.path.join(wheels, args[1]), 'w').write(name + '\\n')
'''


@pytest.fixture
def build(host, tmp_path):
    fake = Path(host.env['PATH'].split(':')[0]) / 'docker'
    fake.write_text(FAKE_DOCKER.format(python=sys.executable))
    fake.chmod(0o755)
    log = tmp_path / 'docker.log'
    wheels = tmp_path / 'wheels'

    def run(venvs, **extra):
        src = _write(tmp_path, venvs, 'eff.yaml')
        env = {**host.env, 'FAKE_DOCKER_LOG': str(log), **extra}
        r = subprocess.run(['bash', str(CI / 'build_triton_wheels.sh'), '--wheel_output_dir', str(wheels),
                            '--version_suffix', '+aotriton0.16', '--python', '3.12', '--altwheel_yaml', str(src)],
                           capture_output=True, text=True, env=env, cwd=tmp_path)
        return r, (log.read_text().splitlines() if log.exists() else [])
    run.wheels = wheels
    run.log = log
    return run


SHA3 = 'abcdefabcdefabcdefabcdefabcdefabcdefabcd'


def test_build_triton_wheels(build, tmp_path):
    venvs = {'default': ENTRIES['git'],
             'fork': {'pep508': f'triton @ git+https://example.org/p@main#{SHA3}', 'pat_environ': 'MY_PAT'},
             'other': ENTRIES['bysha'], 'dup': ENTRIES['bysha'], 'same': ENTRIES['git'], 'idx': 'triton==3.9.0'}
    r, log = build(venvs, MY_PAT='secret')
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in build.wheels.glob('*.whl')) == sorted(
        [whl(SHA), whl(SHA2), whl(SHA3), 'triton-3.9.0-cp312-cp312-linux_x86_64.whl'])
    builds = [x for x in log if x.startswith('run') and 'runc-build-triton-wheel' in x]
    assert len(builds) == 3                                 # three commits, once each despite the duplicates
    assert len([x for x in log if x.startswith('run') and 'bash -s triton==3.9.0' in x]) == 1   # pip wheel
    # one mirror volume per origin: the default one, and one for each other origin
    mirrors = {x.split('-v ')[1].split(':')[0] for x in log if ':/mirror' in x and ':ro' not in x}
    assert 'triton-mirror' in mirrors and len(mirrors) == 3
    # the PAT is forwarded by NAME only, to its own build and mirror sync
    argv_lines = [x for x in log if not x.startswith('SCRIPT-ENV')]
    assert any('-e MY_PAT' in x for x in argv_lines) and not any('secret' in x for x in argv_lines)

    # second run: everything cached, no build and no mirror sync
    n_before = len(log)
    r, log = build(venvs, MY_PAT='secret')
    assert r.returncode == 0 and 'already cached' in r.stderr, r.stderr
    assert not [x for x in log[n_before:] if 'runc-build-triton-wheel' in x or ':/mirror' in x or 'bash -s' in x]


def test_build_triton_wheels_checks_the_pat_first(build):
    r, log = build({'default': ENTRIES['fork']})            # MY_PAT unset
    assert r.returncode != 0 and 'MY_PAT' in r.stderr
    assert not [x for x in log if x.startswith('run')]       # before any docker work


def test_build_triton_wheels_rejects_a_bad_yaml(build):
    r, _ = build({'default': f'triton @ git+{GH}@main'})
    assert r.returncode != 0 and 'does not pin a commit' in r.stderr


# --- the git pins: parse_git_pin and the real third_party/*.txt ---

def _pin(sh, text, tmp_path):
    f = tmp_path / 'pin.txt'
    f.write_text(text)
    return sh(f'. {CI}/common-pin.sh; parse_llvm_pin {f}')


@pytest.mark.parametrize('text, lines', [
    (f'llvm @ git+{GH}@aotriton/0.16b/dev#{SHA}\n', [f'git+{GH}', SHA]),
    (f'flydsl @ git+{GH}@{SHA}\n', [f'git+{GH}', SHA]),
    (f'# c\nflydsl @ git+{GH}@v0.4.2\n', [f'git+{GH}', 'v0.4.2']),
    ('x @ git+ssh://git@h/o/r@main\n', ['git+ssh://git@h/o/r', 'main']),
])
def test_parse_git_pin(host, tmp_path, text, lines):
    out = _pin(host, text, tmp_path)
    assert (out.returncode, out.stdout.split('\n')[:-1]) == (0, lines), out.stderr


@pytest.mark.parametrize('text, message', [
    (f'git+{GH}@main#{SHA}\n', 'cannot use the pin'),                  # no name
    ('x @ git+git@github.com:o/r@main\n', 'scp-style'),
    (f'x @ git+{GH}@main#abc\n', '40-digit'),
    (f'x @ git+{GH}\n', 'no ref'),
])
def test_parse_git_pin_errors(host, tmp_path, text, message):
    out = _pin(host, text, tmp_path)
    assert out.returncode != 0 and message in out.stderr


def test_empty_llvm_pin_is_not_an_error(host, tmp_path):
    out = _pin(host, '# nothing\n', tmp_path)
    assert (out.returncode, out.stdout) == (0, '')


def test_pin_helpers(host, tmp_path):
    git = tmp_path / 'git.txt'
    git.write_text(f'# c\ntriton @ git+{GH}@main#{SHA}\n')
    idx = tmp_path / 'idx.txt'
    idx.write_text('triton==3.9.0\n')
    pins = f'. {CI}/common-pin.sh;'
    assert host(f'{pins} pin_is_git {git}').returncode == 0
    assert host(f'{pins} pin_is_git {idx}').returncode != 0
    for field, expected in [('origin', GH), ('ref', 'main'), ('sha', SHA)]:
        assert host(f'{pins} pin_requirement_field {git} {field}').stdout == expected + '\n'
    empty = tmp_path / 'empty.txt'
    empty.write_text('# nothing\n')
    out = host(f'{pins} pin_requirement_field {empty} sha')
    assert out.returncode != 0 and 'exactly one requirement' in out.stderr


@pytest.mark.parametrize('name', ['triton', 'flydsl-compiler', 'flydsl-kernel', 'flydsl-llvm', 'aiter'])
def test_real_pins_are_git_requirements(name):
    pin = [x.strip() for x in (ROOT / 'third_party' / f'{name}.txt').read_text().splitlines()
           if x.strip() and not x.strip().startswith('#')]
    assert len(pin) == 1
    req = altwheel.parse_git_requirement(pin[0])
    assert req.ref
    if name in ('triton', 'flydsl-compiler', 'flydsl-llvm'):
        assert req.sha


# --- the --triton / --flydsl / --llvm options (argument handling, before any docker work) ---

def _script(args, env):
    return subprocess.run(['bash', *args], capture_output=True, text=True, env=env, cwd=ROOT)


@pytest.mark.parametrize('args, message', [
    (['--llvm_tarball', '/x'], '--llvm_tarball has no effect without --flydsl'),
    (['--runtime', '--flydsl', 'flydsl @ git+https://o/r@v1'], 'no effect on a runtime-only build'),
    (['--triton_origin', 'https://o'], 'Invalid option'),            # gone: a requirement names the origin
    (['--flydsl_commit', 'v1'], 'Invalid option'),
])
def test_releasesuite_option_errors(host, tmp_path, args, message):
    r = _script([str(CI / 'releasesuite-git-head.sh'), *args, str(tmp_path / 'out')], host.env)
    assert r.returncode != 0 and message in r.stderr, r.stderr


def test_releasesuite_help_documents_the_requirements(host):
    r = _script([str(CI / 'releasesuite-git-head.sh'), '-h'], host.env)
    assert '--triton <requirement>' in r.stderr and '--flydsl <requirement>' in r.stderr
    assert 'Examples:' in r.stderr and "--triton 'triton @ git+" in r.stderr
    assert 'triton_origin' not in r.stderr and 'flydsl_commit' not in r.stderr


@pytest.mark.parametrize('script, args, message', [
    ('build_flydsl_wheel.sh', ['--wheel_output_dir', '/tmp/w'], '--flydsl is required'),
    ('build_flydsl_wheel.sh', ['--wheel_output_dir', '/tmp/w', '--flydsl_commit', 'v1'], 'Unknown option'),
    ('build_llvm_tarball.sh', ['--tarball_output_dir', '/tmp/t', '--llvm_commit', 'v1'], 'Unknown option'),
    ('build_llvm_tarball.sh', ['--tarball_output_dir', '/tmp/t', '--llvm', 'git+https://o/r@v1'], 'cannot use the pin'),
])
def test_flydsl_llvm_script_option_errors(host, script, args, message):
    r = _script([str(CI / script), *args], host.env)
    assert r.returncode != 0 and message in r.stderr, r.stderr


@pytest.mark.parametrize('script', ['build_flydsl_wheel.sh', 'build_llvm_tarball.sh', 'build_triton_wheels.sh'])
def test_script_help_has_examples(host, script):
    r = _script([str(CI / script), '-h'], host.env)
    assert r.returncode == 0 and 'Examples:' in r.stderr or 'Example:' in r.stderr, r.stderr
