# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""aotriton_git_checkout_tag (CMakeLists.txt): the shallow checkout of a pinned tag, which
must follow the pin when its tag OR its origin changes."""

import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(shutil.which('cmake') is None or shutil.which('git') is None,
                                reason='needs cmake and git')


def _git(cwd, *args):
    return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'protocol.file.allow=always',
                           *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _repo(path, content, tags):
    path.mkdir()
    _git(path, 'init', '-q')
    for tag in tags:
        (path / 'f').write_text(f'{content} {tag}')
        _git(path, 'add', 'f')
        _git(path, 'commit', '-q', '-m', tag)
        _git(path, 'tag', tag)
    return f'file://{path}'


@pytest.fixture
def checkout(tmp_path):
    text = (ROOT / 'CMakeLists.txt').read_text()
    function = re.search(r'^function\(aotriton_git_checkout_tag.*?^endfunction\(\)', text, re.S | re.M).group(0)

    def run(origin, tag, dest='aiter'):
        script = tmp_path / 'run.cmake'
        script.write_text(f'set(GIT_EXECUTABLE git)\n{function}\n'
                          f'aotriton_git_checkout_tag("{tmp_path / dest}" "{origin}" "{tag}")\n')
        r = subprocess.run(['cmake', '-P', str(script)], capture_output=True, text=True,
                           env={'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'protocol.file.allow',
                                'GIT_CONFIG_VALUE_0': 'always', 'PATH': '/usr/bin:/bin:/usr/local/bin'})
        assert r.returncode == 0, r.stderr
        return (tmp_path / dest / 'f').read_text(), _git(tmp_path / dest, 'remote', 'get-url', 'origin')
    return run


def test_clones_into_the_named_directory_whatever_the_origin_is_called(tmp_path, checkout):
    origin = _repo(tmp_path / 'some-other-name.git', 'A', ['v1'])
    assert checkout(origin, 'v1') == ('A v1', origin)


def test_follows_a_new_tag(tmp_path, checkout):
    origin = _repo(tmp_path / 'a', 'A', ['v1', 'v2'])
    assert checkout(origin, 'v1')[0] == 'A v1'
    assert checkout(origin, 'v2')[0] == 'A v2'


def test_follows_a_new_origin_at_the_same_tag(tmp_path, checkout):
    a = _repo(tmp_path / 'a', 'A', ['v1'])
    b = _repo(tmp_path / 'b', 'B', ['v1'])                 # a fork: the same tag name, other sources
    assert checkout(a, 'v1') == ('A v1', a)
    assert checkout(b, 'v1') == ('B v1', b)                # not the stale tree of the old origin
    assert checkout(b, 'v1') == ('B v1', b)                # and stable once current


# --- the patched-LLVM tripwire and the validation that feeds it ---

def _tripwire(llvm_pin, flydsl):
    """Run the AOTRITON_FLYDSL_PEP508 validation and the tripwire of CMakeLists.txt."""
    text = (ROOT / 'CMakeLists.txt').read_text()
    validation = (re.search(r'^function\(aotriton_local_wheel.*?^endfunction\(\)\n', text, re.S | re.M).group(0)
                  + re.search(r'^set\(AOTRITON_FLYDSL_LOCAL_WHEEL.*?^endif\(\)\n', text, re.S | re.M).group(0))
    tripwire = re.search(r'^if\(FLYDSL_LLVM_PIN AND NOT AOTRITON_NOIMAGE_MODE.*?^endif\(\)\n', text, re.S | re.M).group(0)
    with tempfile.NamedTemporaryFile('w', suffix='.cmake') as script:
        script.write(f'set(AOTRITON_NOIMAGE_MODE OFF)\nset(FLYDSL_LLVM_PIN [==[{llvm_pin}]==])\n'
                     f'set(AOTRITON_FLYDSL_PEP508 [==[{flydsl}]==])\n{validation}{tripwire}'
                     'message(STATUS "passed")\n')
        script.flush()
        return subprocess.run(['cmake', '-P', script.name], capture_output=True, text=True)


PIN = 'llvm @ git+https://github.com/ROCm/llvm-project@aotriton/0.16b/dev#' + 'a' * 40
WHEEL = '/tmp/flydsl-0.4.2-cp312-cp312-manylinux_2_28_x86_64.whl'


@pytest.fixture
def wheel_file():
    Path(WHEEL).write_text('')
    yield WHEEL
    Path(WHEEL).unlink(missing_ok=True)


@pytest.mark.parametrize('flydsl, passes', [
    (WHEEL, True),                                                   # a prebuilt wheel, as a path
    (f'flydsl @ file://{WHEEL}', True),                              # or as a file: requirement
    ('flydsl @ git+https://github.com/ROCm/FlyDSL@' + 'b' * 40, False),   # what flydsl-compiler.txt holds
    ('flydsl==0.4.2', False),                                        # any index requirement
    ('', False),
])
def test_tripwire_wants_a_prebuilt_wheel(wheel_file, flydsl, passes):
    r = _tripwire(PIN, flydsl)
    assert (r.returncode == 0) == passes, r.stderr
    if not passes:
        assert 'register spills' in r.stderr
        # the example command is one piece of text, quotes included
        assert '--flydsl "flydsl @ git+<origin>@<sha>"' in r.stderr


def test_no_tripwire_without_an_llvm_pin(wheel_file):
    assert _tripwire('', 'flydsl==0.4.2').returncode == 0


# --- a failed switch of origin must not look complete on the next configure ---

def test_a_failed_origin_switch_is_retried(tmp_path, checkout):
    old = _repo(tmp_path / 'old', 'OLD FORK', ['v1'])
    assert checkout(old, 'v1')[0] == 'OLD FORK v1'
    dead = f'file://{tmp_path}/does-not-exist'
    for _ in range(2):                                   # fails every time, not just the first
        with pytest.raises(AssertionError):
            checkout(dead, 'v1')
    assert _git(tmp_path / 'aiter', 'remote', 'get-url', 'origin') == old      # still the old origin
    new = _repo(tmp_path / 'new', 'NEW FORK', ['v1'])
    assert checkout(new, 'v1') == ('NEW FORK v1', new)   # and a reachable one then succeeds


# --- local wheels: what names one, and what rebuilds it ---

def _function(name):
    text = (ROOT / 'CMakeLists.txt').read_text()
    return re.search(rf'^function\({name}.*?^endfunction\(\)', text, re.S | re.M).group(0)


@pytest.mark.parametrize('requirement, expected', [
    ('/abs/flydsl-0.4.2-cp312-cp312-linux_x86_64.whl', '/abs/flydsl-0.4.2-cp312-cp312-linux_x86_64.whl'),
    ('/home/me/wheel cache/flydsl.whl', '/home/me/wheel cache/flydsl.whl'),         # spaces
    ('/home/me/a@b/flydsl.whl', '/home/me/a@b/flydsl.whl'),                         # '@'
    ('flydsl @ file:///tmp/flydsl.whl', '/tmp/flydsl.whl'),
    ('flydsl @ file:///tmp/flydsl.whl ; python_version >= "3.12"', '/tmp/flydsl.whl'),   # a marker after it
    ('flydsl @ file:///tmp/flydsl.whl; sys_platform == "linux"', '/tmp/flydsl.whl'),
    ('flydsl @ file:///tmp/my%20cache/flydsl.whl', '/tmp/my cache/flydsl.whl'),
    ('rel/flydsl.whl', ''),                                                         # not absolute
    ('flydsl==0.4.2', ''),
    ('flydsl @ git+https://github.com/ROCm/FlyDSL@v1', ''),
    ('flydsl @ https://h/flydsl.whl', ''),                                          # remote, not local
])
def test_aotriton_local_wheel(requirement, expected):
    with tempfile.NamedTemporaryFile('w', suffix='.cmake') as script:
        script.write(f'{_function("aotriton_local_wheel")}\n'
                     f'aotriton_local_wheel([==[{requirement}]==] OUT)\nmessage("[[${{OUT}}]]")\n')
        script.flush()
        r = subprocess.run(['cmake', '-P', script.name], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stderr.strip() == f'[[{expected}]]'


@pytest.mark.parametrize('flydsl_of', [
    lambda d, w: str(w),                                                # an absolute path with a space and an '@'
    lambda d, w: f'flydsl @ file://{str(w).replace(" ", "%20")} ; python_version >= "3.12"',   # URL-encoded, a marker after
])
def test_tripwire_accepts_these_local_wheels(tmp_path, flydsl_of):
    wheel_dir = tmp_path / 'wheel cache@here'
    wheel_dir.mkdir()
    wheel = wheel_dir / 'flydsl-0.4.2-cp312-cp312-manylinux_2_28_x86_64.whl'
    wheel.write_text('')
    r = _tripwire(PIN, flydsl_of(wheel_dir, wheel))
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(shutil.which('ninja') is None and shutil.which('make') is None, reason='needs a build tool')
@pytest.mark.parametrize('requirement_of', [
    lambda w: str(w),
    lambda w: f'flydsl @ file://{w} ; python_version >= "3.12"',
], ids=['path', 'file_url_with_marker'])
def test_rebuilding_a_local_wheel_reruns_pip(tmp_path, requirement_of):
    """The install step is keyed on the requirement string; a wheel rebuilt in place keeps it,
    so the wheel file must be a dependency too."""
    wheel = tmp_path / 'flydsl.whl'
    wheel.write_text('v1')
    log = tmp_path / 'pip.log'
    python = tmp_path / 'venv' / 'bin' / 'python'
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    python.chmod(0o755)
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.20)\nproject(t NONE)\nset(VENV_REL_PYTHON bin/python)\n'
        f'{_function("aotriton_local_wheel")}\n{_function("aotriton_pip_install_pep508")}\n'
        f'aotriton_pip_install_pep508(OUTPUT "${{CMAKE_BINARY_DIR}}/out.stamp" VENV "{tmp_path}/venv"\n'
        f'  REQUIREMENT [==[{requirement_of(wheel)}]==] PIP_ARGS --force-reinstall STAMP "${{CMAKE_BINARY_DIR}}/req.txt")\n'
        'add_custom_target(install_all ALL DEPENDS "${CMAKE_BINARY_DIR}/out.stamp")\n')
    build = tmp_path / 'build'
    generator = 'Ninja' if shutil.which('ninja') else 'Unix Makefiles'
    subprocess.run(['cmake', '-S', str(src), '-B', str(build), '-G', generator], check=True, capture_output=True)

    def pip_runs():
        subprocess.run(['cmake', '--build', str(build)], check=True, capture_output=True)
        return len(log.read_text().splitlines()) if log.exists() else 0

    assert pip_runs() == 1
    assert pip_runs() == 1                                 # nothing changed: nothing to do
    time.sleep(1.1)                                        # past the build's own timestamps
    wheel.write_text('v2')                                 # rebuilt in place, same path, same requirement
    assert pip_runs() == 2
    assert 'force-reinstall' in log.read_text().splitlines()[-1] and str(wheel) in log.read_text().splitlines()[-1]
    assert pip_runs() == 2
