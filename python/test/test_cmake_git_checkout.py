# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""aotriton_git_checkout_tag (CMakeLists.txt): the shallow checkout of a pinned tag, which
must follow the pin when its tag OR its origin changes."""

import re
import shutil
import subprocess
import tempfile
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
    validation = re.search(r'^set\(AOTRITON_FLYDSL_IS_WHEEL_FILE OFF\).*?^endif\(\)\n', text, re.S | re.M).group(0)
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
