# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parse the resolved altwheel config (docs/AltWheelExample.yaml), and the
PEP 508 requirement strings that name a dependency's source; and, for the .ci/.tune
shell scripts, read the SOURCE format (.ci/AltWheelExample.yaml): make its
effective form, plan what to build, resolve it to wheel paths.

The one parser of all of it: codegen/root.py imports it, CMakeLists.txt runs it as
`python -m aotriton.altwheel`, and the .ci/.tune shell scripts run this file
directly (`python3 python/altwheel.py ...`) on hosts where `aotriton` is not
installed. So the readers cannot disagree on what an entry means.

Where `packaging` or PyYAML is missing (build hosts), utils/compat_packages.py and
utils/compat_altwheel_yaml.py stand in for the part of their API used here; this file has one
code path.
"""

import argparse
import hashlib
import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePath


def _compat(name):
    """utils/<name>.py, as `aotriton.utils.<name>` when installed, else as a plain
    script run from python/ (whose directory is then sys.path[0])."""
    return importlib.import_module(f'{__package__}.utils.{name}' if __package__ else f'utils.{name}')


try:
    from packaging.requirements import Requirement, InvalidRequirement
except ImportError:
    compat = _compat('compat_packages')
    Requirement, InvalidRequirement = compat.Requirement, compat.InvalidRequirement
try:
    import yaml
except ImportError:
    yaml = _compat('compat_altwheel_yaml')

PYTHON_PREFIX = 'python:'

# Names become directories (altvenvs/<name>) and a CMake list.
_NAME_RE = re.compile(r'[A-Za-z0-9_.+-]+')


def _check_name(name):
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f'altwheel venv name {name!r} must match {_NAME_RE.pattern}')


@dataclass(frozen=True)
class VenvEntry:
    name: str
    # 'requirement': value is a PEP 508 requirement ("triton @ file:///abs/x.whl",
    #                "triton==3.9.0", ...); pip-installed into a fresh venv.
    # 'python': value is an existing interpreter; nothing is installed.
    mode: str
    value: str


@dataclass(frozen=True)
class GitRequirement:
    name: str
    origin: str             # clone URL: the git+ URL without the git+ prefix, the @ref and the #fragment
    ref: str                # branch, tag or commit: what to fetch
    sha: str | None         # the commit: '#<sha1>' fragment, else the ref itself if it is 40 hex digits


_SHA_RE = re.compile(r'[0-9a-fA-F]{40}')
def parse_requirement(text: str) -> Requirement:
    """One PEP 508 requirement. Raises ValueError with the reason."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'invalid PEP 508 requirement {text!r}: empty')
    try:
        return Requirement(text)
    except InvalidRequirement as e:
        raise ValueError(f'invalid PEP 508 requirement {text!r}: {e}') from e


def parse_git_requirement(text: str) -> GitRequirement:
    """`<name> @ git+<url>@<ref>[#<sha1>]`.

    <ref> is a branch, tag or commit and is what gets fetched (a branch or tag
    allows `git clone --depth 1 --branch`). <sha1> is the commit to build when
    the ref moves. Split on the LAST '@' of the URL, which stays unambiguous
    for git+ssh://git@host/org/repo@ref. The scp-style git@host:org/repo is
    rejected: its ref and user separators are the same character.
    """
    req = parse_requirement(text)
    if req.url is None or not req.url.startswith('git+'):
        raise ValueError(f'{text!r} is not a git requirement, expected '
                         f'"<name> @ git+<scheme>://<url>@<ref>[#<sha1>]"')
    url = req.url[len('git+'):]
    if '://' not in url:
        raise ValueError(f'cannot parse {req.url!r}: scp-style URLs (git@host:org/repo) are not '
                         f'accepted, the ref separator and the user separator are the same '
                         f'character. Use git+ssh://git@host/org/repo@<ref>')
    sha = None
    if '#' in url:
        url, _, fragment = url.partition('#')
        if _SHA_RE.fullmatch(fragment) is None:
            raise ValueError(f'#{fragment} in {text!r} is not a 40-digit commit SHA. The fragment '
                             f'pins the exact commit of the ref before it; drop it entirely to '
                             f'resolve the ref at build time instead')
        sha = fragment.lower()
    authority_end = url.find('/', url.index('://') + 3)
    at = url.rfind('@')
    if authority_end < 0 or at < authority_end:
        raise ValueError(f'{text!r} has no ref: write git+<url>@<branch, tag or commit>')
    origin, ref = url[:at], url[at + 1:]
    if not ref:
        raise ValueError(f'{text!r} has an empty ref after the last "@"')
    if _SHA_RE.fullmatch(ref):
        if sha is not None and sha != ref.lower():
            raise ValueError(f'{text!r}: the ref is a commit but the #fragment is a different one')
        sha = ref.lower()
    return GitRequirement(req.name, origin, ref, sha)


def parse_entry(name, raw) -> VenvEntry:
    """One venvs.<name> entry of the resolved config: `python:<interpreter>`, or a
    PEP 508 requirement (a built wheel is `triton @ file:///abs/x.whl`)."""
    _check_name(name)
    if not isinstance(raw, str):
        raise ValueError(f'altwheel venv {name!r}: expected a string, got {raw!r}')
    raw = raw.strip()
    if raw.startswith(PYTHON_PREFIX):
        python = raw[len(PYTHON_PREFIX):]
        # The two readers run in different directories, so relative is ambiguous.
        if not PurePath(python).is_absolute():
            raise ValueError(f'altwheel venv {name!r}: {PYTHON_PREFIX} needs an absolute '
                             f'interpreter path, got {python!r}')
        return VenvEntry(name, 'python', python)
    try:
        req = parse_requirement(raw)
    except ValueError as e:
        raise ValueError(f'altwheel venv {name!r}: expected a PEP 508 requirement '
                         f'(e.g. "triton @ file:///abs/x.whl" or "triton==3.9.0") or '
                         f'"{PYTHON_PREFIX}<interpreter>", got {raw!r}: {e}') from e
    if req.url is None and raw.endswith('.whl'):
        # A wheel file name is also a valid requirement name, but it is a path, not a pin.
        raise ValueError(f'altwheel venv {name!r}: {raw!r} is a wheel file, not a requirement; '
                         f'write "triton @ file:///<absolute path>"')
    if req.url is not None and req.url.startswith('file:') and not req.url.startswith(('file:///', 'file://localhost/')):
        raise ValueError(f'altwheel venv {name!r}: a file: URL needs an absolute path '
                         f'(file:///...), got {req.url!r}')
    return VenvEntry(name, 'requirement', raw)


def parse_venvs(d: dict) -> dict[str, VenvEntry]:
    venvs = d.get('venvs') or {}
    return {name: parse_entry(name, raw) for name, raw in venvs.items()}


# --- the source format (.ci/AltWheelExample.yaml), read before any wheel exists ---

_SOURCE_KEYS = ('pep508', 'pat_environ')
_ENV_NAME_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


@dataclass(frozen=True)
class SourceEntry:
    """One source entry: a commit to build from `origin` (with the PAT in `pat_environ`),
    or else a `requirement` for `pip wheel`. Exactly one of commit and requirement is set."""
    commit: str = ''
    origin: str = ''
    pat_environ: str = ''
    requirement: str = ''


def parse_source_entry(raw, name=None) -> SourceEntry:
    """One venvs.<name> entry of the source format.

    - a PEP 508 string: `triton @ git+<origin>@<ref>#<sha1>` (built from that
      commit) or any other requirement (`triton==3.9.0`, fetched by pip);
    - a map `{pep508: <requirement>, pat_environ: <ENV VAR>}`; pat_environ names
      the variable holding a GitHub PAT for a git+ origin.

    A git+ entry must pin the commit (`@<sha1>` or `#<sha1>`): the wheel cache
    is keyed on it, so it has to be known before the mirror is touched.
    """
    where = f'altwheel venv {name!r}' if name else 'altwheel source entry'
    if raw is None:
        raise ValueError(f'{where}: empty; give a requirement')
    if isinstance(raw, str):
        raw = {'pep508': raw}
    if not isinstance(raw, dict):
        raise ValueError(f'{where}: expected a requirement string or a map, got {raw!r}')
    unknown = sorted(set(raw) - set(_SOURCE_KEYS))
    if unknown or 'pep508' not in raw:
        raise ValueError(f'{where}: expected the keys {list(_SOURCE_KEYS)}, got {sorted(raw)}')
    pat_environ = raw.get('pat_environ')
    # Used as a shell variable name (indirect expansion, `docker run -e NAME`) and joined into strings.
    if pat_environ is not None and not (isinstance(pat_environ, str) and _ENV_NAME_RE.fullmatch(pat_environ)):
        raise ValueError(f'{where}: pat_environ must be the name of an environment variable, got {pat_environ!r}')
    pat_environ = pat_environ or ''
    text = raw['pep508']
    if isinstance(text, str) and _SHA_RE.fullmatch(text.strip()):
        # Also a valid requirement NAME, which would silently become `pip wheel <sha>`.
        raise ValueError(f'{where}: a bare commit hash is not a requirement; write '
                         f'"triton @ git+<origin>@{text.strip()}"')
    try:
        req = parse_requirement(text)
        is_git = req.url is not None and req.url.startswith('git+')
        git = parse_git_requirement(text) if is_git else None
    except ValueError as e:
        raise ValueError(f'{where}: {e}') from e
    if git is None:
        if pat_environ:
            raise ValueError(f'{where}: pat_environ only applies to a git+ requirement, '
                             f'not {text!r}')
        return SourceEntry(requirement=text.strip())
    if git.sha is None:
        raise ValueError(f'{where}: {text!r} does not pin a commit. Write '
                         f'"{git.name} @ git+{git.origin}@{git.ref}#<40-digit sha1>"; the wheel '
                         f'cache is keyed on the commit')
    return SourceEntry(commit=git.sha, origin=git.origin, pat_environ=pat_environ)


def load(path) -> dict:
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    if not isinstance(d, dict):
        raise ValueError(f'{path}: expected a mapping at the top level, got {type(d).__name__}')
    return d


# --- the source format as a whole: effective default, plan, resolve ---

def requirement_index(wheel_dir, requirement, pyver) -> Path:
    """Where the name of the wheel `pip wheel` fetched for <requirement> is recorded: a
    requirement like triton>=3.9 does not determine the file name."""
    digest = hashlib.sha256(f'{requirement}\n{pyver}\n'.encode()).hexdigest()[:16]
    return Path(wheel_dir) / f'pep508-{digest}.txt'


def _cached_wheel(entry, wheel_dir, pyver) -> tuple[str, str]:
    """(the wheel already in <wheel_dir> for this entry and <pyver>'s ABI or '', the index
    file recording a fetched wheel's name or ''). The cache can hold wheels for several
    Python versions: matching a commit alone could pick an ABI-incompatible one."""
    if entry.commit:
        abi = 'cp' + pyver.replace('.', '')     # 3.12 -> cp312, as in the wheel file name
        hits = sorted(Path(wheel_dir).glob(f'triton-*+*{entry.commit[:8]}*{abi}*.whl'))
        return (str(hits[0]) if hits else ''), ''
    index = requirement_index(wheel_dir, entry.requirement, pyver)
    wheel = Path(wheel_dir) / index.read_text().strip() if index.is_file() else None
    return (str(wheel) if wheel and wheel.is_file() else ''), str(index)


def read_source(path=None) -> dict:
    """A source-format yaml (or an empty one) with a `venvs` mapping."""
    d = load(path) if path else {}
    d['venvs'] = d.get('venvs') or {}
    if not isinstance(d['venvs'], dict):
        raise ValueError(f'{path}: venvs must be a mapping')
    return d


def make_effective(d, override=None, fallback=None) -> dict:
    """Give <d> a venvs.default, so no caller needs a second code path for "the default
    Triton": <override>, else the yaml's own, else <fallback> (third_party/triton.txt's
    requirement). Validates every entry."""
    venvs = d['venvs']
    if override:
        venvs['default'] = override
    elif venvs.get('default') is None:
        if not fallback:
            raise ValueError('no venvs.default, and no default requirement to fall back to')
        venvs['default'] = fallback
    for name, raw in venvs.items():
        _check_name(name)
        parse_source_entry(raw, name)
    return d


def plan_source(d, wheel_dir, pyver) -> list[tuple[str, SourceEntry, str, str, bool]]:
    """(key, entry, cached wheel or '', index file or '', todo) for each venvs.* entry, in file
    order. Of several entries naming the same commit (or requirement) one is `todo`: not
    cached, and the first to ask for it."""
    plan, seen = [], set()
    for key, raw in d['venvs'].items():
        entry = parse_source_entry(raw, key)
        wheel, index = _cached_wheel(entry, wheel_dir, pyver)
        identity = entry.commit or entry.requirement
        plan.append((key, entry, wheel, index, not wheel and identity not in seen))
        seen.add(identity)
    return plan


def resolve_source(d, wheel_dir, container_wheel_dir, pyver) -> dict:
    """Rewrite every entry into the resolved format: `triton @ file://<container_wheel_dir>/<wheel>`.
    codegen reads only that form; a git+ requirement would make pip build Triton from source."""
    if not container_wheel_dir.startswith('/'):
        raise ValueError(f'the wheel directory must be absolute (it becomes a file:// URL), got {container_wheel_dir!r}')
    if 'default' not in d['venvs']:
        raise ValueError('no venvs.default (see make_effective)')
    for key, entry, wheel, _, _ in plan_source(d, wheel_dir, pyver):
        if not wheel:
            what = f'commit {entry.commit[:8]}' if entry.commit else f'requirement {entry.requirement}'
            raise ValueError(f'no wheel found for altwheel venv {key!r} ({what}, python {pyver}) in {wheel_dir}')
        # as_uri(): a path with a space, '#' or '+' is not a valid URL written bare
        d['venvs'][key] = f'triton @ {(Path(container_wheel_dir) / Path(wheel).name).as_uri()}'
    return d


# --- command line ---

def read_pin(path) -> str:
    """The one requirement a third_party/*.txt pin file holds: its only non-comment line."""
    lines = [x.strip() for x in Path(path).read_text().splitlines() if x.strip() and not x.strip().startswith('#')]
    if len(lines) != 1:
        raise ValueError(f'must hold exactly one requirement, has {len(lines)}')
    return lines[0]


def _write(path, text):
    """Write <text> to <path> only if that changes the file (utils.LazyFile). These files are
    CMake configure dependencies and build inputs: rewriting identical content would
    bump the mtime and trigger a reconfigure and rebuild. The text is computed first, so a
    failure leaves the file alone."""
    with _compat('lazy_file').LazyFile(Path(path)) as f:
        f.write(text)


def _pin(a):
    if bool(a.file) == bool(a.requirement):
        raise ValueError('give a requirement or --file')
    text = read_pin(a.file) if a.file else a.requirement
    req = parse_requirement(text)
    is_git = req.url is not None and req.url.startswith('git+')
    if a.is_git:
        sys.exit(0 if is_git else 1)
    git = parse_git_requirement(text) if set(a.field) & {'origin', 'ref', 'sha', 'commit'} or (is_git and 'pip' in a.field) else None
    values = {'requirement': text, 'pip': text}
    if git is not None:
        values |= {'origin': git.origin, 'ref': git.ref, 'sha': git.sha or '', 'commit': git.sha or git.ref,
                   # only the URL's revision changes: extras and a marker stay
                   'pip': text.replace(req.url, f'git+{git.origin}@{git.sha or git.ref}', 1)}
    return ''.join(f'{values[f]}\n' for f in a.field)


def _venvs(a):
    venvs = parse_venvs(load(a.config))
    if not a.cmake:
        return ''.join(f'{n}\t{e.mode}\t{e.value}\n' for n, e in venvs.items())
    # A CMake include: the names, and per venv its mode and value. A bracket argument
    # keeps a ';' of an environment marker out of CMake's list syntax.
    lines = [f'set(ALT_VENV_NAMES "{";".join(venvs)}")']
    for name, e in venvs.items():
        if ']==]' in e.value:
            raise ValueError(f'venv {name!r}: {e.value!r} cannot be written as a CMake bracket argument')
        lines += [f'set(ALT_VENV_{name}_MODE "{e.mode}")', f'set(ALT_VENV_{name}_VALUE [==[{e.value}]==])']
    _write(a.cmake, '\n'.join(lines) + '\n')
    return ''


def _effective(a):
    d = make_effective(read_source(a.source), a.override, read_pin(a.fallback_file))
    _write(a.out, yaml.safe_dump(d, sort_keys=False))
    return ''


# `plan` prints one line per entry that still has to be built or fetched, fields joined by
# this (non-whitespace, so bash's `read` keeps empty fields) character:
#   git <key> <commit> <origin> <pat_environ>      build the commit, with the PAT in that variable
#   pip <key> <requirement> <index file name>      `pip wheel` it; the index file records its name
PLAN_SEPARATOR = '\x1f'


def _plan(a):
    rows = []
    for key, entry, wheel, index, todo in plan_source(read_source(a.yaml), a.wheel_dir, a.python):
        if todo:
            rows.append(['git', key, entry.commit, entry.origin, entry.pat_environ] if entry.commit
                        else ['pip', key, entry.requirement, Path(index).name])
        elif wheel:
            print(f'{key}: already cached: {Path(wheel).name}', file=sys.stderr)
    return ''.join(PLAN_SEPARATOR.join(row) + '\n' for row in rows)


def _resolve(a):
    d = resolve_source(read_source(a.yaml), a.wheel_dir, a.container_wheel_dir, a.python)
    _write(a.out, yaml.safe_dump(d, sort_keys=False))
    return ''


def parse():
    p = argparse.ArgumentParser(description='PEP 508 pins and altwheel configs (Triton wheels per GPU arch).',
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True, metavar='command')

    def add(name, summary, examples, handler):
        sp = sub.add_parser(name, help=summary, description=summary, epilog='Examples:\n' + examples,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
        sp.set_defaults(handler=handler)
        return sp

    sp = add('pin', 'Read a PEP 508 requirement, given or from a third_party/*.txt pin file.',
             '  altwheel.py pin --file third_party/triton.txt --field origin --field commit\n'
             '  altwheel.py pin "triton @ git+https://github.com/ROCm/triton@main#<sha1>" --is_git',
             _pin)
    sp.add_argument('requirement', nargs='?', help='the requirement; or --file')
    sp.add_argument('--file', help='a pin file holding exactly one requirement')
    sp.add_argument('--field', action='append', default=[],
                    choices=['requirement', 'origin', 'ref', 'sha', 'commit', 'pip'],
                    help='print this field, one line each, in the order given (repeatable). origin, ref, '
                         'sha: of a git+ requirement (sha empty without a pin); commit is sha, else ref; pip is the '
                         'requirement as `pip` must be given it, with the commit as the ref (pip ignores the '
                         '#sha1 fragment). Without --field only validate')
    sp.add_argument('--is_git', action='store_true', help='print nothing; exit 0 iff a git+ requirement')

    sp = add('venvs', 'Read a resolved altwheel config (docs/AltWheelExample.yaml).',
             '  altwheel.py venvs build/altwheel.yaml\n'
             '  altwheel.py venvs build/altwheel.yaml --cmake build/altwheel_venvs.cmake',
             _venvs)
    sp.add_argument('config', help='resolved altwheel yaml')
    sp.add_argument('--cmake', metavar='OUT', help='write a CMake include setting ALT_VENV_NAMES and, '
                                                   'per venv NAME, ALT_VENV_<NAME>_MODE and _VALUE; '
                                                   'default: print name, mode, value')

    sp = add('effective', 'Write the source yaml (.ci/AltWheelExample.yaml) every wheel step works from: '
                          'the given one, or an empty one, with venvs.default set.',
             '  altwheel.py effective --out /tmp/triton.yaml --source .ci/0.15b.yaml \\\n'
             '    --fallback_file third_party/triton.txt\n'
             "  altwheel.py effective --out /tmp/triton.yaml --fallback_file third_party/triton.txt \\\n"
             "    --override 'triton @ git+file:///home/me/triton@my-branch#<sha1>'",
             _effective)
    sp.add_argument('--out', required=True)
    sp.add_argument('--source', help='the source yaml, if any')
    sp.add_argument('--override', help='the default requirement, over the yaml\'s own')
    sp.add_argument('--fallback_file', required=True, help='pin file whose requirement is the default if '
                                                           'the yaml and --override name none')

    sp = add('plan', 'Print what still has to be built or fetched for each entry (see PLAN_SEPARATOR).',
             '  altwheel.py plan /tmp/triton.yaml --wheel_dir ../wheels --python 3.12',
             _plan)
    sp.add_argument('yaml', help='an effective source yaml')
    sp.add_argument('--wheel_dir', required=True, help='the wheel cache')
    sp.add_argument('--python', required=True, help='X.Y: the CPython the wheels must be built for')

    sp = add('resolve', 'Write the resolved config: every entry becomes the wheel built for it.',
             '  altwheel.py resolve /tmp/triton.yaml --out /tmp/resolved.yaml --wheel_dir ../wheels \\\n'
             '    --container_wheel_dir /cache/wheels --python 3.12',
             _resolve)
    sp.add_argument('yaml', help='an effective source yaml')
    sp.add_argument('--out', required=True)
    sp.add_argument('--wheel_dir', required=True, help='the wheel cache, as the caller sees it')
    sp.add_argument('--container_wheel_dir', required=True, help='the wheel cache, as the build will see it '
                                                                '(absolute: it becomes a file:// URL)')
    sp.add_argument('--python', required=True, help='X.Y: the CPython the wheels were built for')
    return p.parse_args()


def main():
    a = parse()
    try:
        out = a.handler(a)
    except (ValueError, yaml.YAMLError, OSError) as e:
        sys.exit(f'altwheel {a.command}: {e}')
    print(out, end='')


if __name__ == '__main__':
    main()
