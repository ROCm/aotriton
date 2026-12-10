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
utils/compat_yaml.py stand in for the part of their API used here; this file has one
code path.
"""

import argparse
import hashlib
import importlib
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePath


def _compat(name):
    """utils/<name>.py, as `aotriton.utils.<name>` when installed, else as a plain
    script run from python/ (whose directory is then sys.path[0])."""
    return importlib.import_module(f'{__package__}.utils.{name}' if __package__ else f'utils.{name}')


try:
    from packaging.requirements import Requirement, InvalidRequirement
except ImportError:
    Requirement, InvalidRequirement = (lambda m: (m.Requirement, m.InvalidRequirement))(_compat('compat_packages'))
try:
    import yaml
except ImportError:
    yaml = _compat('compat_yaml')

PYTHON_PREFIX = 'python:'
PEP508_PREFIX = 'pep508:'

# Names become directories (altvenvs/<name>) and a CMake list.
_NAME_RE = re.compile(r'[A-Za-z0-9_.+-]+')


@dataclass(frozen=True)
class VenvEntry:
    name: str
    # 'requirement': value is a PEP 508 requirement ("triton @ file:///abs/x.whl",
    #                "triton==3.9.0", ...); pip-installed into a fresh venv.
    # 'python': value is an existing interpreter; nothing is installed.
    mode: str
    value: str


@dataclass(frozen=True)
class ParsedRequirement:
    name: str
    url: str | None         # the direct reference after '@', if any
    specifier: str | None   # e.g. '==3.9.0'
    marker: str | None


@dataclass(frozen=True)
class GitRequirement:
    name: str
    origin: str             # clone URL: the git+ URL without the git+ prefix, the @ref and the #fragment
    ref: str                # branch, tag or commit: what to fetch
    sha: str | None         # the commit: '#<sha1>' fragment, else the ref itself if it is 40 hex digits

    @property
    def ref_is_sha(self) -> bool:
        return _SHA_RE.fullmatch(self.ref) is not None


_SHA_RE = re.compile(r'[0-9a-fA-F]{40}')
def parse_requirement(text: str) -> ParsedRequirement:
    """One PEP 508 requirement. Raises ValueError with the reason."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'invalid PEP 508 requirement {text!r}: empty')
    try:
        req = Requirement(text)
    except InvalidRequirement as e:
        raise ValueError(f'invalid PEP 508 requirement {text!r}: {e}') from e
    return ParsedRequirement(req.name,
                             req.url,
                             str(req.specifier) or None,
                             str(req.marker) if req.marker is not None else None)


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


def _deprecated(message):
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def parse_entry(name, raw) -> VenvEntry:
    """One venvs.<name> entry of the resolved config.

    `python:<interpreter>`, or a PEP 508 requirement. Pre-PEP 508 spellings
    still read, with a DeprecationWarning: a bare `<path>.whl` and the
    `pep508:<requirement>` prefix.
    """
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f'altwheel venv name {name!r} must match {_NAME_RE.pattern}')
    if not isinstance(raw, str):
        raise ValueError(f'altwheel venv {name!r}: expected a string, got {raw!r}')
    if raw.startswith(PYTHON_PREFIX):
        python = raw[len(PYTHON_PREFIX):]
        # The two readers run in different directories, so relative is ambiguous.
        if not PurePath(python).is_absolute():
            raise ValueError(f'altwheel venv {name!r}: {PYTHON_PREFIX} needs an absolute '
                             f'interpreter path, got {python!r}')
        return VenvEntry(name, 'python', python)
    legacy_prefix = raw.startswith(PEP508_PREFIX)
    text = raw[len(PEP508_PREFIX):].strip() if legacy_prefix else raw.strip()
    try:
        req = parse_requirement(text)
    except ValueError as e:
        if not legacy_prefix and text.endswith('.whl'):
            _deprecated(f'altwheel venv {name!r}: a bare wheel path is deprecated, write '
                        f'"triton @ file://<absolute path>"')
            return VenvEntry(name, 'requirement', text)
        if legacy_prefix:
            raise ValueError(f'altwheel venv {name!r}: {e}') from e
        raise ValueError(f'altwheel venv {name!r}: expected a PEP 508 requirement '
                         f'(e.g. "triton @ file:///abs/x.whl" or "triton==3.9.0") or '
                         f'"{PYTHON_PREFIX}<interpreter>", got {raw!r}: {e}') from e
    if legacy_prefix:
        _deprecated(f'altwheel venv {name!r}: the "{PEP508_PREFIX}" prefix is deprecated, '
                    f'write the requirement bare')
    elif req.url is None and text.endswith('.whl'):
        # A wheel file name is also a valid requirement name: a path, not a pin.
        _deprecated(f'altwheel venv {name!r}: a bare wheel path is deprecated, write '
                    f'"triton @ file://<absolute path>"')
    if req.url is not None and req.url.startswith('file:') and not req.url.startswith(('file:///', 'file://localhost/')):
        raise ValueError(f'altwheel venv {name!r}: a file: URL needs an absolute path '
                         f'(file:///...), got {req.url!r}')
    return VenvEntry(name, 'requirement', text)


def parse_venvs(d: dict) -> dict[str, VenvEntry]:
    venvs = d.get('venvs') or {}
    return {name: parse_entry(name, raw) for name, raw in venvs.items()}


# --- the source format (.ci/AltWheelExample.yaml), read before any wheel exists ---

_SOURCE_KEYS = ('pep508', 'pat_environ', 'hash', 'origin')


@dataclass(frozen=True)
class SourceEntry:
    """What the wheel-building scripts need to know about one source entry.

    Exactly one of `commit` and `requirement` is set (both empty for an absent
    entry): a Triton commit to build from `origin`, or a requirement for
    `pip wheel` to fetch or build.
    """
    commit: str = ''
    origin: str = ''
    pat_environ: str = ''
    requirement: str = ''


def parse_source_entry(raw, name=None) -> SourceEntry:
    """One venvs.<name> entry of the source format.

    - a PEP 508 string: `triton @ git+<origin>@<ref>#<sha1>` (built from that
      commit) or any other requirement (`triton==3.9.0`, fetched by pip);
    - a map `{pep508: <requirement>, pat_environ: <ENV VAR>}`; pat_environ names
      the variable holding a GitHub PAT for a git+ origin;
    - deprecated, still read: a bare 40-digit commit hash, and the map
      `{hash, origin, pat_environ}`.

    A git+ entry must pin the commit (`@<sha1>` or `#<sha1>`): the wheel cache
    is keyed on it, so it has to be known before the mirror is touched.
    """
    if raw is None:
        return SourceEntry()
    where = f'altwheel venv {name!r}' if name else 'altwheel source entry'
    if isinstance(raw, str):
        raw = {'pep508': raw}
        if _SHA_RE.fullmatch(raw['pep508'].strip()):
            raw = {'hash': raw['pep508'].strip()}
    if not isinstance(raw, dict):
        raise ValueError(f'{where}: expected a requirement string or a map, got {raw!r}')
    unknown = sorted(set(raw) - set(_SOURCE_KEYS))
    if unknown:
        raise ValueError(f'{where}: unknown key(s) {unknown}; expected {list(_SOURCE_KEYS)}')
    pat_environ = raw.get('pat_environ') or ''
    if 'pep508' in raw:
        if 'hash' in raw or 'origin' in raw:
            raise ValueError(f'{where}: "pep508" cannot be combined with "hash"/"origin"; '
                             f'the requirement carries both')
        text = raw['pep508']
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
    commit = raw.get('hash') or ''
    if not isinstance(commit, str) or not commit or re.search(r'\s', commit):
        raise ValueError(f'{where}: expected "pep508", or the deprecated "hash"')
    origin = raw.get('origin') or ''
    _deprecated(f'{where}: "hash"/"origin" is deprecated, write '
                f'"triton @ git+{origin or "<origin>"}@{commit}"')
    return SourceEntry(commit=commit, origin=origin, pat_environ=pat_environ)


def load(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


# --- the source format as a whole: effective default, plan, resolve ---

def abi_glob(pyver) -> str:
    """Wheel file names embed the CPython ABI tag as cp<major><minor>: 3.12 -> cp312."""
    return 'cp' + pyver.replace('.', '')


def cached_wheel(wheel_dir, commit, pyver) -> str:
    """The built wheel for <commit> AND <pyver>'s ABI in <wheel_dir>, or ''. The cache can
    hold wheels for several Python versions: matching on the commit alone could pick an
    ABI-incompatible one."""
    hits = sorted(Path(wheel_dir).glob(f'triton-*+*{commit[:8]}*{abi_glob(pyver)}*.whl'))
    return str(hits[0]) if hits else ''


def requirement_index(wheel_dir, requirement, pyver) -> Path:
    """Where the name of the wheel `pip wheel` fetched for <requirement> is recorded: a
    requirement like triton>=3.9 does not determine the file name."""
    digest = hashlib.sha256(f'{requirement}\n{pyver}\n'.encode()).hexdigest()[:16]
    return Path(wheel_dir) / f'pep508-{digest}.txt'


def fetched_wheel(wheel_dir, requirement, pyver) -> str:
    index = requirement_index(wheel_dir, requirement, pyver)
    if not index.is_file():
        return ''
    wheel = Path(wheel_dir) / index.read_text().strip()
    return str(wheel) if wheel.is_file() else ''


def read_source(path=None) -> dict:
    """A source-format yaml (or an empty one) with a `venvs` mapping."""
    d = load(path) if path else {}
    if d.get('venvs') is None:
        d['venvs'] = {}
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
        if not _NAME_RE.fullmatch(str(name)):
            raise ValueError(f'altwheel venv name {name!r} must match {_NAME_RE.pattern}')
        parse_source_entry(raw, name)
    return d


@dataclass(frozen=True)
class PlanItem:
    key: str
    commit: str          # a git+ entry: the commit to build ...
    origin: str          # ... from this clone URL ('' for the caller's default) ...
    pat_environ: str     # ... with the PAT in this environment variable ('' for none)
    requirement: str     # any other entry: what `pip wheel` fetches
    wheel: str           # the cached wheel, '' if none
    index: str           # for a requirement: the file recording the fetched wheel's name
    todo: bool           # build/fetch it: not cached, and the first entry to ask for it


def plan_source(d, wheel_dir, pyver) -> list[PlanItem]:
    """What each venvs.* entry needs, in file order. One entry of several naming the same
    commit (or requirement) is `todo`, not all of them."""
    items, seen = [], set()
    for key, raw in d['venvs'].items():
        entry = parse_source_entry(raw, key)
        if entry.commit:
            wheel, index, identity = cached_wheel(wheel_dir, entry.commit, pyver), '', ('commit', entry.commit)
        else:
            wheel = fetched_wheel(wheel_dir, entry.requirement, pyver)
            index = str(requirement_index(wheel_dir, entry.requirement, pyver))
            identity = ('requirement', entry.requirement)
        items.append(PlanItem(key, entry.commit, entry.origin, entry.pat_environ, entry.requirement,
                              wheel, index, not wheel and identity not in seen))
        seen.add(identity)
    return items


def resolve_source(d, wheel_dir, container_wheel_dir, pyver) -> dict:
    """Rewrite every entry into the resolved format: `triton @ file://<container_wheel_dir>/<wheel>`.
    codegen reads only that form; a git+ requirement would make pip build Triton from source."""
    if not container_wheel_dir.startswith('/'):
        raise ValueError(f'the wheel directory must be absolute (it becomes a file:// URL), got {container_wheel_dir!r}')
    if 'default' not in d['venvs']:
        raise ValueError('no venvs.default (see make_effective)')
    for item in plan_source(d, wheel_dir, pyver):
        if not item.wheel:
            what = f'commit {item.commit[:8]}' if item.commit else f'requirement {item.requirement}'
            raise ValueError(f'no wheel found for altwheel venv {item.key!r} ({what}, python {pyver}) in {wheel_dir}')
        d['venvs'][item.key] = f'triton @ file://{container_wheel_dir.rstrip("/")}/{Path(item.wheel).name}'
    return d


# --- command line ---

_REQUIREMENT_FIELDS = ['name', 'url', 'specifier', 'marker', 'origin', 'ref', 'sha']
_VENV_FIELDS = ['mode', 'value']
# `--plan` prints one line per entry: PlanItem's fields, in order, joined by this
# (non-whitespace, so `read` keeps empty fields) character; todo is 1 or 0.
PLAN_SEPARATOR = '\x1f'


def parse():
    p = argparse.ArgumentParser(description='Read the resolved altwheel config, one requirement, or the '
                                            'source format. Without --venv, print every venv name as a CMake list.')
    p.add_argument('config', nargs='?', default=None, help='resolved altwheel YAML')
    p.add_argument('--venv', default=None, help='print one field of this venv entry')
    p.add_argument('--requirement', default=None,
                   help='a PEP 508 requirement instead of a config; without --field or '
                        '--is_git, only validate it')
    p.add_argument('--field', choices=_VENV_FIELDS + _REQUIREMENT_FIELDS, default=None,
                   help='venv entry: mode or value (default value). requirement: name, url, '
                        'specifier, marker, or for a git+ one origin, ref, sha (empty if absent)')
    p.add_argument('--is_git', action='store_true',
                   help='with --requirement: exit status 0 iff it is a git+ direct reference')
    p.add_argument('--make_effective', action='store_true',
                   help='source format: write --out, a copy of --source (or an empty yaml) with venvs.default '
                        'set to --override, else its own, else --fallback')
    p.add_argument('--source', default=None, help='with --make_effective: the source yaml, if any')
    p.add_argument('--out', default=None, help='with --make_effective: where to write')
    p.add_argument('--override', default=None, help='with --make_effective: the default requirement to force')
    p.add_argument('--fallback', default=None, help='with --make_effective: the default if the yaml has none')
    p.add_argument('--plan', default=None, metavar='YAML',
                   help='source format: print what each entry needs (see PlanItem), needs --wheel_dir and --python')
    p.add_argument('--resolve', default=None, metavar='YAML',
                   help='source format: rewrite YAML in place to the resolved format, needs --wheel_dir, '
                        '--container_wheel_dir and --python')
    p.add_argument('--wheel_dir', default=None, help='the wheel cache, as the caller sees it')
    p.add_argument('--container_wheel_dir', default=None, help='the wheel cache, as the build will see it')
    p.add_argument('--python', default=None, help='X.Y: the CPython the wheels must be built for')
    args = p.parse_args()
    modes = [x for x in (args.config, args.requirement, args.plan, args.resolve) if x is not None]
    modes += [args.make_effective] if args.make_effective else []
    if len(modes) != 1:
        p.error('give exactly one of a config file, --requirement, --make_effective, --plan or --resolve')
    if args.config is not None and (args.is_git or args.field in _REQUIREMENT_FIELDS):
        p.error('--is_git and the requirement fields need --requirement')
    if args.requirement is not None and (args.venv is not None or args.field in _VENV_FIELDS):
        p.error('--venv, mode and value need a config file')
    if args.make_effective and not args.out:
        p.error('--make_effective needs --out')
    if args.plan is not None and not (args.wheel_dir and args.python):
        p.error('--plan needs --wheel_dir and --python')
    if args.resolve is not None and not (args.wheel_dir and args.container_wheel_dir and args.python):
        p.error('--resolve needs --wheel_dir, --container_wheel_dir and --python')
    return args


def _main_requirement(args):
    try:
        req = parse_requirement(args.requirement)
        if args.is_git:
            sys.exit(0 if req.url is not None and req.url.startswith('git+') else 1)
        if args.field in ('origin', 'ref', 'sha'):
            value = getattr(parse_git_requirement(args.requirement), args.field)
        elif args.field is not None:
            value = getattr(req, args.field)
        else:
            value = None
    except ValueError as e:
        sys.exit(str(e))
    print(value or '', end='')


def _main_source(args):
    path = args.plan or args.resolve or args.source
    try:
        d = read_source(path)
        if args.make_effective:
            with open(args.out, 'w') as f:
                yaml.safe_dump(make_effective(d, args.override, args.fallback), f, sort_keys=False)
        elif args.plan is not None:
            for item in plan_source(d, args.wheel_dir, args.python):
                print(PLAN_SEPARATOR.join([item.key, item.commit, item.origin, item.pat_environ, item.requirement,
                                           item.wheel, item.index, '1' if item.todo else '0']))
        else:
            with open(args.resolve, 'w') as f:
                yaml.safe_dump(resolve_source(d, args.wheel_dir, args.container_wheel_dir, args.python), f,
                               sort_keys=False)
    except (ValueError, yaml.YAMLError, OSError) as e:
        sys.exit(f'{path or args.out}: {e}')


def main():
    args = parse()
    warnings.simplefilter('default')
    if args.requirement is not None:
        _main_requirement(args)
        return
    if args.make_effective or args.plan is not None or args.resolve is not None:
        _main_source(args)
        return
    try:
        venvs = parse_venvs(load(args.config))
    except ValueError as e:
        sys.exit(f'{args.config}: {e}')
    if args.venv is None:
        print(';'.join(venvs), end='')
        return
    if args.venv not in venvs:
        sys.exit(f'{args.config}: no venvs.{args.venv} entry')
    print(getattr(venvs[args.venv], args.field or 'value'), end='')


if __name__ == '__main__':
    main()
