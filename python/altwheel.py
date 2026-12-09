# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parse the resolved altwheel config (docs/AltWheelExample.yaml), and the
PEP 508 requirement strings that name a dependency's source.

The one parser of both: codegen/root.py imports it, CMakeLists.txt runs it as
`python -m aotriton.altwheel`, and the .ci/.tune shell scripts run this file
directly (`python3 python/altwheel.py ...`) on hosts where `aotriton` is not
installed. So the readers cannot disagree on what an entry means.

Keep it ONE self-contained file: no relative imports, and nothing but the
standard library at import time (PyYAML is imported inside load(), `packaging`
in a try). Without `packaging` a stdlib fallback parses the same grammar; see
parse_requirement().
"""

import argparse
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import PurePath

try:
    from packaging.requirements import Requirement, InvalidRequirement
except ImportError:  # hosts without python3-packaging; see _parse_loose()
    Requirement = None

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
    # False when the fallback parser accepted a specifier/marker it does not
    # understand and left it to pip.
    checked: bool = True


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
_NAME = r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?'
_LOOSE_RE = re.compile(rf'(?P<name>{_NAME})\s*(?P<extras>\[[^\]]*\])?\s*(?P<rest>.*)', re.S)
_SPEC_START_RE = re.compile(r'\(?\s*(?:===|==|~=|!=|<=|>=|<|>)')
_URL_START_RE = re.compile(r'[A-Za-z][^\s:/]*:')   # a scheme; git+git@h:o/r must reach the scp check
_warned_loose = False


def _use_packaging() -> bool:
    return Requirement is not None and not os.environ.get('ALTWHEEL_FORCE_FALLBACK')


def _parse_loose(text: str) -> ParsedRequirement:
    """Fallback for hosts without `packaging`: a stdlib subset parser.

    The direct-reference form (`name @ URL [; marker]`) is parsed exactly,
    because origin/ref/sha come from the URL. An index requirement
    (`name[extras] <op><version>,... [; marker]`) is only checked for its shape:
    the name, and that a specifier starts with a comparison operator. The
    specifier and the marker are passed on unvalidated for pip to judge when it
    installs, and `checked` says so.
    """
    m = _LOOSE_RE.fullmatch(text.strip())
    if m is None:
        raise ValueError(f'invalid PEP 508 requirement {text!r}: expected a name')
    rest = m['rest'].strip()
    if rest.startswith('@'):
        body = rest[1:].strip()
        um = re.fullmatch(r'(\S+)\s*(?:;\s*(.*))?', body, re.S)
        if um is None or _URL_START_RE.match(um[1]) is None:
            raise ValueError(f'invalid PEP 508 requirement {text!r}: expected a URL after "@"')
        return ParsedRequirement(m['name'], um[1], None, (um[2] or '').strip() or None)
    spec, _, marker = rest.partition(';')
    spec, marker = spec.strip(), marker.strip()
    if spec and _SPEC_START_RE.match(spec) is None:
        raise ValueError(f'invalid PEP 508 requirement {text!r}: expected a version '
                         f'specifier or "@ URL" after the name')
    global _warned_loose
    if (spec or marker) and not _warned_loose:
        # Once per process, and only when something was actually left unchecked.
        _warned_loose = True
        print('altwheel: the packaging module is not available; the specifier or marker of '
              f'{text!r} is left for pip to validate', file=sys.stderr)
    return ParsedRequirement(m['name'], None, spec or None, marker or None, checked=not (spec or marker))


def parse_requirement(text: str) -> ParsedRequirement:
    """One PEP 508 requirement. Raises ValueError with the reason."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'invalid PEP 508 requirement {text!r}: empty')
    if not _use_packaging():
        return _parse_loose(text)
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
    import yaml
    with open(path) as f:
        return yaml.load(f, Loader=yaml.Loader) or {}


_REQUIREMENT_FIELDS = ['name', 'url', 'specifier', 'marker', 'origin', 'ref', 'sha']
_VENV_FIELDS = ['mode', 'value']
_SOURCE_FIELDS = ['commit', 'origin', 'pat_environ', 'requirement']


def parse():
    p = argparse.ArgumentParser(description='Read the resolved altwheel config, or one requirement. '
                                            'Without --venv, print every venv name as a CMake list.')
    p.add_argument('config', nargs='?', default=None, help='resolved altwheel YAML')
    p.add_argument('--venv', default=None, help='print one field of this venv entry')
    p.add_argument('--requirement', default=None,
                   help='a PEP 508 requirement instead of a config; without --field or '
                        '--is_git, only validate it')
    p.add_argument('--source_entry', default=None,
                   help='a venvs.<name> entry of the SOURCE format, as JSON (yq -o=json -I=0); '
                        'needs --field commit, origin, pat_environ or requirement (empty if not '
                        'applicable). Errors on an invalid entry.')
    p.add_argument('--warn', action='store_true', help='with --source_entry: show deprecation warnings')
    p.add_argument('--field', choices=sorted(set(_VENV_FIELDS + _REQUIREMENT_FIELDS + _SOURCE_FIELDS)), default=None,
                   help='venv entry: mode or value (default value). requirement: name, url, '
                        'specifier, marker, or for a git+ one origin, ref, sha (empty if absent)')
    p.add_argument('--is_git', action='store_true',
                   help='with --requirement: exit status 0 iff it is a git+ direct reference')
    args = p.parse_args()
    given = [x for x in (args.config, args.requirement, args.source_entry) if x is not None]
    if len(given) != 1:
        p.error('give exactly one of a config file, --requirement or --source_entry')
    if args.source_entry is not None:
        if args.field not in _SOURCE_FIELDS:
            p.error(f'--source_entry needs --field {"/".join(_SOURCE_FIELDS)}')
    elif args.field in ('commit', 'pat_environ', 'requirement') or args.warn:
        p.error('--warn and the fields commit, pat_environ, requirement need --source_entry')
    if args.config is not None and (args.is_git or args.field in _REQUIREMENT_FIELDS):
        p.error('--is_git and the requirement fields need --requirement')
    if args.requirement is not None and (args.venv is not None or args.field in _VENV_FIELDS):
        p.error('--venv, mode and value need a config file')
    return args


def _main_source_entry(args):
    try:
        raw = json.loads(args.source_entry)
        with warnings.catch_warnings():
            warnings.simplefilter('default' if args.warn else 'ignore')
            entry = parse_source_entry(raw)
    except (ValueError, TypeError) as e:   # json.JSONDecodeError is a ValueError
        sys.exit(str(e))
    print(getattr(entry, args.field), end='')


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


def main():
    args = parse()
    if args.requirement is not None:
        _main_requirement(args)
        return
    if args.source_entry is not None:
        _main_source_entry(args)
        return
    warnings.simplefilter('default')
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
