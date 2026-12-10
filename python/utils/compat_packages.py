# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stand-in for the one `packaging` API python/altwheel.py uses, for hosts
without python3-packaging (the .ci/.tune build hosts, which run altwheel.py as a
plain file):

    from packaging.requirements import Requirement, InvalidRequirement
    req = Requirement(text)       # raises InvalidRequirement
    req.name, req.url, str(req.specifier), req.marker (None or printable)

Only that is matched, and only as far as altwheel needs. The direct-reference
form (`name @ URL [; marker]`) is parsed exactly, because origin/ref/sha come
from the URL. An index requirement (`name[extras] <op><version>,... [; marker]`)
is only checked for its shape: the name, and that a specifier starts with a
comparison operator. The specifier and the marker are passed on unvalidated for
pip to judge when it installs, and a warning says so once per process.

Delete this file, and the `except ImportError` in altwheel.py, once every host
has `packaging`.
"""

import re
import sys

_NAME = r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?'
_REQ_RE = re.compile(rf'(?P<name>{_NAME})\s*(?P<extras>\[[^\]]*\])?\s*(?P<rest>.*)', re.S)
_SPEC_START_RE = re.compile(r'\(?\s*(?:===|==|~=|!=|<=|>=|<|>)')
_URL_RE = re.compile(r'(\S+)\s*(?:;\s*(.*))?', re.S)
_SCHEME_RE = re.compile(r'[A-Za-z][^\s:/]*:')   # git+git@h:o/r must get as far as the scp check
_warned = False


class InvalidRequirement(ValueError):
    pass


class Requirement:
    def __init__(self, text: str):
        global _warned
        m = _REQ_RE.fullmatch(text.strip())
        if m is None:
            raise InvalidRequirement(f'expected a name in {text!r}')
        self.name = m['name']
        self.url = None
        self.specifier = ''
        self.marker = None
        rest = m['rest'].strip()
        if rest.startswith('@'):
            um = _URL_RE.fullmatch(rest[1:].strip())
            if um is None or _SCHEME_RE.match(um[1]) is None:
                raise InvalidRequirement(f'expected a URL after "@" in {text!r}')
            self.url = um[1]
            self.marker = (um[2] or '').strip() or None
            return
        spec, _, marker = rest.partition(';')
        spec, marker = spec.strip(), marker.strip()
        if spec and _SPEC_START_RE.match(spec) is None:
            raise InvalidRequirement(f'expected a version specifier or "@ URL" after the name in {text!r}')
        self.specifier = spec
        self.marker = marker or None
        if (spec or marker) and not _warned:
            _warned = True   # once per process, and only when something was left unchecked
            print(f'altwheel: the packaging module is not available; the specifier or marker of '
                  f'{text!r} is left for pip to validate', file=sys.stderr)
