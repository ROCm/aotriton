# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stand-in for the PyYAML API python/altwheel.py uses, for hosts without python3-yaml
(the .ci/.tune build hosts, which run altwheel.py as a plain file):

    yaml.safe_load(stream_or_str)
    yaml.safe_dump(data, sort_keys=False)
    yaml.YAMLError

and for the yaml altwheel reads and writes, nothing more: block mappings and block
sequences whose scalars are all STRINGS, plain or 'single' or "double" quoted, and
comments. A plain scalar PyYAML would read as another type (true/yes/on, null, ~, a
number) must be quoted here; flow collections other than {} and [], anchors, tags,
block scalars, multi-line scalars, tabs and several documents are refused too. Anything
else is read exactly as PyYAML reads it, and a file outside the subset is an error,
never misread.

Delete this file, and the `except ImportError` in altwheel.py, once every host has PyYAML.
"""

import json
import re


class YAMLError(Exception):
    pass


def _refuse(what, lineno):
    return YAMLError(f'line {lineno}: {what} is not supported by this minimal YAML reader (install PyYAML)')


# What PyYAML's safe_load resolves to something other than a string.
_NOT_STRINGS = {'true', 'True', 'TRUE', 'false', 'False', 'FALSE', 'yes', 'Yes', 'YES', 'no', 'No', 'NO',
                'on', 'On', 'ON', 'off', 'Off', 'OFF', 'null', 'Null', 'NULL', '~'}
_NUMBER_RE = re.compile(
    r'[-+]?0b[01_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+'
    r'|[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9_]+(?:[eE][-+][0-9]+)?'
    r'|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)')


def _quote_end(text, lineno):
    """Index just past the quoted token <text> starts with."""
    q, i = text[0], 1
    while i < len(text):
        if text[i] == '\\' and q == '"':
            i += 1
        elif text[i] == q:
            if q == "'" and text[i + 1:i + 2] == "'":
                i += 1
            else:
                return i + 1
        i += 1
    raise YAMLError(f'line {lineno}: unterminated quoted scalar (one spanning lines is not supported; install PyYAML)')


def _scalar(text, lineno):
    """A value: a string; None if empty."""
    text = text.strip()
    if not text:
        return None
    if text[0] in '"\'':
        if _quote_end(text, lineno) != len(text):
            raise _refuse(f'text after the quoted scalar {text!r}', lineno)
        if text[0] == "'":
            return text[1:-1].replace("''", "'")
        try:
            return json.loads(text)
        except ValueError:
            raise _refuse(f'the escapes of {text}', lineno) from None
    if text in ('{}', '[]'):
        return {} if text == '{}' else []
    if text[0] in '[{&*!|>%@`':
        raise _refuse(f'a value starting with {text[0]!r}', lineno)
    if text in _NOT_STRINGS or _NUMBER_RE.fullmatch(text):
        raise _refuse(f'the unquoted {text!r}, which YAML reads as a boolean, null or number: write it in quotes', lineno)
    return text


def _split_key(text, lineno):
    """'key: value' -> (key, value text), or None if there is no mapping key."""
    if text[0] in '"\'':
        end = _quote_end(text, lineno)
        rest = text[end:]
        return (_scalar(text[:end], lineno), rest[1:]) if rest[:1] == ':' and rest[1:2] in ('', ' ') else None
    m = re.search(r': |:$', text)
    return (_scalar(text[:m.start()], lineno), text[m.end():]) if m else None


def _strip_comment(line):
    i = 0
    while i < len(line):
        if line[i] in '"\'' and (i == 0 or line[i - 1] in ' :-'):
            i = _quote_end(line[i:], 0) + i
            continue
        if line[i] == '#' and (i == 0 or line[i - 1] in ' \t'):
            return line[:i]
        i += 1
    return line


def _lines(text):
    out, raw_lines = [], text.splitlines()
    for lineno, raw in enumerate(raw_lines, 1):
        line = _strip_comment(raw.removeprefix('﻿')).rstrip()
        if not line.strip():
            continue
        if line.startswith('%') or line.strip() in ('---', '...') or line.startswith(('--- ', '... ')):
            if line.strip() == '---' and not out:
                continue            # one leading document marker
            raise _refuse('a directive or document marker', lineno)
        stripped = line.lstrip(' ')
        if stripped.startswith('\t') or '\t' in line[:len(line) - len(stripped)]:
            raise _refuse('a tab for indentation', lineno)
        out.append((len(line) - len(stripped), stripped, lineno))
    return out


def _is_dash(text):
    return text == '-' or text.startswith('- ')


class _Reader:
    def __init__(self, lines):
        self.lines, self.pos = lines, 0

    def peek(self):
        return self.lines[self.pos] if self.pos < len(self.lines) else None

    def block(self, indent):
        _, text, lineno = self.peek()
        if _is_dash(text):
            return self.sequence(indent)
        if _split_key(text, lineno) is None:
            raise _refuse('a multi-line or top-level plain scalar', lineno)
        return self.mapping(indent)

    def value(self, text, lineno, indent, same_indent_sequence):
        """The value of `key:` / `-`: inline text, or the block that follows."""
        nxt = self.peek()
        if text.strip():
            if nxt is not None and nxt[0] > indent:
                raise _refuse('a multi-line scalar', nxt[2])
            return _scalar(text, lineno)
        if nxt is not None and nxt[0] > indent:
            return self.block(nxt[0])
        if same_indent_sequence and nxt is not None and nxt[0] == indent and _is_dash(nxt[1]):
            return self.sequence(indent)           # `key:` followed by `- item` at the key's column
        return None

    def mapping(self, indent):
        out = {}
        while (line := self.peek()) is not None and line[0] == indent and not _is_dash(line[1]):
            _, text, lineno = line
            kv = _split_key(text, lineno)
            if kv is None:
                raise YAMLError(f'line {lineno}: expected "key: value"')
            self.pos += 1
            out[kv[0]] = self.value(kv[1], lineno, indent, True)
        if (line := self.peek()) is not None and line[0] > indent:
            raise YAMLError(f'line {line[2]}: bad indentation')
        return out

    def sequence(self, indent):
        out = []
        while (line := self.peek()) is not None and line[0] == indent and _is_dash(line[1]):
            _, text, lineno = line
            rest = text[1:].lstrip(' ')
            self.pos += 1
            if _is_dash(rest):
                raise _refuse('a sequence directly inside a sequence', lineno)
            if rest and _split_key(rest, lineno) is not None:
                # `- key: value`: the mapping continues on the following lines at the key's column
                self.pos -= 1
                self.lines[self.pos] = (indent + len(text) - len(rest), rest, lineno)
                out.append(self.mapping(indent + len(text) - len(rest)))
            else:
                out.append(self.value(rest, lineno, indent, False))
        return out


def safe_load(stream):
    lines = _lines(stream if isinstance(stream, str) else stream.read())
    if not lines:
        return None
    reader = _Reader(lines)
    result = reader.block(lines[0][0])
    if reader.peek() is not None:
        raise YAMLError(f'line {reader.peek()[2]}: bad indentation')
    return result


_PLAIN_RE = re.compile(r'[A-Za-z_./][A-Za-z0-9_./+-]*')


def _dump_str(value):
    # Plain only when no reader could take it for anything but this string.
    if _PLAIN_RE.fullmatch(value) and value not in _NOT_STRINGS and not _NUMBER_RE.fullmatch(value):
        return value
    return json.dumps(value)


def _dump(value, indent, out):
    pad = ' ' * indent
    if isinstance(value, (dict, list)) and not value:
        out.append(pad + ('{}' if isinstance(value, dict) else '[]'))
    elif isinstance(value, dict):
        for key, v in value.items():
            if not isinstance(key, str):
                raise YAMLError(f'cannot write the non-string key {key!r}')
            if isinstance(v, (dict, list)) and v:
                out.append(f'{pad}{_dump_str(key)}:')
                _dump(v, indent + 2, out)
            else:
                out.append(f'{pad}{_dump_str(key)}: {_dump_scalar(v)}')
    elif isinstance(value, list):
        for v in value:
            if isinstance(v, (dict, list)) and v:
                sub = []
                _dump(v, indent + 2, sub)
                out.append(f'{pad}- {sub[0].lstrip()}')
                out.extend(sub[1:])
            else:
                out.append(f'{pad}- {_dump_scalar(v)}')
    else:
        out.append(pad + _dump_scalar(value))


def _dump_scalar(value):
    if isinstance(value, (dict, list)):
        return '{}' if isinstance(value, dict) else '[]'
    if not isinstance(value, str):
        raise YAMLError(f'cannot write {value!r}: only strings')
    return _dump_str(value)


def safe_dump(data, sort_keys=False):
    """Block style, insertion order. Only strings, dicts and lists."""
    if sort_keys:
        raise YAMLError('sort_keys=True is not supported')
    out = []
    _dump(data, 0, out)
    return '\n'.join(out) + '\n'
