# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stand-in for the PyYAML API python/altwheel.py uses, for hosts without
python3-yaml (the .ci/.tune build hosts, which run altwheel.py as a plain file):

    yaml.safe_load(stream_or_str)
    yaml.safe_dump(data, stream=None, sort_keys=False)
    yaml.YAMLError

Only that is matched, over the subset the altwheel yamls use: block mappings and
sequences, plain / 'single' / "double" quoted scalars, flow {a: b} and [a, b],
comments. Anything else (anchors, aliases, tags, block scalars `|` `>`, multi-line
plain scalars, tabs, several documents, `? ` keys, hex/octal/inf/nan numbers) is
REFUSED with a YAMLError: a subset parser that silently misreads a file is worse
than a missing package. Scalars resolve as PyYAML's safe_load resolves them
(YAML 1.1: yes/no/on/off are booleans).

Delete this file, and the `except ImportError` in altwheel.py, once every host
has PyYAML.
"""

import json
import re


class YAMLError(Exception):
    pass


def _unsupported(what, lineno):
    return YAMLError(f'line {lineno}: {what} is not supported by this minimal YAML reader '
                     f'(install PyYAML)')


_BOOL = {'true': True, 'false': False, 'yes': True, 'no': False, 'on': True, 'off': False}
_INT_RE = re.compile(r'[-+]?(?:0|[1-9][0-9]*)')
_FLOAT_RE = re.compile(r'[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?')
# integers PyYAML resolves that we do not: 0x1F, 0o17, 0b1, 0755, 1_000, 1:30 (sexagesimal)
_NUMBERISH_RE = re.compile(r'[-+]?(?:0[0-9xXoObB_][0-9a-fA-F_]*|[0-9][0-9_]*_[0-9_]*|[0-9]+(?::[0-5]?[0-9])+(?:\.[0-9_]*)?)')
_SPECIAL_RE = re.compile(r'[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)')


def _plain(text, lineno):
    if text in ('', '~') or text.lower() == 'null':
        return None
    if text.lower() in _BOOL:
        return _BOOL[text.lower()]
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    if _SPECIAL_RE.fullmatch(text) or _NUMBERISH_RE.fullmatch(text):
        raise _unsupported(f'the number-like scalar {text!r}', lineno)
    if text[0] in '&*!|>%@`' or text.startswith(('? ', '--- ')) or text == '---':
        raise _unsupported(f'a scalar starting with {text[0]!r}', lineno)
    return text


_ESCAPES = {'0': '\0', 'a': '\a', 'b': '\b', 't': '\t', '\t': '\t', 'n': '\n', 'v': '\v', 'f': '\f', 'r': '\r',
            'e': '\x1b', ' ': ' ', '"': '"', '/': '/', '\\': '\\', 'N': '\x85', '_': '\xa0',
            'L': '\u2028', 'P': '\u2029'}
_HEX_ESCAPES = {'x': 2, 'u': 4, 'U': 8}


def _quoted(text, lineno):
    """text starts with a quote and ends at the matching one."""
    if text[0] == "'":
        if len(text) < 2 or text[-1] != "'":
            raise YAMLError(f'line {lineno}: unterminated quoted scalar (a quoted scalar spanning lines is not supported; install PyYAML)')
        return text[1:-1].replace("''", "'")
    if len(text) < 2 or text[-1] != '"':
        raise YAMLError(f'line {lineno}: unterminated quoted scalar (a quoted scalar spanning lines is not supported; install PyYAML)')
    body, out, i = text[1:-1], [], 0
    while i < len(body):
        c = body[i]
        if c != '\\':
            out.append(c)
            i += 1
            continue
        i += 1
        e = body[i:i + 1]
        if e in _ESCAPES:
            out.append(_ESCAPES[e])
            i += 1
        elif e in _HEX_ESCAPES:
            digits = body[i + 1:i + 1 + _HEX_ESCAPES[e]]
            try:
                out.append(chr(int(digits, 16)))
            except ValueError:
                raise YAMLError(f'line {lineno}: bad escape \\{e}{digits}') from None
            i += 1 + _HEX_ESCAPES[e]
        else:
            raise _unsupported(f'the escape \\{e}', lineno)
    return ''.join(out)


def _scan(text, stops, lineno, start=0):
    """Index of the first char of `stops` at nesting depth 0 and outside quotes, or len."""
    depth, quote, i = 0, None, start
    while i < len(text):
        c = text[i]
        if quote:
            if c == '\\' and quote == '"':
                i += 1
            elif c == quote:
                if quote == "'" and text[i + 1:i + 2] == "'":
                    i += 1
                else:
                    quote = None
        elif c in '\'"' and (i == start or text[i - 1] in ' ,[{:'):
            quote = c
        elif c in '[{':
            depth += 1
        elif c in ']}':
            depth -= 1
        elif depth == 0 and c in stops:
            return i
        i += 1
    if quote:
        raise YAMLError(f'line {lineno}: unterminated quoted scalar (a quoted scalar spanning lines is not supported; install PyYAML)')
    return len(text)


def _scalar(text, lineno):
    text = text.strip()
    if text[:1] in ('"', "'"):
        return _quoted(text, lineno)
    if text[:1] in ('[', '{'):
        return _flow(text, lineno)
    return _plain(text, lineno)


def _split_key(text, lineno):
    """'key: value' -> (key, value-text), or None if there is no mapping key."""
    i = 0
    while True:
        i = _scan(text, ':', lineno, i)
        if i >= len(text):
            return None
        if i + 1 == len(text) or text[i + 1] == ' ':
            return _scalar(text[:i], lineno), text[i + 1:].strip()
        i += 1


def _flow(text, lineno):
    if text[0] == '[':
        if text[-1] != ']':
            raise _unsupported('a flow sequence spanning lines', lineno)
        inner = text[1:-1]
    else:
        if text[-1] != '}':
            raise _unsupported('a flow mapping spanning lines', lineno)
        inner = text[1:-1]
    items, pos = [], 0
    while inner[pos:].strip():
        end = _scan(inner, ',', lineno, pos)
        items.append(inner[pos:end].strip())
        pos = end + 1
    if text[0] == '[':
        return [_scalar(i, lineno) for i in items]
    out = {}
    for item in items:
        kv = _split_key(item, lineno)
        if kv is None:
            raise _unsupported(f'the flow mapping entry {item!r}', lineno)
        out[kv[0]] = _scalar(kv[1], lineno) if kv[1] else None
    return out


def _strip_comment(line):
    quote, skip = None, False
    for i, c in enumerate(line):
        if skip:
            skip = False
        elif quote:
            if c == '\\' and quote == '"':
                skip = True     # the escaped character cannot close the quote
            elif c == quote:
                if quote == "'" and line[i + 1:i + 2] == "'":
                    skip = True     # '' is an escaped quote, not the end
                else:
                    quote = None
        elif c in '\'"' and (i == 0 or line[i - 1] in ' ,[{:-'):
            quote = c
        elif c == '#' and (i == 0 or line[i - 1] in ' \t'):
            return line[:i]
    return line


def _lines(text):
    out = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        if raw.startswith('﻿'):
            raw = raw[1:]
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        if line.startswith('%'):
            raise _unsupported('a directive', lineno)
        if line.strip() in ('---', '...') or line.startswith(('--- ', '... ')):
            if line.strip() == '---' and not out:
                continue            # one leading document marker
            if line.strip() == '...' and lineno == len(text.splitlines()):
                continue            # and one trailing one, which PyYAML writes after a bare scalar
            raise _unsupported('a document marker (several documents)', lineno)
        stripped = line.lstrip(' ')
        if stripped.startswith('\t') or '\t' in line[:len(line) - len(stripped)]:
            raise _unsupported('a tab for indentation', lineno)
        out.append((len(line) - len(stripped), stripped, lineno))
    return out


class _Reader:
    def __init__(self, lines):
        self.lines = lines
        self.pos = 0

    def peek(self):
        return self.lines[self.pos] if self.pos < len(self.lines) else None

    def block(self, indent):
        indent_, text, lineno = self.peek()
        if indent_ != indent:
            raise YAMLError(f'line {lineno}: bad indentation')
        if text == '-' or text.startswith('- '):
            return self.sequence(indent)
        if _split_key(text, lineno) is None:
            raise _unsupported('a multi-line or top-level plain scalar', lineno)
        return self.mapping(indent)

    def value(self, text, lineno, parent_indent, allow_same_indent_sequence):
        """The value of `key:` / `-`: inline text, or the block that follows."""
        if text:
            if text[0] in '&*!|>':
                raise _unsupported(f'a value starting with {text[0]!r}', lineno)
            nxt = self.peek()
            if nxt is not None and nxt[0] > parent_indent:
                raise _unsupported('a multi-line scalar', nxt[2])
            return _scalar(text, lineno)
        nxt = self.peek()
        if nxt is None:
            return None
        if nxt[0] > parent_indent:
            return self.block(nxt[0])
        if allow_same_indent_sequence and nxt[0] == parent_indent and (nxt[1] == '-' or nxt[1].startswith('- ')):
            return self.sequence(parent_indent)
        return None

    def mapping(self, indent):
        out = {}
        while (line := self.peek()) is not None and line[0] == indent:
            _, text, lineno = line
            if text == '-' or text.startswith('- '):
                break
            if text.startswith('? '):
                raise _unsupported('a complex mapping key', lineno)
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
        while (line := self.peek()) is not None and line[0] == indent and (line[1] == '-' or line[1].startswith('- ')):
            _, text, lineno = line
            rest = text[1:].lstrip(' ')
            self.pos += 1
            if not rest:
                out.append(self.value('', lineno, indent, False))
            elif rest == '-' or rest.startswith('- '):
                # `- - x`: a sequence inside the item, at the inner dash's column
                col = indent + (len(text) - len(rest))
                self.pos -= 1
                self.lines[self.pos] = (col, rest, lineno)
                out.append(self.sequence(col))
            elif _split_key(rest, lineno) is not None and rest[0] not in '[{"\'':
                # `- key: value`: the mapping continues on following lines at the key's column
                col = indent + (len(text) - len(rest))
                self.pos -= 1
                self.lines[self.pos] = (col, rest, lineno)
                out.append(self.mapping(col))
            else:
                out.append(self.value(rest, lineno, indent, False))
        return out


def safe_load(stream):
    text = stream if isinstance(stream, str) else stream.read()
    lines = _lines(text)
    if not lines:
        return None
    reader = _Reader(lines)
    if len(lines) == 1 and lines[0][0] == 0 and _split_key(lines[0][1], lines[0][2]) is None \
            and not lines[0][1].startswith('- '):
        return _scalar(lines[0][1], lines[0][2])
    result = reader.block(lines[0][0])
    if reader.peek() is not None:
        raise YAMLError(f'line {reader.peek()[2]}: bad indentation')
    return result


# --- dump ---

_SAFE_PLAIN_RE = re.compile(r'[A-Za-z_./][A-Za-z0-9_./+-]*')


def _dump_scalar(value):
    if value is None:
        return 'null'
    if value is True:
        return 'true'
    if value is False:
        return 'false'
    if isinstance(value, float) and (value != value or value in (float('inf'), float('-inf'))):
        raise YAMLError(f'cannot dump {value!r}')   # would read back as a string
    if isinstance(value, (int, float)):
        return repr(value)
    if not isinstance(value, str):
        raise YAMLError(f'cannot dump {type(value).__name__}')
    # Plain only when no reader could take it for anything but this string.
    if _SAFE_PLAIN_RE.fullmatch(value) and _plain_resolves_to_str(value):
        return value
    return json.dumps(value, ensure_ascii=False)


def _plain_resolves_to_str(value):
    try:
        return _plain(value, 0) == value
    except YAMLError:
        return False


def _dump(value, indent, out):
    pad = ' ' * indent
    if isinstance(value, dict):
        if not value:
            return out.append(pad + '{}')
        for k, v in value.items():
            key = _dump_scalar(k)
            if isinstance(v, (dict, list)) and v:
                out.append(f'{pad}{key}:')
                _dump(v, indent + 2, out)
            else:
                out.append(f'{pad}{key}: {_dump_inline(v)}')
    elif isinstance(value, (list, tuple)):
        if not value:
            return out.append(pad + '[]')
        for v in value:
            if isinstance(v, (dict, list)) and v:
                sub = []
                _dump(v, indent + 2, sub)
                out.append(f'{pad}- {sub[0].lstrip()}')
                out.extend(sub[1:])
            else:
                out.append(f'{pad}- {_dump_inline(v)}')
    else:
        out.append(pad + _dump_scalar(value))


def _dump_inline(value):
    if isinstance(value, dict):
        return '{}' if not value else None
    if isinstance(value, (list, tuple)):
        return '[]' if not value else None
    return _dump_scalar(value)


def safe_dump(data, stream=None, sort_keys=False, **_ignored):
    """Block style, insertion order unless sort_keys. Extra keyword arguments are ignored."""
    if sort_keys:
        raise YAMLError('sort_keys=True is not supported')
    out = []
    _dump(data, 0, out)
    text = '\n'.join(out) + '\n'
    if stream is None:
        return text
    stream.write(text)
