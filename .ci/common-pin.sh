#!/bin/bash
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Readers for the one-line pin files in third_party/.
#
# "Empty" means no non-comment, non-blank line, which is how
# CMakeLists.txt reads third_party/flydsl-llvm.txt: the comment saying what a
# file is for survives the file being emptied.

# The single non-comment line of a pin file, or nothing when it has none.
# More than one is an error: these files pin ONE thing, and silently taking
# the first would make an accidental second line invisible.
pin_line() {
  local line count=0 pin=""
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"   # ltrim
    line="${line%"${line##*[![:space:]]}"}"   # rtrim
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    pin="${line}"
    count=$((count + 1))
  done < "$1"
  if [[ "${count}" -gt 1 ]]; then
    echo "Error: ${1} has ${count} non-comment lines; it must have at most one." >&2
    return 1
  fi
  printf '%s' "${pin}"
}

# Fields of the PEP 508 requirement a pin file holds (third_party/triton.txt),
# read by python/altwheel.py -- the one parser, run as a plain file so the host
# needs no aotriton install and no python3-packaging (it has a stdlib fallback).
_PIN_ALTWHEEL_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")/../python" && pwd)/altwheel.py"

# <field> of the requirement in pin file <file>: name, url, specifier, marker,
# or for a git+ requirement origin, ref, sha. Empty when not applicable. An empty
# pin is an error: these files exist to name something.
pin_requirement_field() {
  local file="$1" field="$2" pin
  pin="$(pin_line "${file}")" || return 1
  if [[ -z "${pin}" ]]; then
    echo "Error: ${file} is empty; it must hold one PEP 508 requirement." >&2
    return 1
  fi
  python3 -I "${_PIN_ALTWHEEL_PY}" --requirement "${pin}" --field "${field}"
}

# Succeeds iff the requirement in <file> is a git+ direct reference, i.e. names
# a commit to build rather than something pip can fetch.
pin_is_git() {
  local pin
  pin="$(pin_line "$1")" || return 1
  [[ -n "${pin}" ]] && python3 -I "${_PIN_ALTWHEEL_PY}" --requirement "${pin}" --is_git
}

# One git pin, a PEP 508 direct reference: `<name> @ git+<scheme>://<url>@<ref>[#<sha1>]`:
#
#   triton @ git+https://github.com/ROCm/triton@aotriton/0.14/rc0#<sha1>
#   flydsl @ git+https://github.com/ROCm/FlyDSL@<sha1>
#   llvm @ git+https://github.com/ROCm/llvm-project@aotriton/0.16b/dev#<sha1>
#
# Every pin under third_party/ uses this one grammar, parsed by
# python/altwheel.py (parse_git_requirement). The name is required. For
# flydsl-llvm.txt it is only a label: there is no `llvm` distribution, so that
# line is a pin, not something pip can install.
#
# Prints two lines: the origin (git+ prefix intact) and the COMMIT TO BUILD.
#
# The fragment is what makes a moving ref safe. `aotriton/0.14b/rc0` advances
# as the RC does, and every artifact cache downstream is keyed on the resolved
# SHA -- so without a pinned SHA the identity of a build depends on when the
# mirror was last fetched. When a fragment is present it IS the commit and the
# ref before it is what a shallow clone fetches; only 40 hex digits are accepted
# as a fragment, because anything else is a typo rather than a second spelling.
#
# Split on the LAST '@' of the URL, which is unambiguous for this form and
# stays unambiguous for git+ssh://git@host/org/repo@ref. The scp-style
# git@github.com:org/repo is rejected, not guessed at.
parse_git_pin() {
  local pin="$1" src="$2" origin ref sha
  if ! origin="$(python3 -I "${_PIN_ALTWHEEL_PY}" --requirement "${pin}" --field origin 2>&1)"; then
    echo "Error: cannot use the pin in ${src}: ${origin}" >&2
    return 1
  fi
  ref="$(python3 -I "${_PIN_ALTWHEEL_PY}" --requirement "${pin}" --field ref)" || return 1
  sha="$(python3 -I "${_PIN_ALTWHEEL_PY}" --requirement "${pin}" --field sha)" || return 1
  printf '%s\n%s\n' "git+${origin}" "${sha:-${ref}}"
}

parse_llvm_pin() {
  local pin
  pin="$(pin_line "$1")" || return 1
  [[ -z "${pin}" ]] && return 0
  parse_git_pin "${pin}" "$1"
}

# The FlyDSL compiler pin, same shape. Sole reader of
# third_party/flydsl-compiler.txt for callers that need the ref to BUILD, as
# opposed to the pip requirement line the file also is.
parse_flydsl_pin() {
  local pin
  pin="$(pin_line "$1")" || return 1
  if [[ -z "${pin}" ]]; then
    echo "Error: ${1} is empty; it must name the FlyDSL compiler to install." >&2
    return 1
  fi
  parse_git_pin "${pin}" "$1"
}
