#!/bin/bash
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Read altwheel YAML venvs.* entries (the SOURCE format, .ci/AltWheelExample.yaml):
# a PEP 508 string -- `triton @ git+<origin>@<ref>#<sha1>` to build a commit, or
# any other requirement for `pip wheel` to fetch -- or a map {pep508, pat_environ}.
# The deprecated bare hash and {hash, origin} still read.
#
# yq only turns an entry into JSON; python/altwheel.py is the one parser, so this
# script and CMake/codegen cannot disagree on what an entry means. It runs as a
# plain file (python3 -I): the host needs no aotriton install, and no
# python3-packaging either (altwheel.py falls back to a stdlib parser).

_ALTWHEEL_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")/../python" && pwd)/altwheel.py"

altwheel_py() {
  python3 -I "${_ALTWHEEL_PY}" "$@"
}

# <field> of the entry at <yq path> in <yaml>: commit, origin, pat_environ or
# requirement; empty when not applicable (or the entry is absent). Fails, with
# the reason on stderr, for an invalid entry.
altwheel_source_field() {
  local yaml="$1" path="$2" field="$3" entry
  entry="$(yq -o=json -I=0 "${path}" "${yaml}")" || return 1
  altwheel_py --source_entry "${entry}" --field "${field}"
}

# Validate every venvs.* entry up front, so a bad one stops the script before any
# docker work instead of surfacing from inside a $(...) that nobody checks.
# Prints deprecation warnings. Callers: `altwheel_check_source "$yaml" || exit 1`.
altwheel_check_source() {
  local yaml="$1" key entry
  for key in $(yq -r '.venvs | keys | .[]' "${yaml}"); do
    entry="$(yq -o=json -I=0 ".venvs.${key}" "${yaml}")" || return 1
    if ! altwheel_py --source_entry "${entry}" --field commit --warn >/dev/null; then
      echo "Error: ${yaml}: venvs.${key} is not a valid altwheel entry." >&2
      return 1
    fi
  done
}

# The commit of a git+ (or deprecated hash) entry; empty for any other entry.
altwheel_venv_hash() {
  altwheel_source_field "$1" "$2" commit
}

# The clone URL of a git+ (or deprecated {hash, origin}) entry; empty if the
# entry names none (the caller's default origin applies).
altwheel_venv_origin() {
  altwheel_source_field "$1" "$2" origin
}

# Optional: names the environment variable holding a GitHub PAT for this venv
# entry's origin (see .ci/AltWheelExample.yaml). Empty if unset -- no PAT is
# used during git clone or the Triton build in that case.
altwheel_venv_pat_environ() {
  altwheel_source_field "$1" "$2" pat_environ
}

# The requirement of an entry that is NOT built from a commit, for `pip wheel`;
# empty for a git+ entry (see altwheel_venv_hash).
altwheel_venv_pep508() {
  altwheel_source_field "$1" "$2" requirement
}

# A wheel fetched for a non-git requirement is cached next to the built ones, under its own file name.
# This index file, keyed on the requirement and Python version, records that
# name: a requirement like triton>=3.9 does not determine it.
altwheel_pep508_index() {
  local host_wheel_dir="$1" req="$2" pyver="$3"
  echo "${host_wheel_dir}/pep508-$(printf '%s\n%s\n' "${req}" "${pyver}" | sha256sum | cut -c1-16).txt"
}

# The cached wheel for <req> and <pyver>, or nothing if it is not cached yet.
altwheel_resolve_pep508_path() {
  local host_wheel_dir="$1" req="$2" pyver="$3" index whl
  index="$(altwheel_pep508_index "${host_wheel_dir}" "${req}" "${pyver}")"
  [ -f "${index}" ] || return 0
  whl="${host_wheel_dir}/$(cat "${index}")"
  [ -f "${whl}" ] && echo "${whl}"
  return 0
}

# Wheel filenames pip produces embed the CPython ABI tag as cp<major><minor>
# (no dot), e.g. cp311 for Python 3.11 -- derive the glob fragment from a
# plain "X.Y" version string.
altwheel_abi_glob() {
  local pyver="$1"
  echo "cp${pyver//./}"
}

# Find the built wheel matching <hash> AND <pyver>'s ABI in <host_wheel_dir>
# (a directory of triton-*+git<hash8>*-cp<XY>-*.whl files, e.g. .ci's
# WHEEL_CACHE_DIR or .tune's <workdir>/scratch/triton). The cache can hold
# wheels for more than one Python version at once (build_triton_wheels.sh
# accepts --python) -- matching on hash alone can silently resolve a
# different venv's ABI-incompatible wheel. Prints the absolute path, or
# nothing if missing.
altwheel_resolve_wheel_path() {
  local host_wheel_dir="$1" hash="$2" pyver="$3" short abi
  short="${hash:0:8}"
  abi="$(altwheel_abi_glob "${pyver}")"
  ls "${host_wheel_dir}"/triton-*+git${short}*"${abi}"*.whl 2>/dev/null | head -n1
}

# The resolved-format entry for the wheel <host_wheel>, as it will be found at
# <container_wheel_dir>.
altwheel_wheel_requirement() {
  local container_wheel_dir="$1" host_wheel="$2"
  echo "triton @ file://${container_wheel_dir}/$(basename "${host_wheel}")"
}

# Rewrite every venvs.* entry of <yaml> IN PLACE into the resolved format
# (docs/AltWheelExample.yaml): a requirement naming the built wheel,
# `triton @ file://<container_wheel_dir>/<wheel>`. AOTriton's own codegen
# (python/codegen/root.py's _load_altwheel_config) reads only that form -- a
# source-format map or a git+ requirement would make pip build Triton from
# source. The single source of truth for this: both .ci's release suite and
# .tune call this instead of maintaining separate resolution logic.
#
# <host_wheel_dir>      directory to find built wheels in (see above)
# <container_wheel_dir> ABSOLUTE path prefix to write into the yaml (it becomes a
#                       file:// URL) -- pass the same
#                       value as <host_wheel_dir> when the yaml is consumed
#                       from the same path it was resolved from (.tune's
#                       case); pass a container-internal mount point when
#                       the yaml crosses into a different container (.ci's
#                       release pipeline, where wheels are bind-mounted at
#                       /cache/wheels but built on the host at WHEEL_CACHE_DIR)
# <default_hash>        the hash to use for .venvs.default -- not a fallback
#                       in the sense of "least preferred": it's the actual
#                       third_party/triton.txt commit, the normal/standard Triton
#                       everything builds against. Altwheel exists to bump
#                       Triton independently for specific arches/kernels; an
#                       alt venv is the odd case, not the default one. Only
#                       used when the source yaml doesn't already set
#                       .venvs.default itself (e.g. an arch-only altwheel
#                       yaml, which has no default key).
# <pyver>               "X.Y" Python version the resolved wheels must match
#                       (see altwheel_resolve_wheel_path) -- the same value
#                       passed as build_triton_wheels.sh's --python for this
#                       host_wheel_dir.
altwheel_resolve_config() {
  local yaml="$1" host_wheel_dir="$2" container_wheel_dir="$3" default_hash="$4" pyver="$5"
  local key hash req host_wheel

  if [[ "${container_wheel_dir}" != /* ]]; then
    echo "Error: altwheel_resolve_config: <container_wheel_dir> must be absolute (it becomes a file:// URL), got '${container_wheel_dir}'" >&2
    return 1
  fi
  altwheel_check_source "${yaml}" || return 1

  local resolved_default_hash
  resolved_default_hash=$(altwheel_venv_hash "${yaml}" ".venvs.default")
  [ -z "${resolved_default_hash}" ] && resolved_default_hash="${default_hash}"
  host_wheel=$(altwheel_resolve_wheel_path "${host_wheel_dir}" "${resolved_default_hash}" "${pyver}")
  if [ -z "${host_wheel}" ]; then
    echo "Error: no built wheel found for altwheel default venv (hash ${resolved_default_hash:0:8}, python ${pyver})" >&2
    return 1
  fi
  # Build one combined yq filter expression instead of a separate read-
  # modify-write `yq -i` pass per key -- N venv entries previously meant N
  # full-file rewrites; this applies all of them in a single pass.
  local expr=".venvs.default = \"$(altwheel_wheel_requirement "${container_wheel_dir}" "${host_wheel}")\""

  for key in $(yq -r '.venvs | keys | .[]' "${yaml}"); do
    [ "${key}" = "default" ] && continue
    req=$(altwheel_venv_pep508 "${yaml}" ".venvs.${key}")
    if [ -n "${req}" ]; then
      host_wheel=$(altwheel_resolve_pep508_path "${host_wheel_dir}" "${req}" "${pyver}")
      if [ -z "${host_wheel}" ]; then
        echo "Error: no fetched wheel found for altwheel venv '${key}' (requirement ${req}, python ${pyver})" >&2
        return 1
      fi
      expr="${expr} | .venvs.${key} = \"$(altwheel_wheel_requirement "${container_wheel_dir}" "${host_wheel}")\""
      continue
    fi
    hash=$(altwheel_venv_hash "${yaml}" ".venvs.${key}")
    host_wheel=$(altwheel_resolve_wheel_path "${host_wheel_dir}" "${hash}" "${pyver}")
    if [ -z "${host_wheel}" ]; then
      echo "Error: no built wheel found for altwheel venv '${key}' (hash ${hash:0:8}, python ${pyver})" >&2
      return 1
    fi
    expr="${expr} | .venvs.${key} = \"$(altwheel_wheel_requirement "${container_wheel_dir}" "${host_wheel}")\""
  done

  yq -i "${expr}" "${yaml}"
}
