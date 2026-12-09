#!/bin/bash
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Resolve the Triton commit hashes to build: the default (third_party/triton.txt,
# or .venvs.default) plus every other .venvs.* entry in an altwheel YAML.
# An entry that is not a git+ requirement (e.g. `triton==3.9.0`) names no
# commit: pip wheel fetches it without the mirror. It contributes no hash.
# Shared by releasesuite-git-head.sh and .tune.
#
# Usage: resolve-triton-hashes.sh <aotriton_src_dir> [<altwheel_yaml>]
# Prints one hash per line, default first.

set -e

AOTRITON_SRC_DIR="$1"
ALTWHEEL_YAML="${2:-}"

if [ -z "$AOTRITON_SRC_DIR" ]; then
  echo "Usage: $0 <aotriton_src_dir> [<altwheel_yaml>]" >&2
  exit 1
fi

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/common-altwheel.sh"
. "${SCRIPT_DIR}/common-pin.sh"

if [[ -n "${ALTWHEEL_YAML}" ]]; then
  altwheel_check_source "${ALTWHEEL_YAML}" || exit 1
fi

# .venvs.default overrides the commit third_party/triton.txt pins if set.
DEFAULT_HASH=""
if [[ -n "${ALTWHEEL_YAML}" ]]; then
  # Callers build the first hash as the default, so it must name a commit.
  if [[ -n "$(altwheel_venv_pep508 "${ALTWHEEL_YAML}" ".venvs.default")" ]]; then
    echo "Error: ${ALTWHEEL_YAML}: .venvs.default must be a git+ requirement (a commit to build), not a requirement pip can fetch" >&2
    exit 1
  fi
  DEFAULT_HASH=$(altwheel_venv_hash "${ALTWHEEL_YAML}" ".venvs.default")
fi
if [[ -z "${DEFAULT_HASH}" ]]; then
  TRITON_PIN_FILE="${AOTRITON_SRC_DIR}/third_party/triton.txt"
  if ! pin_is_git "${TRITON_PIN_FILE}"; then
    echo "Error: ${TRITON_PIN_FILE} pins a published Triton ($(pin_line "${TRITON_PIN_FILE}")), not a commit," >&2
    echo "so there is no default Triton to build here; the release suite cannot use it yet." >&2
    exit 1
  fi
  DEFAULT_HASH=$(pin_requirement_field "${TRITON_PIN_FILE}" sha) || exit 1
  if [[ -z "${DEFAULT_HASH}" ]]; then
    echo "Error: ${TRITON_PIN_FILE} does not pin a commit: write ...@<ref>#<40-digit sha1>." >&2
    exit 1
  fi
fi

echo "${DEFAULT_HASH}"

if [[ -n "${ALTWHEEL_YAML}" ]]; then
  for key in $(yq -r '.venvs | keys | .[]' "${ALTWHEEL_YAML}"); do
    [ "$key" = "default" ] && continue
    hash=$(altwheel_venv_hash "${ALTWHEEL_YAML}" ".venvs.${key}")
    if [ -n "$hash" ]; then
      echo "$hash"
    fi
  done
fi
