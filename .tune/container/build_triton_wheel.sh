#!/bin/bash
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build Triton wheel (cached by version)
# Usage: build_triton_wheel.sh [--no_build_fallback] <workdir>

set -ex

WORKDIR=""
NO_BUILD_FALLBACK=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --no_build_fallback) NO_BUILD_FALLBACK=1; shift ;;
    *) WORKDIR="$1"; shift ;;
  esac
done

if [ -z "$WORKDIR" ]; then
  echo "Usage: $0 [--no_build_fallback] <workdir>" >&2
  echo "" >&2
  echo "  Build the Triton wheel pinned by third_party/triton.txt and cache it in <workdir>/scratch/triton/." >&2
  echo "  A pin naming a published Triton (triton==3.9.0) needs no build: the requirement itself is printed." >&2
  echo "  Skips rebuild if a wheel matching the current git revision already exists." >&2
  echo "  --no_build_fallback: error out on a cache miss instead of building inline" >&2
  echo "  (for callers, like testbld, that always run after a sibling pre-build)." >&2
  echo "  Prints the wheel path (or requirement) to stdout on success (suitable for \$(…) capture)." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TUNE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
AOTRITON_ROOT="$(realpath "${TUNE_ROOT}/..")"

# Setup
TRITON_WHEEL_OUTPUT_DIR="$WORKDIR/scratch/triton"
mkdir -p "$TRITON_WHEEL_OUTPUT_DIR"

set -e # MUST NOT FAIL
# shellcheck disable=SC1091
. "$AOTRITON_ROOT/.ci/common-pin.sh"
TRITON_PIN_FILE="$AOTRITON_ROOT/third_party/triton.txt"
if ! pin_is_git "$TRITON_PIN_FILE"; then
  # A published Triton: nothing to build. The consumer (build-tune.sh) takes a
  # PEP 508 requirement where it would take a wheel.
  pin_line "$TRITON_PIN_FILE"
  echo
  exit 0
fi
TRITON_HASH=$(pin_requirement_field "$TRITON_PIN_FILE" sha)
TRITON_REMOTE=$(pin_requirement_field "$TRITON_PIN_FILE" origin)
if [ -z "$TRITON_HASH" ]; then
  echo "Error: $TRITON_PIN_FILE does not pin a commit: write ...@<ref>#<40-digit sha1>." >&2
  exit 1
fi
TRITON_GIT8="${TRITON_HASH:0:8}"
set +e

# Glob matches the +git<hash8> naming .ci/runc-build-triton-wheel.sh produces.
has_triton_wheel() {
  local triton_dir="$1"
  local hash8="$2"

  # Get current python version
  local python_version=$(python --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)

  local wheel=$(ls "$triton_dir"/triton-*+git${hash8}*cp${python_version/./}*.whl 2>/dev/null | head -n 1)
  echo "$wheel" >&2

  if [ -f "$wheel" ]; then
    echo "$wheel"
    return 0
  fi

  return 1
}

TRITON_WHEEL=$(has_triton_wheel "$TRITON_WHEEL_OUTPUT_DIR" "$TRITON_GIT8")
echo "TRITON_WHEEL detected: $TRITON_WHEEL" >&2

# Fallback build path (remotebld normally pre-builds via a sibling container).
if [ -z "$TRITON_WHEEL" ]; then
  if [ "$NO_BUILD_FALLBACK" -eq 1 ]; then
    echo "Error: no pre-built Triton wheel found in cache, and --no_build_fallback" >&2
    echo "is set. Run remotebld (which pre-builds via a sibling container) first." >&2
    exit 1
  fi

  echo "Building triton wheel (no pre-built wheel found in cache)..." >&2

  # Redirect to stderr: this is a plain stdout inheritor otherwise, and its
  # subprocesses (git, pip) print progress to stdout too, which would
  # otherwise corrupt the $(...) capture our own caller does on us.
  bash "$AOTRITON_ROOT/.ci/runc-build-triton-wheel.sh" \
    "$TRITON_REMOTE" "$TRITON_HASH" "$TRITON_WHEEL_OUTPUT_DIR" \
    "" "$WORKDIR/scratch/triton-build" >&2

  # Re-glob via the same ABI-aware helper used for the cache-hit check above
  # -- a plain hash-only glob here could pick an older cached wheel for the
  # same hash but a different CPython ABI instead of the one just built.
  TRITON_WHEEL=$(has_triton_wheel "$TRITON_WHEEL_OUTPUT_DIR" "$TRITON_GIT8")
  if [ -z "$TRITON_WHEEL" ] || [ ! -f "$TRITON_WHEEL" ]; then
    echo "Error: Triton wheel not found" >&2
    exit 1
  fi
fi

# Output the wheel path
echo "$TRITON_WHEEL"
