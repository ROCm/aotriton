#!/bin/bash
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# The shell side of the altwheel SOURCE format (.ci/AltWheelExample.yaml): PEP 508
# requirements, one per venvs.* entry, which the wheel-building scripts turn into
# wheels and then into the resolved format CMake reads.
#
# Everything that reads the yaml or a requirement is python/altwheel.py, run as a
# plain file: the host needs no aotriton install, and neither python3-packaging nor
# python3-yaml (utils/compat_*.py stand in). These functions only carry arguments.

_ALTWHEEL_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")/../python" && pwd)/altwheel.py"
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/common-pin.sh"

altwheel_py() {
  python3 "${_ALTWHEEL_PY}" "$@"
}

# Wheel filenames pip produces embed the CPython ABI tag as cp<major><minor>
# (no dot), e.g. cp311 for Python 3.11 -- derive the glob fragment from a
# plain "X.Y" version string.
altwheel_abi_glob() {
  local pyver="$1"
  echo "cp${pyver//./}"
}

# Write <out_yaml>, the source yaml every wheel-building step works from: a copy
# of <src_yaml> (or an empty one) whose venvs.default is always set, so that a
# caller never needs a second code path for "the default Triton". In order of
# precedence it is
#
#   1. <triton_requirement>, e.g. `triton @ git+<fork>@<ref>#<sha1>` (the
#      releasesuite's --triton);
#   2. venvs.default of <src_yaml>;
#   3. the requirement third_party/triton.txt pins.
#
# <aotriton_root> is the source tree (for third_party/triton.txt). Validates every
# entry and prints deprecation warnings; fails with the reason on stderr.
altwheel_effective_yaml() {
  local aotriton_root="$1" src_yaml="$2" out_yaml="$3" override="${4:-}" fallback
  fallback="$(pin_line "${aotriton_root}/third_party/triton.txt")" || return 1
  local args=(--make_effective --out "${out_yaml}" --fallback "${fallback}")
  [[ -n "${src_yaml}" ]] && args+=(--source "${src_yaml}")
  [[ -n "${override}" ]] && args+=(--override "${override}")
  altwheel_py "${args[@]}"
}

# What each venvs.* entry of <yaml> needs, one line per entry; read it with
#
#   while IFS=$'\x1f' read -r key commit origin pat_environ requirement wheel index todo; do
#
# commit/origin/pat_environ: a git+ entry: the commit to build, the clone URL ('' for
#     the caller's default) and the optional environment variable holding a PAT.
# requirement: any other entry, for `pip wheel`; `index` is the file recording the
#     name of the wheel it fetched.
# wheel: the wheel already in <host_wheel_dir> for this entry and <pyver>, or ''.
# todo: 1 for the first entry that still has to be built or fetched, else 0.
altwheel_plan() {
  local yaml="$1" host_wheel_dir="$2" pyver="$3"
  altwheel_py --plan "${yaml}" --wheel_dir "${host_wheel_dir}" --python "${pyver}"
}

# Rewrite <yaml> IN PLACE into the resolved format (docs/AltWheelExample.yaml): every
# entry becomes `triton @ file://<container_wheel_dir>/<wheel>`. AOTriton's own codegen
# (python/codegen/root.py's _load_altwheel_config) reads only that form -- a source-format
# map or a git+ requirement would make pip build Triton from source. Both .ci's release
# suite and .tune call this instead of keeping separate resolution logic.
#
# <yaml> must have venvs.default (altwheel_effective_yaml makes sure of it).
#
# <host_wheel_dir>      directory to find built wheels in
# <container_wheel_dir> ABSOLUTE path prefix to write into the yaml (it becomes a
#                       file:// URL) -- pass the same value as <host_wheel_dir> when
#                       the yaml is consumed from the same path it was resolved from
#                       (.tune's case); pass a container-internal mount point when
#                       the yaml crosses into a different container (.ci's release
#                       pipeline, where wheels are bind-mounted at /cache/wheels but
#                       built on the host at WHEEL_CACHE_DIR)
# <pyver>               "X.Y" Python version the resolved wheels must match -- the
#                       same value passed as build_triton_wheels.sh's --python.
altwheel_resolve_config() {
  local yaml="$1" host_wheel_dir="$2" container_wheel_dir="$3" pyver="$4"
  altwheel_py --resolve "${yaml}" --wheel_dir "${host_wheel_dir}" \
    --container_wheel_dir "${container_wheel_dir}" --python "${pyver}"
}
