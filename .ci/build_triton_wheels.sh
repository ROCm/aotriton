#!/bin/bash

if [ -z "$BASH_VERSION" ]; then
  echo "This script requires Bash. Please run it with 'bash script_name.sh' or ensure /bin/sh points to /bin/bash." >&2
  exit 1
fi

usage() {
  cat <<'EOF' >&2
Usage: build_triton_wheels.sh --wheel_output_dir <dir> --version_suffix <suffix> --altwheel_yaml <yaml> [--python <X.Y>]
Options:
  --wheel_output_dir <dir>  Wheel cache. A wheel already in it for the entry (and the
                            CPython ABI) is a hit; nothing else is built.
   --version_suffix <s>     Appended to the wheels' local version, e.g. "+aotriton0.16".
       --altwheel_yaml <f>  Source yaml (.ci/AltWheelExample.yaml) whose venvs.default is
                            set: every venvs.* entry gets a wheel. A `triton @ git+<origin>@<ref>#<sha1>`
                            entry is built from that commit (through a git mirror in a
                            docker volume); any other requirement, e.g. triton==3.9.0, is
                            fetched with `pip wheel`. Make this file with
                            altwheel_effective_yaml (common-altwheel.sh) or
                            `python3 python/altwheel.py --make_effective`.
        --python <X.Y>      CPython to build for. Default 3.12; part of the cache key.

Example:
  # The Triton third_party/triton.txt pins, plus the other entries of .ci/0.15b.yaml
  python3 python/altwheel.py --make_effective --out /tmp/triton.yaml --source .ci/0.15b.yaml \
    --fallback "$(grep -v '^#' third_party/triton.txt)"
  bash .ci/build_triton_wheels.sh --wheel_output_dir ../wheels --version_suffix +aotriton0.16 \
    --altwheel_yaml /tmp/triton.yaml

releasesuite-git-head.sh and .tune/host/prebuild_wheel.sh do this for you. Resolve the
result for AOTriton with altwheel_resolve_config (common-altwheel.sh).
EOF
  exit "${1:-1}"
}

if [[ "$#" -eq 0 ]]; then
  usage
fi

WHEEL_OUTPUT_DIR=""
TRITON_WHEEL_VERSION_SUFFIX=""
PYVER="3.12"
ALTWHEEL_YAML=""
while [[ "$1" == -* ]]; do
  case "$1" in
    --wheel_output_dir) WHEEL_OUTPUT_DIR="$2"; shift 2 ;;
    --version_suffix)   TRITON_WHEEL_VERSION_SUFFIX="$2"; shift 2 ;;
    --python)           PYVER="$2"; shift 2 ;;
    --altwheel_yaml)    ALTWHEEL_YAML="$2"; shift 2 ;;
    -h|--help)          usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage ;;
  esac
done
if [[ -z "${WHEEL_OUTPUT_DIR}" ]]; then
  echo "Error: --wheel_output_dir is required." >&2; usage
fi
if [[ -z "${TRITON_WHEEL_VERSION_SUFFIX}" ]]; then
  echo "Error: --version_suffix is required." >&2; usage
fi
if [[ -z "${ALTWHEEL_YAML}" ]]; then
  echo "Error: --altwheel_yaml is required." >&2; usage
fi

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
. "${SCRIPT_DIR}/common-docker-user.sh"
. "${SCRIPT_DIR}/common-git-cache.sh"
. "${SCRIPT_DIR}/common-altwheel.sh"
BASE_DOCKER_IMAGE="aotriton:base-py${PYVER}"
# Build on demand, same "build if missing" idiom as aotriton:base itself.
if [ -z "$(docker images -q ${BASE_DOCKER_IMAGE} 2>/dev/null)" ]; then
  (cd "${SCRIPT_DIR}" && docker build --network=host -t ${BASE_DOCKER_IMAGE} \
    --build-arg "PYVER=${PYVER}" \
    -f base.Dockerfile .)
fi
# The default origin only decides the name of its mirror volume.
DEFAULT_TRITON_ORIGIN="https://github.com/ROCm/triton"

mkdir -p "${WHEEL_OUTPUT_DIR}"
require_writable "${WHEEL_OUTPUT_DIR}" || exit 1

# One mirror volume per distinct origin, named "triton-mirror" for the
# default origin (unchanged from before) and a stable per-origin slug
# otherwise -- a harmless local cache like the default mirror.
mirror_volume_for_origin() {
  local origin="$1"
  if [[ "${origin}" == "${DEFAULT_TRITON_ORIGIN}" ]]; then
    echo "triton-mirror"
  else
    echo "triton-mirror-$(printf '%s' "${origin}" | md5sum | cut -c1-12)"
  fi
}

# What each entry needs (python/altwheel.py reads the yaml and the requirements, and
# checks the wheel cache -- for PYVER's ABI too, not just the commit: WHEEL_OUTPUT_DIR
# can hold wheels for more than one Python version). Only what still has to be built or
# fetched needs an origin's mirror synced at all, avoiding a needless git fetch
# (network round-trip) when everything is already cached.
PLAN="$(altwheel_plan "${ALTWHEEL_YAML}" "${WHEEL_OUTPUT_DIR}" "${PYVER}")" || exit 1
GIT_TODO=()   # rows of entries built from a commit
REQ_TODO=()   # rows of entries fetched with pip wheel
while IFS=$'\x1f' read -r key commit origin pat_environ requirement wheel index todo; do
  [[ -z "${key}" ]] && continue
  if [[ "${todo}" != 1 ]]; then
    [[ -n "${wheel}" ]] && echo "Wheel for ${key} (python ${PYVER}) already cached: $(basename "${wheel}"), skipping."
    continue
  fi
  row="${key}"$'\x1f'"${commit}"$'\x1f'"${origin:-${DEFAULT_TRITON_ORIGIN}}"$'\x1f'"${pat_environ}"$'\x1f'"${requirement}"$'\x1f'"${wheel}"$'\x1f'"${index}"
  if [[ -n "${commit}" ]]; then GIT_TODO+=("${row}"); else REQ_TODO+=("${row}"); fi
done <<< "${PLAN}"

# Fail fast, before any docker work, if a needed commit names a pat_environ
# whose environment variable isn't actually set: the same PAT authenticates
# both the mirror fetch below and (if the Triton build downloads its own
# artifacts from GitHub) the build itself, so check it once up front.
for row in "${GIT_TODO[@]}"; do
  IFS=$'\x1f' read -r key commit origin pat_environ _ <<< "${row}"
  if [[ -n "${pat_environ}" && -z "${!pat_environ:-}" ]]; then
    echo "Error: pat_environ '${pat_environ}' is set in the yaml for ${key} (${commit:0:8}) but that environment variable is empty/unset." >&2
    exit 1
  fi
done

declare -A SYNCED_VOLUMES
for row in "${GIT_TODO[@]}"; do
  IFS=$'\x1f' read -r key commit origin pat_environ _ <<< "${row}"
  volume="$(mirror_volume_for_origin "${origin}")"
  if [[ -z "${SYNCED_VOLUMES[${volume}]:-}" ]]; then
    sync_mirror "${volume}" "${origin}" "${BASE_DOCKER_IMAGE}" "${pat_environ}"
    SYNCED_VOLUMES[${volume}]=1
  fi
done

# Build each commit that's still needed.
for row in "${GIT_TODO[@]}"; do
  IFS=$'\x1f' read -r key commit origin pat_environ _ <<< "${row}"
  volume="$(mirror_volume_for_origin "${origin}")"

  # Forward the PAT by NAME only: Triton's own build (setup.py) may read it
  # directly under this name to download artifacts (e.g. a prebuilt
  # toolchain) from a private GitHub instance, sharing the same token used
  # to authenticate the mirror fetch above. `docker run -e NAME` (no
  # `=value`) only sees EXPORTED variables -- export ourselves so a caller
  # that set (but didn't export) the PAT still works instead of silently
  # forwarding nothing.
  PAT_ENV_ARG=()
  if [[ -n "${pat_environ}" ]]; then
    export "${pat_environ}"
    PAT_ENV_ARG=(-e "${pat_environ}")
  fi

  docker run --network=host -i --rm \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${volume}:/mirror:ro" \
    --mount "type=bind,source=$(realpath ${WHEEL_OUTPUT_DIR}),target=/cache/wheels" \
    --mount "type=bind,source=$(realpath ${SCRIPT_DIR}/runc-build-triton-wheel.sh),target=/tmp/runc-build-triton-wheel.sh,readonly" \
    --tmpfs "/scratch:exec" \
    -e TRITON_WHEEL_VERSION_SUFFIX="${TRITON_WHEEL_VERSION_SUFFIX}" \
    "${PAT_ENV_ARG[@]}" \
    "${BASE_DOCKER_IMAGE}" \
    bash -s "${commit}" << 'EOF'
set -ex
HASH="$1"
scl enable gcc-toolset-13 -- bash /tmp/runc-build-triton-wheel.sh \
  file:///mirror "$HASH" /cache/wheels "$TRITON_WHEEL_VERSION_SUFFIX" /scratch/build
EOF
done

# Fetch each entry that is not a git+ commit (a requirement such as
# triton==3.9.0, or a direct reference to a wheel or sdist) into the same
# cache, with pip wheel: it takes a published wheel when there is one, and
# otherwise builds one from source, so no detection is needed here. Same
# image, toolchain, version suffix and scratch space as the builds above, so pip
# picks the wheel for PYVER and the image's platform, and a source build matches
# a commit build. --no-deps: only Triton itself is cached; the final pip install
# resolves its dependencies.
for row in "${REQ_TODO[@]}"; do
  IFS=$'\x1f' read -r key _ _ _ req _ index <<< "${row}"
  docker run --network=host -i --rm \
    "${DOCKER_USER_ARGS[@]}" \
    --mount "type=bind,source=$(realpath ${WHEEL_OUTPUT_DIR}),target=/cache/wheels" \
    --tmpfs "/scratch:exec" \
    -e TRITON_WHEEL_VERSION_SUFFIX="${TRITON_WHEEL_VERSION_SUFFIX}" \
    "${BASE_DOCKER_IMAGE}" \
    bash -s "${req}" "$(basename "${index}")" << 'EOS' || exit 1
set -ex
OUT=/scratch/wheel
mkdir -p "$OUT"
TMPDIR=/scratch scl enable gcc-toolset-13 -- python -m pip wheel --no-deps -w "$OUT" "$1"
shopt -s nullglob
whls=("$OUT"/*.whl)
if [ "${#whls[@]}" -ne 1 ]; then
  echo "Error: expected one wheel for '$1', got ${#whls[@]}" >&2
  exit 1
fi
cp "${whls[0]}" /cache/wheels/
basename "${whls[0]}" > "/cache/wheels/$2"
EOS
done
