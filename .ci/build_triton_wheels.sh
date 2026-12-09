#!/bin/bash

if [ -z "$BASH_VERSION" ]; then
  echo "This script requires Bash. Please run it with 'bash script_name.sh' or ensure /bin/sh points to /bin/bash." >&2
  exit 1
fi

if [[ "$#" -eq 0 ]]; then
  echo "Usage: build_triton_wheels.sh --wheel_output_dir <dir> --version_suffix <suffix> [--python <X.Y>] [--altwheel_yaml <yaml>] <hash1> [<hash2> ...]" >&2
  exit 1
fi

WHEEL_OUTPUT_DIR=""
TRITON_WHEEL_VERSION_SUFFIX=""
PYVER="3.12"
ALTWHEEL_YAML=""
while [[ "$1" == --* ]]; do
  case "$1" in
    --wheel_output_dir) WHEEL_OUTPUT_DIR="$2"; shift 2 ;;
    --version_suffix)   TRITON_WHEEL_VERSION_SUFFIX="$2"; shift 2 ;;
    --python)           PYVER="$2"; shift 2 ;;
    --altwheel_yaml)    ALTWHEEL_YAML="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done
if [[ -z "${WHEEL_OUTPUT_DIR}" ]]; then
  echo "Error: --wheel_output_dir is required." >&2; exit 1
fi
if [[ -z "${TRITON_WHEEL_VERSION_SUFFIX}" ]]; then
  echo "Error: --version_suffix is required." >&2; exit 1
fi

TRITON_HASHES=("$@")
if [[ "${#TRITON_HASHES[@]}" -eq 0 ]]; then
  echo "Error: at least one Triton commit hash is required." >&2; exit 1
fi

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
. "${SCRIPT_DIR}/common-docker-user.sh"
. "${SCRIPT_DIR}/common-git-cache.sh"
. "${SCRIPT_DIR}/common-altwheel.sh"
if [[ -n "${ALTWHEEL_YAML}" ]]; then
  altwheel_check_source "${ALTWHEEL_YAML}" || exit 1
fi
BASE_DOCKER_IMAGE="aotriton:base-py${PYVER}"
# Build on demand, same "build if missing" idiom as aotriton:base itself.
if [ -z "$(docker images -q ${BASE_DOCKER_IMAGE} 2>/dev/null)" ]; then
  (cd "${SCRIPT_DIR}" && docker build --network=host -t ${BASE_DOCKER_IMAGE} \
    --build-arg "PYVER=${PYVER}" \
    -f base.Dockerfile .)
fi
# TRITON_GIT_ORIGIN may be overridden from the environment (e.g. by
# releasesuite-git-head.sh --triton_origin) to fetch Triton from a fork or a
# local checkout via the file:// protocol. Otherwise it is the origin of the
# default Triton, third_party/triton.txt.
. "${SCRIPT_DIR}/common-pin.sh"
if [[ -z "${TRITON_GIT_ORIGIN:-}" ]]; then
  TRITON_GIT_ORIGIN="https://github.com/ROCm/triton"
  if pin_is_git "${SCRIPT_DIR}/../third_party/triton.txt"; then
    TRITON_GIT_ORIGIN="$(pin_requirement_field "${SCRIPT_DIR}/../third_party/triton.txt" origin)" || exit 1
  fi
fi

mkdir -p "${WHEEL_OUTPUT_DIR}"
require_writable "${WHEEL_OUTPUT_DIR}" || exit 1

# hash_origin/hash_pat_environ are each called once per NEEDED_HASHES entry
# from up to 3 separate loops below (the PAT pre-check, the mirror-sync
# loop, and the build loop) -- memoize per hash so a given hash's venv entry
# is scanned out of the yaml at most once, instead of re-invoking yq on
# every call.
declare -A _HASH_ORIGIN_CACHE
declare -A _HASH_PAT_CACHE
declare -A _HASH_RESOLVED

_resolve_hash_venv() {
  local hash="$1"
  [[ -n "${_HASH_RESOLVED[${hash}]:-}" ]] && return
  _HASH_RESOLVED[${hash}]=1
  if [[ -z "${ALTWHEEL_YAML}" ]]; then
    _HASH_ORIGIN_CACHE[${hash}]="${TRITON_GIT_ORIGIN}"
    _HASH_PAT_CACHE[${hash}]=""
    return
  fi
  local key origin
  for key in $(yq -r '.venvs | keys | .[]' "${ALTWHEEL_YAML}"); do
    if [[ "$(altwheel_venv_hash "${ALTWHEEL_YAML}" ".venvs.${key}")" == "${hash}" ]]; then
      origin=$(altwheel_venv_origin "${ALTWHEEL_YAML}" ".venvs.${key}")
      _HASH_ORIGIN_CACHE[${hash}]="${origin:-${TRITON_GIT_ORIGIN}}"
      _HASH_PAT_CACHE[${hash}]="$(altwheel_venv_pat_environ "${ALTWHEEL_YAML}" ".venvs.${key}")"
      return
    fi
  done
  _HASH_ORIGIN_CACHE[${hash}]="${TRITON_GIT_ORIGIN}"
  _HASH_PAT_CACHE[${hash}]=""
}

# A hash may live in a different origin than TRITON_GIT_ORIGIN (the origin of
# its `triton @ git+<origin>@...` entry) -- look it up, defaulting to
# TRITON_GIT_ORIGIN.
hash_origin() {
  _resolve_hash_venv "$1"
  echo "${_HASH_ORIGIN_CACHE[$1]}"
}

# Optional: the env var (in THIS shell) holding a GitHub PAT for hash's venv
# entry, e.g. `pat_environ: GITHUB_TOKEN` in the altwheel yaml. Empty if the
# entry doesn't declare one -- no PAT is used for that hash.
hash_pat_environ() {
  _resolve_hash_venv "$1"
  echo "${_HASH_PAT_CACHE[$1]}"
}

# One mirror volume per distinct origin, named "triton-mirror" for the
# default origin (unchanged from before) and a stable per-origin slug
# otherwise -- a harmless local cache like the default mirror.
mirror_volume_for_origin() {
  local origin="$1"
  if [[ "${origin}" == "${TRITON_GIT_ORIGIN}" ]]; then
    echo "triton-mirror"
  else
    echo "triton-mirror-$(printf '%s' "${origin}" | md5sum | cut -c1-12)"
  fi
}

# Check the wheel cache first -- only hashes that still need building
# require their origin's mirror synced at all, avoiding a needless
# git fetch (network round-trip) when everything is already cached.
# Must match on PYVER's ABI tag too, not just the hash: WHEEL_OUTPUT_DIR can
# hold wheels for more than one Python version (this script accepts
# --python), and a wheel cached for a different venv is not a cache hit for
# this one.
ABI_TAG="$(altwheel_abi_glob "${PYVER}")"
NEEDED_HASHES=()
for HASH in "${TRITON_HASHES[@]}"; do
  SHORT="${HASH:0:8}"
  if ls "${WHEEL_OUTPUT_DIR}"/triton-*+*"${SHORT}"*"${ABI_TAG}"*.whl &>/dev/null; then
    echo "Wheel for ${SHORT} (python ${PYVER}) already cached, skipping."
    continue
  fi
  NEEDED_HASHES+=("${HASH}")
done

# Fail fast, before any docker work, if a needed hash names a pat_environ
# whose environment variable isn't actually set: the same PAT authenticates
# both the mirror fetch below and (if the Triton build downloads its own
# artifacts from GitHub) the build itself, so check it once up front.
for HASH in "${NEEDED_HASHES[@]}"; do
  pat_environ="$(hash_pat_environ "${HASH}")"
  if [[ -n "${pat_environ}" && -z "${!pat_environ:-}" ]]; then
    echo "Error: pat_environ '${pat_environ}' is set in the yaml for ${HASH:0:8} but that environment variable is empty/unset." >&2
    exit 1
  fi
done

declare -A SYNCED_VOLUMES
for HASH in "${NEEDED_HASHES[@]}"; do
  origin="$(hash_origin "${HASH}")"
  volume="$(mirror_volume_for_origin "${origin}")"
  if [[ -z "${SYNCED_VOLUMES[${volume}]:-}" ]]; then
    sync_mirror "${volume}" "${origin}" "${BASE_DOCKER_IMAGE}" "$(hash_pat_environ "${HASH}")"
    SYNCED_VOLUMES[${volume}]=1
  fi
done

# Build each hash that's still needed.
for HASH in "${NEEDED_HASHES[@]}"; do
  volume="$(mirror_volume_for_origin "$(hash_origin "${HASH}")")"
  pat_environ="$(hash_pat_environ "${HASH}")"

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
    bash -s "${HASH}" << 'EOF'
set -ex
HASH="$1"
scl enable gcc-toolset-13 -- bash /tmp/runc-build-triton-wheel.sh \
  file:///mirror "$HASH" /cache/wheels "$TRITON_WHEEL_VERSION_SUFFIX" /scratch/build
EOF
done

# Fetch each entry that is not a git+ commit (a requirement such as
# triton==3.9.0, or a direct reference to a wheel or sdist) into the same
# cache, with pip wheel: it takes a published wheel when there is one, and
# otherwise builds one from source, so no detection is needed here. Same image, toolchain, version suffix and scratch
# space as the builds above, so pip picks the wheel for PYVER and the image's
# platform, and a source build matches a hash build. --no-deps: only Triton
# itself is cached; the final pip install resolves its dependencies.
if [[ -n "${ALTWHEEL_YAML}" ]]; then
  for key in $(yq -r '.venvs | keys | .[]' "${ALTWHEEL_YAML}"); do
    req="$(altwheel_venv_pep508 "${ALTWHEEL_YAML}" ".venvs.${key}")"
    [[ -z "${req}" ]] && continue
    if [[ -n "$(altwheel_resolve_pep508_path "${WHEEL_OUTPUT_DIR}" "${req}" "${PYVER}")" ]]; then
      echo "Wheel for ${req} (python ${PYVER}) already cached, skipping."
      continue
    fi
    index="$(altwheel_pep508_index "${WHEEL_OUTPUT_DIR}" "${req}" "${PYVER}")"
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
fi
