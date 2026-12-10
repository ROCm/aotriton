#!/bin/bash

if [ -z "$BASH_VERSION" ]; then
  echo "This script requires Bash. Please run it with 'bash script_name.sh' or ensure /bin/sh points to /bin/bash." >&2
  exit 1
fi

function help() {
  cat <<EOF >&2
Usage: releasesuite-git-head.sh [-h] [options..] <output directory>
Options:
                    -h: show help and exit.
         -r <ROCM ver>: override the ROCm version list (does not select a
                        component; use with --runtime, --image, or both)
               --image: build GPU images.
             --runtime: build all C++ runtimes.
                --asan: build with AddressSanitizer (clang). Requires TheRock
                        clang, which ships only with ROCm >= 7.10, so every -r
                        must be a TheRock version given as a long pre-release
                        string (e.g. 10.2.0a20260918). With no -r it defaults
                        to THEROCK_ASAN_VERSION. Tarball gets a +asan suffix.
       --arch <list>: ';'-separated GPU arch list (e.g. 'gfx942;gfx950'),
                        forwarded to cmake as AOTRITON_TARGET_ARCH. Defaults
                        to ALL (every arch in the CMakeLists default list).
              --debug: Debug mode: require exactly one runtime version (-r),
                        and leave the build container running after the build
                        so the contents can be inspected interactively.
         --yaml <.yml>: Use yml config file to build the release
        --origin <url>: Override the git HTTPS origin URL. Pass "auto" to use the
                        tracked remote URL (ssh/git URLs are rewritten to https).
                        (default: auto-detected from remote)
 --triton <requirement>:
                        The Triton to build the GPU images with, instead of
                        the one third_party/triton.txt pins (a --yaml
                        venvs.default is overridden too). A PEP 508
                        requirement; a git+ one must pin the commit:
                          'triton @ git+<origin>@<ref>#<sha1>'
                        <origin> may be a fork, or a local checkout via
                        file:///abs/path.
 --flydsl <requirement>:
                        Build a FlyDSL compiler wheel from this PEP 508
                        requirement and build the GPU images against it,
                        instead of installing the wheel
                        third_party/flydsl-compiler.txt pins:
                          'flydsl @ git+<origin>@<branch, tag or SHA>'
                        Implied, with that same pin as the requirement, when
                        third_party/flydsl-llvm.txt is non-empty: the released
                        wheel is then known to be built against a bad LLVM and
                        cmake refuses it, so the source build is the only one
                        that can finish. Costs an LLVM build on first use.
 --llvm_tarball <path>: Use this prebuilt LLVM/MLIR tarball for the FlyDSL
                        wheel instead of building one from
                        third_party/flydsl-llvm.txt.
 Deprecated: --triton_origin <url> (the pinned Triton commit from another
 origin: use --triton), --flydsl_commit <ref> and --flydsl_origin <url> (use
 --flydsl).
By default both GPU images and runtimes are built.
If either --image or --runtime is specified, the missing one will not be built.

The YAML configuration file follows the format shown in .ci/AltWheelExample.yaml.
The build process will
1. Build Triton wheels from the SHA1
2. Replace SHA1 with actual wheel path and use the replaced yaml file to build
   AOTriton
EOF
  exit $1
}

TEMP=$(getopt -o hr: --longoptions image,runtime,asan,debug,arch:,yaml:,origin:,triton:,flydsl:,triton_origin:,flydsl_commit:,flydsl_origin:,llvm_tarball: -- "$@")

if [ $? -ne 0 ]; then
  echo "Error: Invalid option." >&2
  help 1
fi

eval set -- "$TEMP"

SUITE_SELECT_IMAGE=-1
SUITE_SELECT_RUNTIME=-1
# TheRock runtimes are either a release (7.14.1) or a nightly, which must be the
# long version string (e.g. 10.2.0a20260918). The last entry is also the default
# GPU image ROCm (IMAGE_ROCMVER), so keep a gfx1250-capable TheRock build last.
# 7.15 is gone: it was renamed to 10 and its nightlies retired.
SUITE_RUNTIME_LIST=(6.4.4 7.0.3 7.1.1 7.2.4 7.14.1 10.0.0 10.1.0 10.2.0a20261022 10.3.0a20261109)
CMDLIST=()
SUITE_DEFAULT_SELECTION=1
SUITE_YAML=""
SUITE_ORIGIN=""
SUITE_TRITON=""
SUITE_FLYDSL=""
SUITE_TRITON_ORIGIN=""
SUITE_FLYDSL_COMMIT=""
SUITE_FLYDSL_ORIGIN=""
SUITE_LLVM_TARBALL=""
SUITE_DEBUG=0
SUITE_ASAN=0
SUITE_ARCH="ALL"
# Default TheRock version used for ASAN builds when no -r overrides are provided.
# (If -r is specified, those versions are used instead.)
THEROCK_ASAN_VERSION="7.14.1"

while true; do
  case "$1" in
    -h)
      help 0
      ;;
    --image)
      SUITE_SELECT_IMAGE=1
      SUITE_DEFAULT_SELECTION=0
      ;;
    --runtime)
      SUITE_SELECT_RUNTIME=1
      SUITE_DEFAULT_SELECTION=0
      ;;
    --asan)
      SUITE_ASAN=1
      ;;
    --arch)
      shift
      SUITE_ARCH="$1"
      ;;
    --debug)
      SUITE_DEBUG=1
      ;;
    -r)
      shift
      CMDLIST+=("$1")
      ;;
    --yaml)
      shift
      SUITE_YAML="$1"
      ;;
    --origin)
      shift
      SUITE_ORIGIN="$1"
      ;;
    --triton)
      shift
      SUITE_TRITON="$1"
      ;;
    --flydsl)
      shift
      SUITE_FLYDSL="$1"
      ;;
    --triton_origin)
      shift
      SUITE_TRITON_ORIGIN="$1"
      ;;
    --flydsl_commit)
      shift
      SUITE_FLYDSL_COMMIT="$1"
      ;;
    --flydsl_origin)
      shift
      SUITE_FLYDSL_ORIGIN="$1"
      ;;
    --llvm_tarball)
      shift
      SUITE_LLVM_TARBALL="$1"
      ;;
    '--')
      shift
      break
      ;;
  esac
  shift
done

if [[ ${#CMDLIST[@]} -ne 0 ]]; then
  SUITE_RUNTIME_LIST=("${CMDLIST[@]}")
fi

if [ "$#" -ne 1 ]; then
  echo "$@"
  echo 'Missing argument <output directory>.' >&2
  help 1
fi

if [ ${SUITE_SELECT_IMAGE} -lt 0 ]; then
  SUITE_SELECT_IMAGE=${SUITE_DEFAULT_SELECTION}
fi

if [ ${SUITE_SELECT_RUNTIME} -lt 0 ]; then
  SUITE_SELECT_RUNTIME=${SUITE_DEFAULT_SELECTION}
fi

if [ ${SUITE_DEBUG} -gt 0 ] && [ ${#CMDLIST[@]} -ne 1 ]; then
  echo "Error: --debug requires exactly one runtime version specified via -r <ROCM ver>." >&2
  help 1
fi

# --yaml is a path, read by several steps below. A name that is not a file
# makes the first of them, the Triton hash resolution, fail; caught here, the
# error names the actual mistake instead of an empty hash list.
if [[ -n "${SUITE_YAML}" && ! -f "${SUITE_YAML}" ]]; then
  echo "Error: --yaml ${SUITE_YAML}: no such file." >&2
  _suite_yaml_hint="$(dirname "${BASH_SOURCE[0]}")/${SUITE_YAML}.yaml"
  if [[ -f "${_suite_yaml_hint}" ]]; then
    echo "       Did you mean --yaml ${_suite_yaml_hint}?" >&2
  fi
  exit 1
fi

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
. "${SCRIPT_DIR}/common-pin.sh"

# The deprecated spellings become the requirements they stand for.
if [[ -n "${SUITE_FLYDSL_COMMIT}" || -n "${SUITE_FLYDSL_ORIGIN}" ]]; then
  if [[ -n "${SUITE_FLYDSL}" ]]; then
    echo "Error: --flydsl replaces --flydsl_commit/--flydsl_origin; do not give both." >&2
    help 1
  fi
  if [[ -z "${SUITE_FLYDSL_COMMIT}" ]]; then
    echo "Error: --flydsl_origin has no effect without --flydsl_commit." >&2
    help 1
  fi
  echo "Warning: --flydsl_commit/--flydsl_origin are deprecated; use --flydsl 'flydsl @ git+<origin>@<ref>'." >&2
  SUITE_FLYDSL="flydsl @ git+${SUITE_FLYDSL_ORIGIN:-https://github.com/ROCm/FlyDSL}@${SUITE_FLYDSL_COMMIT}"
fi
if [[ -n "${SUITE_TRITON_ORIGIN}" ]]; then
  if [[ -n "${SUITE_TRITON}" ]]; then
    echo "Error: --triton replaces --triton_origin; do not give both." >&2
    help 1
  fi
  # The old meaning: the commit third_party/triton.txt pins, fetched from another origin.
  _triton_pin="${SCRIPT_DIR}/../third_party/triton.txt"
  if ! pin_is_git "${_triton_pin}"; then
    echo "Error: --triton_origin needs a commit to fetch, but third_party/triton.txt pins a published Triton. Use --triton." >&2
    exit 1
  fi
  SUITE_TRITON="triton @ git+${SUITE_TRITON_ORIGIN}@$(pin_requirement_field "${_triton_pin}" sha)" || exit 1
  echo "Warning: --triton_origin is deprecated; use --triton '${SUITE_TRITON}'." >&2
fi

# --flydsl is the switch; --llvm_tarball only modifies how it is honoured.
# Silently ignoring it would be the wrong kind of quiet: someone who passed it
# meant to build FlyDSL from source, and a release that did not is not
# obviously different from one that did until it is on hardware.
if [ -z "${SUITE_FLYDSL}" ]; then
  if [ -n "${SUITE_LLVM_TARBALL}" ]; then
    echo "Error: --llvm_tarball has no effect without --flydsl." >&2
    help 1
  fi
elif [ ${SUITE_SELECT_IMAGE} -le 0 ]; then
  # Same rule one level up, and it has to be stated because the FlyDSL block
  # below sits inside the image branch: a runtime-only build runs with
  # AOTRITON_NOIMAGE_MODE, compiles no kernel of any language, and so has
  # nothing for a FlyDSL wheel to do. Silently completing an hour of LLVM whose
  # output is discarded -- or, worse, silently NOT building it and producing a
  # release the caller believes is FlyDSL-backed -- is the wrong kind of quiet,
  # exactly as above.
  echo "Error: --flydsl has no effect on a runtime-only build (--runtime)." >&2
  echo "       A runtime build compiles no GPU kernels, so no FlyDSL wheel is used." >&2
  help 1
fi

# --asan: AddressSanitizer needs TheRock's clang, which ships only with ROCm
# >= 7.10 (the theRock.Dockerfile path). Every -r must therefore be a TheRock
# (pre-release) version, given as a long nightly string. With no -r, default
# to THEROCK_ASAN_VERSION.
if [ ${SUITE_ASAN} -gt 0 ]; then
  if [[ ${#CMDLIST[@]} -gt 0 ]]; then
    for _ver in "${SUITE_RUNTIME_LIST[@]}"; do
      if ! printf '%s\n%s\n' "7.10" "${_ver}" | sort -V -C; then
        echo "Error: --asan requires TheRock ROCm >= 7.10 (e.g. ${THEROCK_ASAN_VERSION}); got -r ${_ver}." >&2
        exit 1
      fi
    done
  else
    SUITE_RUNTIME_LIST=("${THEROCK_ASAN_VERSION}")
  fi
  IMAGE_ROCMVER="${SUITE_RUNTIME_LIST[-1]}"
  ASAN_MODE="ON"
else
  # Build the GPU image with the last ROCm version in the runtime list.
  IMAGE_ROCMVER="${SUITE_RUNTIME_LIST[-1]}"
  ASAN_MODE="OFF"
fi

echo "SUITE_RUNTIME_LIST ${SUITE_RUNTIME_LIST[@]}"

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
. "${SCRIPT_DIR}/common-vars.sh"
. "${SCRIPT_DIR}/common-therock.sh"
. "${SCRIPT_DIR}/common-docker-user.sh"
. "${SCRIPT_DIR}/common-git-cache.sh"
. "${SCRIPT_DIR}/common-pin.sh"
. "${SCRIPT_DIR}/common-git-https-origin.sh"
# --origin auto: keep the GIT_HTTPS_ORIGIN auto-derived from the tracked
# remote by common-git-https-origin.sh (ssh/git URLs already rewritten to
# https). Any other non-empty value overrides it explicitly.
if [[ -n "${SUITE_ORIGIN}" && "${SUITE_ORIGIN}" != "auto" ]]; then
  GIT_HTTPS_ORIGIN="${SUITE_ORIGIN}"
fi
. "${SCRIPT_DIR}/common-altwheel.sh"

GIT_COMMIT=$(git rev-parse HEAD)

BASE_DOCKER_IMAGE="aotriton:base"

# build base docker image
if [ -z "$(docker images -q ${BASE_DOCKER_IMAGE} 2>/dev/null)" ]; then
  (cd "${SCRIPT_DIR}" && docker build --network=host -t ${BASE_DOCKER_IMAGE} -f base.Dockerfile .)
fi

# GitHub -> local mirror volume. Each build container clones the requested
# commit (GIT_COMMIT) from this local mirror; there is no shared worktree.
MIRROR_VOLUME="aotriton-mirror"
sync_mirror "${MIRROR_VOLUME}" "${GIT_HTTPS_ORIGIN}" "${BASE_DOCKER_IMAGE}"

OUTPUT_DIR="$1"
CACHE_DIR="${OUTPUT_DIR}/.cache"
WHEEL_CACHE_DIR="${CACHE_DIR}/wheels"
mkdir -p "${WHEEL_CACHE_DIR}" "${CACHE_DIR}/pip"
require_writable "${OUTPUT_DIR}" || exit 1

# Triton wheels are only needed for image builds (GPU kernel images embed the wheel).
# Runtime builds consume pre-built wheels from /cache/wheels via WHEEL_CFG.
# Runtime-only ASAN builds skip wheel resolution entirely (WHEEL_CFG=NONE).
WHEEL_CFG="NONE"
FLYDSL_WHEEL_CFG=""
if [[ ${SUITE_SELECT_IMAGE} -gt 0 ]]; then
  TRITON_WHEEL_VERSION_SUFFIX="+aotriton${aotriton_major}.${aotriton_minor}"
  # Explicit, not build_triton_wheels.sh's own --python default, so this
  # script and the altwheel_resolve_config call below can't drift apart if
  # that default ever changes.
  RELEASE_PYVER="3.12"
  # The source yaml: --yaml, whose venvs.default is --triton or else the
  # third_party/triton.txt pin when it names none. One yaml, one code path, from
  # here to the resolved config the build reads.
  altwheel_effective_yaml "${SCRIPT_DIR}/.." "${SUITE_YAML}" "${CACHE_DIR}/tmpconfig.yaml" "${SUITE_TRITON}" || {
    echo "Error: could not work out the Triton to build${SUITE_YAML:+ from ${SUITE_YAML}}." >&2
    exit 1
  }
  bash "${SCRIPT_DIR}/build_triton_wheels.sh" \
    --wheel_output_dir "${WHEEL_CACHE_DIR}" \
    --version_suffix "${TRITON_WHEEL_VERSION_SUFFIX}" \
    --python "${RELEASE_PYVER}" \
    --altwheel_yaml "${CACHE_DIR}/tmpconfig.yaml" || exit 1

  # Resolve wheel configuration for image builds, in place.
  altwheel_resolve_config "${CACHE_DIR}/tmpconfig.yaml" "${WHEEL_CACHE_DIR}" "/cache/wheels" "${RELEASE_PYVER}" || exit 1
  WHEEL_CFG="/cache/tmpconfig.yaml"

  # The FlyDSL compiler wheel, on the Triton wheels' terms: built here, cached
  # under <output>/.cache, handed to the build by path. Skipped unless asked,
  # which keeps an hour of LLVM off the default route.
  #
  # RELEASE_PYVER, not a --flydsl_python: cmake rejects a wheel whose cp tag
  # disagrees with the build venv, so one version, one place.

  # A non-empty LLVM pin makes the source build mandatory: cmake refuses that
  # wheel, so a release without --flydsl would run until configure and
  # die there. pin_line is build_llvm_tarball.sh's reader, which also rejects a
  # file that has grown a second pin.
  #
  FLYDSL_LLVM_PIN="$(pin_line "${SCRIPT_DIR}/../third_party/flydsl-llvm.txt")" || exit 1
  if [[ -z "${SUITE_FLYDSL}" && -n "${FLYDSL_LLVM_PIN}" ]]; then
    # What to build is what flydsl-compiler.txt pins: the very requirement the
    # released wheel was made from, now built here against the pinned LLVM.
    SUITE_FLYDSL="$(pin_line "${SCRIPT_DIR}/../third_party/flydsl-compiler.txt")" || exit 1
    if [[ -z "${SUITE_FLYDSL}" ]]; then
      echo "Error: third_party/flydsl-llvm.txt pins ${FLYDSL_LLVM_PIN}, so this" >&2
      echo "release must build FlyDSL from source, but third_party/flydsl-compiler.txt is empty." >&2
      echo "Pass --flydsl <requirement> explicitly." >&2
      exit 1
    fi
    echo "third_party/flydsl-llvm.txt is non-empty (${FLYDSL_LLVM_PIN})."
    echo "Building ${SUITE_FLYDSL} from source; the pinned wheel cannot be used."
  fi
  if [[ -n "${SUITE_FLYDSL}" ]]; then
    FLYDSL_CACHE_DIR="${CACHE_DIR}/flydsl"
    # The LLVM tarball first, as a step of this script rather than a side
    # effect of the wheel build. It is an input both halves of a release can
    # want -- a Triton wheel built against a custom LLVM is the next one -- so
    # it is produced here and handed down, not owned by whoever happens to need
    # it first. --llvm_tarball skips this and supplies one directly.
    if [[ -n "${SUITE_LLVM_TARBALL}" ]]; then
      LLVM_TARBALL_HOST="$(realpath "${SUITE_LLVM_TARBALL}")"
      if [[ ! -f "${LLVM_TARBALL_HOST}" ]]; then
        echo "Error: --llvm_tarball ${SUITE_LLVM_TARBALL} does not exist." >&2
        exit 1
      fi
    else
      LLVM_ARGS=(
        --tarball_output_dir "${CACHE_DIR}/llvm-tarballs"
        --python "${RELEASE_PYVER}"
      )
      LLVM_TARBALL_HOST=$(bash "${SCRIPT_DIR}/build_llvm_tarball.sh" "${LLVM_ARGS[@]}")
      if [[ -z "${LLVM_TARBALL_HOST}" ]]; then
        echo "Error: build_llvm_tarball.sh produced no tarball." >&2
        exit 1
      fi
    fi
    FLYDSL_ARGS=(
      --wheel_output_dir "${FLYDSL_CACHE_DIR}"
      --flydsl "${SUITE_FLYDSL}"
      --python "${RELEASE_PYVER}"
      --version_suffix ".aotriton${aotriton_major}.${aotriton_minor}"
    )
    FLYDSL_ARGS+=(--llvm_tarball "${LLVM_TARBALL_HOST}")
    FLYDSL_WHEEL_HOST=$(bash "${SCRIPT_DIR}/build_flydsl_wheel.sh" "${FLYDSL_ARGS[@]}")
    if [[ -z "${FLYDSL_WHEEL_HOST}" ]]; then
      echo "Error: build_flydsl_wheel.sh produced no wheel for ${SUITE_FLYDSL}." >&2
      exit 1
    fi
    # CACHE_DIR is bind-mounted at /cache inside the build container, so the
    # path the build sees is the host path with that one prefix swapped --
    # same translation the Triton wheels get.
    FLYDSL_WHEEL_CFG="/cache/flydsl/$(basename "${FLYDSL_WHEEL_HOST}")"
  fi
fi

function build_inside() {
  rocmver="$1"
  TARGETS="$2"
  ASAN_MODE="${3:-OFF}"
  ARCH_LIST="${4:-ALL}"
  DOCKER_IMAGE="aotriton:buildenv-rocm${rocmver}"
  if [ -z "$(docker images -q ${DOCKER_IMAGE} 2>/dev/null)" ]; then
    if printf '%s\n%s\n' "7.10" "${rocmver}" | sort -V -C; then
      DOCKERFILE="theRock.Dockerfile"
      BUILD_ARG=(--build-arg "THEROCK_VERSION=${rocmver}")
      BUILD_ARG+=(--build-arg \
        "THEROCK_PIP_INDEX_URL=$(therock_pip_index_url "${rocmver}")")
    else
      DOCKERFILE="rocm.Dockerfile"
      BUILD_ARG=(--build-arg "ROCM_VERSION_IN_URL=${rocmver}")
    fi
    (cd "${SCRIPT_DIR}" && docker build --network=host -t ${DOCKER_IMAGE} \
      "${BUILD_ARG[@]}" \
      -f ${DOCKERFILE} .)
  fi
  EXTRA_ENV=()
  if [[ "${ASAN_MODE}" == "ON" ]]; then
    EXTRA_ENV+=(-e "TRITON_ENABLE_ASAN=1")
  fi
  # By environment rather than as a fifth positional: runc-manylinux-build-tar.sh's
  # argument list is a fixed shape shared with anything else that drives it, and
  # this is optional in a way TARGETS/WHEEL_CFG/ASAN_MODE/ARCH_LIST are not.
  # Named for the cmake variable it becomes, so there is one name to grep for.
  if [[ -n "${FLYDSL_WHEEL_CFG}" ]]; then
    EXTRA_ENV+=(-e "AOTRITON_USE_LOCAL_FLYDSL_WHEEL=${FLYDSL_WHEEL_CFG}")
  fi
  TTY_FLAGS=()
  [ ${SUITE_DEBUG} -gt 0 ] && TTY_FLAGS=(-t -e SUITE_DEBUG=1)
  set -x
  docker run --network=host -i --rm \
    "${DOCKER_USER_ARGS[@]}" \
    -v ${MIRROR_VOLUME}:/mirror:ro \
    --mount "type=bind,source=$(realpath ${SCRIPT_DIR}/runc-manylinux-build-tar.sh),target=/tmp/runc-manylinux-build-tar.sh,readonly" \
    --mount "type=bind,source=$(realpath ${OUTPUT_DIR}),target=/output" \
    --mount "type=bind,source=$(realpath ${CACHE_DIR}),target=/cache" \
    --tmpfs "/scratch:exec" \
    -e AOTRITON_SOURCE_PATH=/scratch/src/aotriton \
    -e AOTRITON_BUILD_PATH=/scratch/build/aotriton \
    -e AOTRITON_INSTALL_PREFIX=/scratch/install \
    -e AOTRITON_GIT_COMMIT=${GIT_COMMIT} \
    -e PIP_CACHE_DIR=/cache/pip \
    "${EXTRA_ENV[@]}" \
    "${TTY_FLAGS[@]}" \
    -w / \
    ${DOCKER_IMAGE} \
    bash -l /tmp/runc-manylinux-build-tar.sh \
    "${TARGETS}" "${WHEEL_CFG}" "${ASAN_MODE}" "${ARCH_LIST}"
}

# One IMAGE_ROCMVER invocation serves both: gpu builds the images, common caches
# the archive the runtime loop links instead of recompiling. Must precede it.
PREBUILD_TARGETS=()
[ ${SUITE_SELECT_IMAGE} -gt 0 ] && PREBUILD_TARGETS+=(gpu)
[ ${SUITE_SELECT_RUNTIME} -gt 0 ] && PREBUILD_TARGETS+=(common)
PREBUILD=$(IFS=,; echo "${PREBUILD_TARGETS[*]}")
if [ -n "${PREBUILD}" ]; then
  build_inside "${IMAGE_ROCMVER}" "${PREBUILD}" "${ASAN_MODE}" "${SUITE_ARCH}"
fi

if [ ${SUITE_SELECT_RUNTIME} -gt 0 ]; then
  for rocmver in "${SUITE_RUNTIME_LIST[@]}"; do
    build_inside "${rocmver}" runtime "${ASAN_MODE}" "${SUITE_ARCH}"
  done
fi
