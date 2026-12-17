# Copyright © 2023-2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.27 FATAL_ERROR)

project(AOTriton CXX C ASM)

# Version numbers
set(AOTRITON_VERSION_MAJOR_INT 0)
set(AOTRITON_VERSION_MINOR_INT 16)
set(AOTRITON_VERSION_PATCH_INT 0)
# Must have integer-suffix, other 0 generates
# /* #undef AOTRITON_VERSION_MAJOR */
# in config.h
set(AOTRITON_VERSION_MAJOR "${AOTRITON_VERSION_MAJOR_INT}u")
set(AOTRITON_VERSION_MINOR "${AOTRITON_VERSION_MINOR_INT}u")
set(AOTRITON_VERSION_PATCH "${AOTRITON_VERSION_PATCH_INT}u")
if(DEFINED ENV{AOTRITON_CI_SUPPLIED_SHA1})
  set(AOTRITON_GIT_SHA1 $ENV{AOTRITON_CI_SUPPLIED_SHA1})
else()
  execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
    OUTPUT_VARIABLE AOTRITON_GIT_SHA1
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()
if(AOTRITON_GIT_SHA1)
  message(STATUS "[AOTriton] Use SHA1 ${AOTRITON_GIT_SHA1}.")
else()
  message(FATAL_ERROR "[AOTriton] Cannot identify Git Commit SHA1 from command `git rev-parse HEAD`.\nIf you are building AOTriton without git clone, define AOTRITON_CI_SUPPLIED_SHA1.")
endif()

if(DEFINED ENV{AOTRITON_GIT_TREESHA1})
  set(AOTRITON_GIT_TREESHA1 $ENV{AOTRITON_GIT_TREESHA1})
else()
  execute_process(
    COMMAND git rev-parse HEAD^{tree}
    WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
    OUTPUT_VARIABLE AOTRITON_GIT_TREESHA1
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()
if(AOTRITON_GIT_TREESHA1)
  message(STATUS "[AOTriton] Use tree SHA1 ${AOTRITON_GIT_TREESHA1}.")
else()
  message(FATAL_ERROR "[AOTriton] Cannot identify Git tree SHA1 from command `git rev-parse HEAD^{tree}`.\nIf you are building AOTriton without git clone, define AOTRITON_GIT_TREESHA1.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_C_USE_RESPONSE_FILE_FOR_OBJECTS   ON)
set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_OBJECTS ON)
set(CMAKE_NINJA_FORCE_RESPONSE_FILE         ON)
set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_LIBRARIES ON)


function(check_ccache CCACHE_FOUND item)
  if(WIN32)
    execute_process(COMMAND ${item} --print-version OUTPUT_VARIABLE CCACHE_VERSION)
	if(CCACHE_VERSION VERSION_LESS "4.12")
      set(${CCACHE_FOUND} FALSE PARENT_SCOPE)
	  message(STATUS "[AOTriton] skipping ccache version ${CCACHE_VERSION}")
    else()
	  set(${CCACHE_FOUND} TRUE PARENT_SCOPE)
	  message(STATUS "[AOTriton] using ccache version ${CCACHE_VERSION}")
    endif()
  else()
	# keep original behavior when not Windows
    set(${CCACHE_FOUND} TRUE PARENT_SCOPE)
  endif()
endfunction()

find_program(CCACHE_FOUND ccache VALIDATOR check_ccache)
if(CCACHE_FOUND)
  set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_FOUND})
  set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_FOUND})
  message(STATUS "[AOTriton] ccache found and enabled")
else()
  message(STATUS "[AOTriton] ccache not found")
endif()
message(STATUS "[AOTriton] Triton's caching system is parallel to ccache and always enabled.")

if(MSVC)
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /utf-8 /Zc:preprocessor")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /utf-8 /Zc:preprocessor")
  message(STATUS "[AOTriton] MSVC: /utf-8 and /Zc:preprocessor set for all C/C++ source files.")
else()
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -finput-charset=UTF-8")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -finput-charset=UTF-8")
  message(STATUS "[AOTriton] UTF-8 input character is set for all C/C++ source files.")
endif()

set(AOTRITON_MIN_PYTHON 3.12 CACHE STRING "Minimal Python version for find_package.")
if(AOTRITON_MIN_PYTHON VERSION_LESS "3.12")
  message(FATAL_ERROR "AOTRITON_MIN_PYTHON is ${AOTRITON_MIN_PYTHON}, but Python 3.12 is the minimum the code supports. If this is a stale value cached by an older configure, pass -DAOTRITON_MIN_PYTHON=3.12 or use a fresh build directory.")
endif()

find_package(Python ${AOTRITON_MIN_PYTHON} COMPONENTS Interpreter REQUIRED)
# Sets ROCM_PATH and CMAKE_PREFIX_PATH (env, then `rocm-sdk`, then /opt/rocm),
# then find_package(hip REQUIRED).
include(cmake/LoadHIP.cmake)

set(VENV_DIR "${CMAKE_CURRENT_BINARY_DIR}/venv" CACHE STRING "Virtual Environment Directory")
option(AOTRITON_NO_PYTHON "Disable python binding build" OFF)
option(PYAOTRITON_ABI3 "Build pyaotriton against the Python stable ABI (abi3, Python 3.12+), so one build works with any later Python. It loads nanobind's runtime from the nanobind-backend package, which must be installed wherever pyaotriton is imported. OFF builds a module specific to the build Python instead." ON)
option(AOTRITON_ENABLE_ASAN "Enable Address Sanitizer (g++). Implies -g" OFF)
option(AOTRITON_ENABLE_ASAN_CLANG "Enable Address Sanitizer using Clang (e.g. theRock clang++). Implies -g" OFF)
option(AOTRITON_BUILD_FOR_TUNING "Build all GPU kernels and set -DAOTRITON_BUILD_FOR_TUNING=1 (=0 otherwise)" OFF)
set(AOTRITON_BUILD_FOR_TUNING_BUT_SKIP_KERNEL "" CACHE STRING "Use tuning database for certain kernels when AOTRITON_BUILD_FOR_TUNING=ON")
option(AOTRITON_ENABLE_FP32_INPUTS "Enable FP32 support." ON)
option(AOTRITON_NOIMAGE_MODE "Only build C++ Shim part. Kernel image builds are disabled" OFF)
option(AOTRITON_COMMON_LIBRARY_ONLY_MODE "Only build v3src/common/, the half of the runtime calling no real HIP function. Implies AOTRITON_NOIMAGE_MODE=ON and AOTRITON_NO_PYTHON=ON" OFF)
if(AOTRITON_COMMON_LIBRARY_ONLY_MODE)
  # Normal variables, not FORCEd cache entries. A cache entry would outlive the
  # mode that set it: reconfiguring the same build tree with
  # AOTRITON_COMMON_LIBRARY_ONLY_MODE=OFF leaves ON behind, because option()
  # never overwrites an existing cache entry -- and that build then silently
  # produces no kernel images and no Python bindings.
  set(AOTRITON_NOIMAGE_MODE ON)
  set(AOTRITON_NO_PYTHON ON)
endif()
set(AOTRITON_COMMON_LIBRARY "" CACHE PATH "Path to a prebuilt aotriton_common static library to link into aotriton_v2, instead of compiling v3src/common/")
if(AOTRITON_COMMON_LIBRARY_ONLY_MODE AND AOTRITON_COMMON_LIBRARY)
  # Contradictory: the first builds and installs aotriton_common, the second
  # reuses a prebuilt one as an IMPORTED target -- which install(TARGETS)
  # rejects, with an error naming neither option.
  message(FATAL_ERROR
    "AOTRITON_COMMON_LIBRARY_ONLY_MODE builds aotriton_common; "
    "AOTRITON_COMMON_LIBRARY reuses a prebuilt one. Set at most one of them.")
endif()
# Checked here rather than in v3src/ so they fire before the (much slower)
# image-build prerequisites, which would otherwise report first.
if(AOTRITON_COMMON_LIBRARY AND NOT AOTRITON_NOIMAGE_MODE)
  message(FATAL_ERROR
    "AOTRITON_COMMON_LIBRARY reuses a prebuilt archive and so skips the code "
    "generator, but kernel image builds need the rules it emits. Set "
    "AOTRITON_NOIMAGE_MODE=ON, or unset AOTRITON_COMMON_LIBRARY.")
endif()
if(AOTRITON_COMMON_LIBRARY AND AOTRITON_BUILD_FOR_TUNING)
  message(FATAL_ERROR
    "AOTRITON_BUILD_FOR_TUNING regenerates and recompiles the shim, which a "
    "prebuilt AOTRITON_COMMON_LIBRARY already contains. Set at most one.")
endif()
# Allow setting AOTRITON_DEBUG_SKIP_TRITON_KERNELS from env var, accept CMake values
# (1/ON/TRUE), overridden by explicit -D
set(_AOTRITON_SKIP_TRITON_DEFAULT OFF)
if(DEFINED ENV{AOTRITON_DEBUG_SKIP_TRITON_KERNELS})
  set(_AOTRITON_SKIP_TRITON_ENV "$ENV{AOTRITON_DEBUG_SKIP_TRITON_KERNELS}")
  if(_AOTRITON_SKIP_TRITON_ENV)
    set(_AOTRITON_SKIP_TRITON_DEFAULT ON)
  endif()
endif()
option(AOTRITON_DEBUG_SKIP_TRITON_KERNELS "DEBUG ONLY. Make the code generator emit no Triton image rules, so other backends (flyc, aiter) can be iterated on without paying for tens of thousands of Triton compiles. C++ shims and the Triton wheel install are unaffected; other backends still reach aotriton.images normally. Settable via -D or the environment variable of the same name. Produces an INCOMPLETE image set: do not ship the result." ${_AOTRITON_SKIP_TRITON_DEFAULT})
# Reported AFTER option() resolves, and reporting the EFFECTIVE value: printing the
# environment's contribution beforehand reads as "this is what you are getting" in
# precisely the case where it is not -- `AOTRITON_DEBUG_SKIP_TRITON_KERNELS=1 cmake
# -DAOTRITON_DEBUG_SKIP_TRITON_KERNELS=OFF`, where the -D wins and the env is inert.
if(DEFINED ENV{AOTRITON_DEBUG_SKIP_TRITON_KERNELS})
  message(STATUS
    "[AOTriton] AOTRITON_DEBUG_SKIP_TRITON_KERNELS is "
    "${AOTRITON_DEBUG_SKIP_TRITON_KERNELS} (environment supplied "
    "'${_AOTRITON_SKIP_TRITON_ENV}' as the default; -D or a value cached by an "
    "earlier configure of this build directory takes precedence).")
endif()
option(AOTRITON_INHERIT_SYSTEM_SITE_TRITON "Use system site packages and verify triton availability instead of installing a Triton wheel" OFF)
set(_triton_pep508_doc "Install Triton with pip from this PEP 508 requirement (e.g. triton==3.9.0) or local wheel path, instead of the one third_party/triton.txt pins.")
set(AOTRITON_TRITON_WHEEL_PEP508 "" CACHE STRING "${_triton_pep508_doc}")
set(AOTRITON_USE_LOCAL_TRITON_WHEEL "" CACHE STRING "Deprecated alias of AOTRITON_TRITON_WHEEL_PEP508.")
# Move the alias into the new name and clear it, so a reused build directory
# that cached the alias keeps working. The new name wins if both are set.
if(AOTRITON_USE_LOCAL_TRITON_WHEEL)
  if(NOT AOTRITON_TRITON_WHEEL_PEP508)
    message(DEPRECATION "AOTRITON_USE_LOCAL_TRITON_WHEEL is deprecated, use AOTRITON_TRITON_WHEEL_PEP508.")
    set(AOTRITON_TRITON_WHEEL_PEP508 "${AOTRITON_USE_LOCAL_TRITON_WHEEL}" CACHE STRING "${_triton_pep508_doc}" FORCE)
  elseif(NOT AOTRITON_TRITON_WHEEL_PEP508 STREQUAL AOTRITON_USE_LOCAL_TRITON_WHEEL)
    message(WARNING "Ignoring deprecated AOTRITON_USE_LOCAL_TRITON_WHEEL=${AOTRITON_USE_LOCAL_TRITON_WHEEL}; AOTRITON_TRITON_WHEEL_PEP508=${AOTRITON_TRITON_WHEEL_PEP508} takes precedence.")
  endif()
  set(AOTRITON_USE_LOCAL_TRITON_WHEEL "" CACHE STRING "Deprecated alias of AOTRITON_TRITON_WHEEL_PEP508." FORCE)
endif()
set(AOTRITON_FLYDSL_PEP508 "" CACHE STRING "Install FlyDSL from this PEP 508 requirement (e.g. flydsl==0.4.2, or flydsl @ file:///abs/x.whl) or from an absolute path to a local .whl, instead of third_party/flydsl-compiler.txt.")
set(AOTRITON_USE_LOCAL_FLYDSL_WHEEL "" CACHE STRING "Deprecated alias of AOTRITON_FLYDSL_PEP508.")
# Same alias handling as AOTRITON_USE_LOCAL_TRITON_WHEEL above.
if(AOTRITON_USE_LOCAL_FLYDSL_WHEEL)
  if(NOT AOTRITON_FLYDSL_PEP508)
    message(DEPRECATION "AOTRITON_USE_LOCAL_FLYDSL_WHEEL is deprecated, use AOTRITON_FLYDSL_PEP508.")
    set(AOTRITON_FLYDSL_PEP508 "${AOTRITON_USE_LOCAL_FLYDSL_WHEEL}" CACHE STRING "Install FlyDSL from this PEP 508 requirement or local wheel path, instead of third_party/flydsl-compiler.txt." FORCE)
  elseif(NOT AOTRITON_FLYDSL_PEP508 STREQUAL AOTRITON_USE_LOCAL_FLYDSL_WHEEL)
    message(WARNING "Ignoring deprecated AOTRITON_USE_LOCAL_FLYDSL_WHEEL=${AOTRITON_USE_LOCAL_FLYDSL_WHEEL}; AOTRITON_FLYDSL_PEP508=${AOTRITON_FLYDSL_PEP508} takes precedence.")
  endif()
  set(AOTRITON_USE_LOCAL_FLYDSL_WHEEL "" CACHE STRING "Deprecated alias of AOTRITON_FLYDSL_PEP508." FORCE)
endif()
set(AOTRITON_GPU_BUILD_TIMEOUT "8.0" CACHE STRING "GPU kernel compiler times out after X minutes. 0 for indefinite. Highly recommended if AOTRITON_BUILD_FOR_TUNING=On.")
option(AOTRITON_TERMINATE_WHEN_GPU_BUILD_TIMEOUT "compile.py will return error when GPU built timeout. Defensive option for CI" OFF)
set(AOTRITON_TARGET_ARCH "gfx90a;gfx942;gfx950;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1170;gfx1171;gfx1201;gfx1200;gfx1250;gfx1250-strict" CACHE STRING "Target GPU Architecture. Select all GPUs within the given list")
set(TARGET_GPUS "OBSOLETE" CACHE STRING "OBSOLETE. To select only one GPU, use AOTRITON_TARGET_ARCH or AOTRITON_OVERRIDE_TARGET_GPUS.")
set(AOTRITON_OVERRIDE_TARGET_GPUS "" CACHE STRING "Override AOTRITON_TARGET_ARCH, and only build for GPUs within this list.")
set(AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE "" CACHE STRING "Specify how to use alternative Triton wheels for different architectures in a YAML config file (resolved format -- see docs/AltWheelExample.yaml).")
# Do not remove: lets a build use a tuning database from outside the modules
# (e.g. one exported from Tuner v3.5 to evaluate before committing it). See
# CLAUDE.md.
set(AOTRITON_EXTERNAL_TUNING_DATABASE "" CACHE PATH "Build with a tuning database from outside the modules: <dir>/<family>/database replaces modules/<family>/database for each family present in <dir>. E.g. a database exported from Tuner v3.5 to evaluate before committing it.")

if(AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE)
  cmake_path(IS_ABSOLUTE AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE altwheel_yaml_is_absolute)
  if(NOT ${altwheel_yaml_is_absolute})
    message(FATAL_ERROR "AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE must be absolute path, but configured as ${AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE}")
  endif()
  if(AOTRITON_TRITON_WHEEL_PEP508)
    message(FATAL_ERROR "AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE and AOTRITON_TRITON_WHEEL_PEP508 are mutually exclusive -- the altwheel config's own .venvs.default entry supplies the default Triton wheel.")
  endif()
endif()

# AOTRITON_FLYDSL_PEP508 is either a wheel file (an absolute path) or a PEP 508
# requirement. Validate the file before the venv is built, not four minutes into
# ninja. The ABI-tag check needs VENV_BIN_PYTHON and so lives with the rest of the
# flydsl handling further down.
# Percent-decode TEXT (a file URI's path): "%2B" -> "+", "%20" -> " ", "%C3%A9" -> its UTF-8
# bytes. "%25" last, so that "%2541" is "%41" and not decoded twice.
function(aotriton_url_decode TEXT OUT)
  string(REGEX MATCHALL "%[0-9A-Fa-f][0-9A-Fa-f]" _escapes "${TEXT}")
  list(REMOVE_DUPLICATES _escapes)
  foreach(_escape IN LISTS _escapes)
    if(NOT _escape STREQUAL "%25")
      string(SUBSTRING "${_escape}" 1 2 _hex)
      math(EXPR _code "0x${_hex}")
      string(ASCII ${_code} _char)
      string(REPLACE "${_escape}" "${_char}" TEXT "${TEXT}")
    endif()
  endforeach()
  string(REPLACE "%25" "%" TEXT "${TEXT}")
  set(${OUT} "${TEXT}" PARENT_SCOPE)
endfunction()

# The local wheel file a requirement names: the requirement itself if it is an absolute path
# ending in .whl (a path may hold spaces or '@'), or the path of a `name @ file:///<path>.whl`
# direct reference (its path percent-encoded, as a URI), with an optional `; marker` after it.
# Empty for anything else. The file need not exist.
function(aotriton_local_wheel REQUIREMENT OUT)
  set(_path "")
  cmake_path(IS_ABSOLUTE REQUIREMENT _is_absolute)
  if(_is_absolute AND REQUIREMENT MATCHES "\\.whl$")
    set(_path "${REQUIREMENT}")
  elseif(REQUIREMENT MATCHES "@ *file://(/[^ ;]*\\.whl) *(;.*)?$")
    aotriton_url_decode("${CMAKE_MATCH_1}" _path)
  endif()
  set(${OUT} "${_path}" PARENT_SCOPE)
endfunction()

set(AOTRITON_FLYDSL_LOCAL_WHEEL "")       # the wheel file AOTRITON_FLYDSL_PEP508 names, if any
set(AOTRITON_FLYDSL_WHEEL_NAME "")        # its file name, for the ABI-tag check and the tripwire
if(AOTRITON_FLYDSL_PEP508)
  aotriton_local_wheel("${AOTRITON_FLYDSL_PEP508}" AOTRITON_FLYDSL_LOCAL_WHEEL)
  if(AOTRITON_FLYDSL_LOCAL_WHEEL)
    if(NOT EXISTS "${AOTRITON_FLYDSL_LOCAL_WHEEL}")
      message(FATAL_ERROR "AOTRITON_FLYDSL_PEP508 does not exist: ${AOTRITON_FLYDSL_LOCAL_WHEEL}")
    endif()
    cmake_path(GET AOTRITON_FLYDSL_LOCAL_WHEEL FILENAME AOTRITON_FLYDSL_WHEEL_NAME)
  elseif(AOTRITON_FLYDSL_PEP508 MATCHES "\\.whl$" AND NOT AOTRITON_FLYDSL_PEP508 MATCHES "[ @=<>!~;]")
    # The pip install runs with the build directory as cwd, so a relative path would resolve
    # against the wrong root instead of failing loudly.
    message(FATAL_ERROR "AOTRITON_FLYDSL_PEP508 names a wheel file, which must be an absolute path (or write flydsl @ file:///abs/x.whl), but configured as ${AOTRITON_FLYDSL_PEP508}")
  elseif(AOTRITON_FLYDSL_PEP508 MATCHES "@ *file:" AND NOT AOTRITON_FLYDSL_PEP508 MATCHES "@ *file:///")
    message(FATAL_ERROR "AOTRITON_FLYDSL_PEP508: a file: URL needs an absolute path (file:///...), configured as ${AOTRITON_FLYDSL_PEP508}")
  endif()
endif()

# third_party/flydsl-llvm.txt is a TRIPWIRE, not a script input, and it is the one
# of the three pins that is expected to be empty. It is non-empty only while
# upstream LLVM is known to miscompile something the released flydsl wheel was
# built with -- today, AMDGPU register spills, which go wrong precisely at the head
# dimensions that spill and come back as wrong numbers rather than a build failure.
#
# So a non-empty pin plus the pinned wheel is the one combination that must not
# proceed: no gate short of a numerical test would notice. "Empty" means no
# non-comment, non-blank line, which lets the steady state keep the comment that
# says what the file is for.
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/third_party/flydsl-llvm.txt" FLYDSL_LLVM_LINES ENCODING UTF-8)
set(FLYDSL_LLVM_PIN "")
foreach(_line IN LISTS FLYDSL_LLVM_LINES)
  string(STRIP "${_line}" _line)
  if(_line AND NOT _line MATCHES "^#")
    set(FLYDSL_LLVM_PIN "${_line}")
    break()
  endif()
endforeach()
if(FLYDSL_LLVM_PIN AND NOT AOTRITON_NOIMAGE_MODE AND NOT AOTRITON_FLYDSL_WHEEL_NAME)
  message(FATAL_ERROR
    "third_party/flydsl-llvm.txt pins ${FLYDSL_LLVM_PIN}, which means the FlyDSL "
    "wheel this release needs cannot be the one third_party/flydsl-compiler.txt "
    "names: that wheel is built against an LLVM known to miscompile register "
    "spills, and the result is wrong kernels rather than absent ones. Pass a prebuilt "
    "wheel whose LLVM has the fix as -DAOTRITON_FLYDSL_PEP508=<abs path to .whl> (or a "
    "file:/// requirement); this check cannot tell which LLVM it used. To build one against "
    "the pinned LLVM:\n"
    "    bash .ci/build_flydsl_wheel.sh --wheel_output_dir <dir> --flydsl \"flydsl @ git+<origin>@<sha>\"\n"
    "Any other requirement, including the one flydsl-compiler.txt holds, makes pip build "
    "FlyDSL against its default LLVM, so it is refused here. "
    "(.ci/build-test.sh: --flydsl_wheel). Once upstream LLVM is fixed and "
    "flydsl-compiler.txt moves to a wheel built against it, empty this file.")
endif()

# The compiler pin itself, read the same way, for the checks beside the
# `pip install -r` that consumes it. Read here rather than there so both pins
# are parsed in one place and by identical rules.
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/third_party/flydsl-compiler.txt" FLYDSL_COMPILER_LINES ENCODING UTF-8)
set(FLYDSL_COMPILER_PIN "")
foreach(_line IN LISTS FLYDSL_COMPILER_LINES)
  string(STRIP "${_line}" _line)
  if(_line AND NOT _line MATCHES "^#")
    set(FLYDSL_COMPILER_PIN "${_line}")
    break()
  endif()
endforeach()

# Early failure for python binding
if(NOT AOTRITON_NO_PYTHON)
  cmake_policy(SET CMP0148 NEW)  # Disable outdated FindPythonInterp/FindPythonLibs
  # Development.Module is enough to build an extension: it needs neither
  # libpython nor an embeddable runtime.
  find_package(Python ${AOTRITON_MIN_PYTHON} COMPONENTS Interpreter Development.Module REQUIRED)

  # Must use Python_EXECUTABLE (the cmake-invoking python), NOT VENV_BIN_PYTHON.
  # Workflow: (user's python env) -> cmake & ninja -> test aotriton.
  # pyaotriton must be ABI-compatible with the test environment, and VENV_DIR
  # must never have torch. Building needs no torch at all: lazy_tensor uses the
  # libtorch stable ABI (bindings/lazy_tensor/torch_stable_min.h), and torch is
  # only needed when pyaotriton is imported.

  # nanobind and nanobind-backend are build dependencies of the extension
  # (requirements.txt); ask the interpreter where nanobind's CMake files are.
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE
                  OUTPUT_VARIABLE nanobind_DIR)
  find_package(nanobind CONFIG REQUIRED)
endif()

# Resolve name conflicts with suffix
set(AOTRITON_NAME_SUFFIX "" CACHE STRING "Add suffix to namespace and library file name. This is to resolve name conflicts with PyTorch's AOTriton during testing.")
if(AOTRITON_NAME_SUFFIX)
  set(AOTRITON_ENABLE_SUFFIX ON)
else()
  set(AOTRITON_ENABLE_SUFFIX OFF)
endif()

if(NOT TARGET_GPUS STREQUAL "OBSOLETE")
  message(FATAL_ERROR "TARGET_GPUS is OBSOLETE in Dispatcher V3. Use AOTRITON_TARGET_ARCH or AOTRITON_OVERRIDE_TARGET_GPUS.")
endif()

include(GNUInstallDirs)
configure_file(include/aotriton/config.h.in include/aotriton/config.h)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/aotriton/config.h
  DESTINATION ${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_INCLUDEDIR}/aotriton)

# Kernel Storage V2 uses xz/LZMA for compression
# Prefer CMake's FindLibLZMA; fall back to pkg-config (UNIX) or liblzma's own
# CONFIG package (elsewhere) when it finds nothing.
add_library(lzma_interface INTERFACE)
find_package(LibLZMA)
if(LibLZMA_FOUND)
  message(STATUS "[AOTriton] LibLZMA found: ${LIBLZMA_VERSION_STRING}")
  target_link_libraries(lzma_interface INTERFACE LibLZMA::LibLZMA)
elseif(UNIX)
  message(STATUS "[AOTriton] FindLibLZMA found nothing, falling back to pkg-config")
  include(FindPkgConfig)
  pkg_search_module(LZMA REQUIRED liblzma)
  target_link_libraries(lzma_interface INTERFACE ${LZMA_LIBRARIES})
  target_link_directories(lzma_interface INTERFACE ${LZMA_LIBRARY_DIRS})
  target_include_directories(lzma_interface INTERFACE ${LZMA_INCLUDE_DIRS})
else()
  find_package(liblzma REQUIRED CONFIG)
  message(STATUS "[AOTriton] liblzma found: ${liblzma_VERSION}")
  target_link_libraries(lzma_interface INTERFACE liblzma::liblzma)
endif()

if(AOTRITON_ENABLE_ASAN AND AOTRITON_ENABLE_ASAN_CLANG)
  message(FATAL_ERROR "AOTRITON_ENABLE_ASAN and AOTRITON_ENABLE_ASAN_CLANG are mutually exclusive.")
endif()
if(AOTRITON_ENABLE_ASAN)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -fsanitize=address -fno-omit-frame-pointer")
endif()
if(AOTRITON_ENABLE_ASAN_CLANG)
  # theRock clang++ flags: shared libasan avoids link-order issues with HIP;
  # asan-use-private-alias avoids false ODR violations across DSOs.
  add_compile_options(-g -fsanitize=address -shared-libasan -fno-omit-frame-pointer
                      -Wno-cast-function-type-strict -fclang-abi-compat=17
                      -mllvm -asan-use-private-alias=1)
  add_link_options(-fsanitize=address -shared-libasan -fno-omit-frame-pointer)
endif()

set(Python_ARTIFACTS_INTERACTIVE TRUE)

# Not a target, we need to override Python_EXECUTABLE later
if(AOTRITON_INHERIT_SYSTEM_SITE_TRITON)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m venv --system-site-packages "${VENV_DIR}")
else()
  execute_process(COMMAND "${Python_EXECUTABLE}" -m venv "${VENV_DIR}")
endif()

set(ENV{VIRTUAL_ENV} "${VENV_DIR}")
message("VENV_DIR ${VENV_DIR}")
if(WIN32)
  set(VENV_REL_PYTHON "Scripts/python")
  set(VENV_REL_TRITON "triton/_C/libtriton.pyd")
else()
  set(VENV_REL_PYTHON "bin/python")
  set(VENV_REL_TRITON "triton/_C/libtriton.so")
endif()
set(VENV_BIN_PYTHON "${VENV_DIR}/${VENV_REL_PYTHON}")

execute_process(COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR} "${VENV_BIN_PYTHON}" -c "import site; print(site.getsitepackages()[0], end='')" OUTPUT_VARIABLE VENV_SITE)
# string(STRIP "${VENV_SITE}" VENV_SITE)
message("VENV_SITE ${VENV_SITE}")

execute_process(COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR} "${VENV_BIN_PYTHON}" -m pip install -r "${CMAKE_CURRENT_LIST_DIR}/requirements.txt")

# Install the `aotriton` code-generation package (python/ -> aotriton) into the venv
# so `python -m aotriton.<tool>` resolves. A full install (NOT -e): the build venv is
# disposable and a non-editable install avoids leaking a .pth into the user's tree.
# Configure-time (execute_process) because aotriton.generate is invoked at configure
# time below (it must already be importable).
execute_process(COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR} "${VENV_BIN_PYTHON}" -m pip install "${CMAKE_CURRENT_LIST_DIR}"
  COMMAND_ERROR_IS_FATAL ANY)

# Shallow checkout of TAG of ORIGIN in DIR, kept current across configures: cloned if missing;
# otherwise left alone while HEAD is exactly TAG of ORIGIN, and refreshed when either changed
# (a fork pinned at the same tag name is another tree). Needs GIT_EXECUTABLE.
function(aotriton_git_checkout_tag DIR ORIGIN TAG)
  if(NOT EXISTS "${DIR}/.git")
    get_filename_component(_parent "${DIR}" DIRECTORY)
    get_filename_component(_name "${DIR}" NAME)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} clone --depth 1 --branch ${TAG} ${ORIGIN} ${_name}
      WORKING_DIRECTORY "${_parent}"
      COMMAND_ERROR_IS_FATAL ANY)
    return()
  endif()
  # Avoid a network fetch on every configure.
  execute_process(
    COMMAND ${GIT_EXECUTABLE} describe --tags --exact-match HEAD
    WORKING_DIRECTORY "${DIR}"
    RESULT_VARIABLE _describe_result
    OUTPUT_VARIABLE _current_tag
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} remote get-url origin
    WORKING_DIRECTORY "${DIR}"
    OUTPUT_VARIABLE _current_origin
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_describe_result EQUAL 0 AND _current_tag STREQUAL "${TAG}" AND _current_origin STREQUAL "${ORIGIN}")
    return()
  endif()
  # One command per execute_process, as cmake documents for sequences. Fetch from the URL
  # itself and record it as `origin` LAST: if the fetch or checkout fails, the next configure
  # must still see the old origin and try again, not accept the old sources as current. The
  # refspec's '+' lets the same tag name from another origin replace the local tag.
  execute_process(COMMAND ${GIT_EXECUTABLE} fetch --depth 1 ${ORIGIN} +refs/tags/${TAG}:refs/tags/${TAG}
                  WORKING_DIRECTORY "${DIR}" COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND ${GIT_EXECUTABLE} checkout ${TAG}
                  WORKING_DIRECTORY "${DIR}" COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND ${GIT_EXECUTABLE} remote set-url origin ${ORIGIN}
                  WORKING_DIRECTORY "${DIR}" COMMAND_ERROR_IS_FATAL ANY)
endfunction()

# FIELD (requirement, origin, ref, sha or commit) of the one PEP 508 requirement a
# third_party/*.txt pin file holds, read by python/altwheel.py like every other reader of
# these pins. Needs the venv with the aotriton package installed, i.e. any use after the
# pip install above.
function(aotriton_pin_field PIN_FILE FIELD OUT)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR} "${VENV_BIN_PYTHON}"
    -m aotriton.altwheel pin --file "${PIN_FILE}" --field ${FIELD}
    OUTPUT_VARIABLE _out
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  # Editing the pin reconfigures.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PIN_FILE}")
  set(${OUT} "${_out}" PARENT_SCOPE)
endfunction()

# pip install a PEP 508 REQUIREMENT into VENV, producing OUTPUT.
function(aotriton_pip_install_pep508)
  # PARSE_ARGV keeps a ";" of an environment marker inside REQUIREMENT.
  cmake_parse_arguments(PARSE_ARGV 0 _arg "" "OUTPUT;VENV;REQUIREMENT;STAMP" "PIP_ARGS")
  # Rewritten only when the requirement changes, so changing it reinstalls.
  # Not file(CONFIGURE): it would substitute the @...@ of a URL.
  set(_old "")
  if(EXISTS "${_arg_STAMP}")
    file(READ "${_arg_STAMP}" _old)
  endif()
  if(NOT _old STREQUAL "${_arg_REQUIREMENT}\n")
    file(WRITE "${_arg_STAMP}" "${_arg_REQUIREMENT}\n")
  endif()
  # A wheel file built in place keeps the requirement string (and so the stamp) the same:
  # depend on the file too, so rebuilding it reruns pip.
  # pip keeps an installed wheel of the same version, so a rebuilt one is reinstalled by force.
  set(_depends "${_arg_STAMP}")
  set(_pip_args ${_arg_PIP_ARGS})
  aotriton_local_wheel("${_arg_REQUIREMENT}" _local_wheel)
  if(_local_wheel)
    list(APPEND _depends "${_local_wheel}")
    if(NOT "--force-reinstall" IN_LIST _pip_args)
      list(APPEND _pip_args --force-reinstall)
    endif()
  endif()
  # Quoted and VERBATIM: a requirement may contain '>', ';' or spaces.
  # The touch keeps the output newer than the stamp when pip has nothing to do.
  add_custom_command(OUTPUT "${_arg_OUTPUT}"
    COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${_arg_VENV} "${_arg_VENV}/${VENV_REL_PYTHON}" -m pip install ${_pip_args} "${_arg_REQUIREMENT}"
    COMMAND ${CMAKE_COMMAND} -E touch "${_arg_OUTPUT}"
    DEPENDS ${_depends}
    VERBATIM
  )
endfunction()

# The altwheel config (resolved format): python/altwheel.py writes a CMake include that
# sets ALT_VENV_NAMES and, per venv NAME, ALT_VENV_<NAME>_MODE (python or requirement)
# and ALT_VENV_<NAME>_VALUE.
if(AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE AND NOT AOTRITON_NOIMAGE_MODE)
  set(_altwheel_venvs "${CMAKE_CURRENT_BINARY_DIR}/altwheel_venvs.cmake")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR} "${VENV_BIN_PYTHON}"
    -m aotriton.altwheel venvs "${AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE}" --cmake "${_altwheel_venvs}"
    COMMAND_ERROR_IS_FATAL ANY)
  include("${_altwheel_venvs}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE}")
  if(NOT DEFINED ALT_VENV_default_MODE)
    message(FATAL_ERROR "[AOTriton] ${AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE} has no venvs.default entry.")
  endif()
endif()

set(ALL_TRITON_SOS "")
# Triton is needed ONLY to compile the GPU kernel images: the ATI code generator is
# triton-free (@ati.source AST-parses the kernel sources, see
# agent-plans/ati_triton-free_exec0.md), so noimage builds skip triton entirely.
if(AOTRITON_NOIMAGE_MODE)
  message(STATUS "[AOTriton] Skipping triton due to AOTRITON_NOIMAGE_MODE")
elseif(AOTRITON_INHERIT_SYSTEM_SITE_TRITON)
  # Check if triton can be imported in the venv
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR} "${VENV_BIN_PYTHON}" -c "import triton; import triton.language; print('Triton found: ', triton.__version__)"
    RESULT_VARIABLE TRITON_CHECK_RESULT
    OUTPUT_VARIABLE TRITON_OUTPUT
    ERROR_VARIABLE TRITON_OUTPUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )

  if(TRITON_CHECK_RESULT EQUAL 0)
    message(STATUS "[AOTriton] ${TRITON_OUTPUT}")
    add_custom_target(aotriton_venv_triton ALL)
  else()
    message(FATAL_ERROR "[AOTriton] AOTRITON_INHERIT_SYSTEM_SITE_TRITON is enabled but triton is not available in the virtual environment. Please install triton or disable this option. ${TRITON_OUTPUT}")
  endif()
else()
  set(AOTRITON_TRITON_SO "${VENV_SITE}/${VENV_REL_TRITON}")

  # The altwheel config's .venvs.default supplies the main venv's Triton
  # (mutually exclusive with AOTRITON_TRITON_WHEEL_PEP508, enforced above).
  set(ALT_DEFAULT_MODE "${ALT_VENV_default_MODE}")
  set(ALT_DEFAULT_VALUE "${ALT_VENV_default_VALUE}")

  if(AOTRITON_TRITON_WHEEL_PEP508 OR ALT_DEFAULT_MODE STREQUAL "requirement")
    if(AOTRITON_TRITON_WHEEL_PEP508)
      set(_triton_req "${AOTRITON_TRITON_WHEEL_PEP508}")
    else()
      set(_triton_req "${ALT_DEFAULT_VALUE}")
    endif()
    aotriton_pip_install_pep508(OUTPUT "${AOTRITON_TRITON_SO}"
                                VENV "${VENV_DIR}"
                                REQUIREMENT "${_triton_req}"
                                STAMP "${CMAKE_CURRENT_BINARY_DIR}/triton_wheel_pep508.txt")
  elseif(ALT_DEFAULT_MODE STREQUAL "python")
    # Kernels compile with that interpreter; the alt-venv loop below checks it.
    message(STATUS "[AOTriton] .venvs.default is python:${ALT_DEFAULT_VALUE}, no Triton installed into ${VENV_DIR}")
  else()
    # Neither a wheel nor an altwheel default: Triton is whatever
    # third_party/triton.txt pins. CMake never builds Triton from source.
    set(_triton_pin_file "${CMAKE_CURRENT_LIST_DIR}/third_party/triton.txt")
    aotriton_pin_field("${_triton_pin_file}" requirement _triton_req)
    if(_triton_req MATCHES "git\\+")
      # A commit, not a wheel: pip would compile Triton here, which is not
      # supported. Build the wheel first.
      message(FATAL_ERROR
        "[AOTriton] No Triton wheel was given, and third_party/triton.txt pins a commit:\n"
        "    ${_triton_req}\n"
        "AOTriton does not build Triton from source. Build the wheel from that pin, e.g.\n"
        "    pip wheel \"$(python3 python/altwheel.py pin --file ${_triton_pin_file} --field pip)\" -w /tmp/triton_wheel/\n"
        "(inside a container if possible, or with .ci/build_triton_wheels.sh), then configure with\n"
        "    -DAOTRITON_TRITON_WHEEL_PEP508=/tmp/triton_wheel/<triton wheel>.whl\n"
        "or with -DAOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE=<resolved altwheel yaml>.")
    endif()
    message(STATUS "[AOTriton] Triton from third_party/triton.txt: ${_triton_req}")
    aotriton_pip_install_pep508(OUTPUT "${AOTRITON_TRITON_SO}"
                                VENV "${VENV_DIR}"
                                REQUIREMENT "${_triton_req}"
                                STAMP "${CMAKE_CURRENT_BINARY_DIR}/triton_wheel_pep508.txt")
  endif()
  if(NOT ALT_DEFAULT_MODE STREQUAL "python")
    LIST(APPEND ALL_TRITON_SOS "${AOTRITON_TRITON_SO}")
  endif()
endif()

if(NOT AOTRITON_NOIMAGE_MODE AND AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE)
  # Every entry, default included: root.py maps a non-"python:" default to
  # altvenvs/default, not to VENV_DIR.
  foreach(ALT_VENV_NAME IN LISTS ALT_VENV_NAMES)
    set(ALT_VENV_MODE "${ALT_VENV_${ALT_VENV_NAME}_MODE}")
    set(ALT_VENV_VALUE "${ALT_VENV_${ALT_VENV_NAME}_VALUE}")
    if(ALT_VENV_MODE STREQUAL "python")
      # Use as is: no venv, nothing installed, nothing for ninja to build.
      if(NOT EXISTS "${ALT_VENV_VALUE}")
        message(FATAL_ERROR "[AOTriton] altwheel venv '${ALT_VENV_NAME}': interpreter python:${ALT_VENV_VALUE} does not exist.")
      endif()
      execute_process(
        COMMAND "${ALT_VENV_VALUE}" -c "import triton; import triton.language; print('Triton found: ', triton.__version__)"
        RESULT_VARIABLE TRITON_CHECK_RESULT
        OUTPUT_VARIABLE TRITON_OUTPUT
        ERROR_VARIABLE TRITON_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      if(NOT TRITON_CHECK_RESULT EQUAL 0)
        message(FATAL_ERROR "[AOTriton] altwheel venv '${ALT_VENV_NAME}' is python:${ALT_VENV_VALUE}, which cannot import triton. ${TRITON_OUTPUT}")
      endif()
      message(STATUS "[AOTriton] altwheel venv '${ALT_VENV_NAME}': ${ALT_VENV_VALUE}: ${TRITON_OUTPUT}")
      continue()
    endif()
    # FIXME: altvenvs is separately defined here and codegen/root.py. Find a way to unify?
    # Absolute: relative would follow cmake's cwd, not the build directory.
    set(ALT_VENV_DIR "${CMAKE_CURRENT_BINARY_DIR}/altvenvs/${ALT_VENV_NAME}")
    message(STATUS "ALT_VENV_DIR ${ALT_VENV_DIR}")
    message(STATUS "${ALT_VENV_MODE} ${ALT_VENV_VALUE}")
    execute_process(COMMAND "${Python_EXECUTABLE}" -m venv "${ALT_VENV_DIR}")
    set(ALT_VENV_BIN_PYTHON "${ALT_VENV_DIR}/${VENV_REL_PYTHON}")
    execute_process(COMMAND "${ALT_VENV_BIN_PYTHON}" -m pip install -r "${CMAKE_CURRENT_LIST_DIR}/requirements.txt")
    # pip installs into the venv's site-packages, not its top directory.
    execute_process(COMMAND "${ALT_VENV_BIN_PYTHON}" -c "import site; print(site.getsitepackages()[0], end='')"
      OUTPUT_VARIABLE ALT_VENV_SITE
      COMMAND_ERROR_IS_FATAL ANY)
    set(AOTRITON_TRITON_SO "${ALT_VENV_SITE}/${VENV_REL_TRITON}")
    aotriton_pip_install_pep508(OUTPUT "${AOTRITON_TRITON_SO}"
                                VENV "${ALT_VENV_DIR}"
                                REQUIREMENT "${ALT_VENV_VALUE}"
                                STAMP "${CMAKE_CURRENT_BINARY_DIR}/altvenvs/${ALT_VENV_NAME}.pep508.txt")
    LIST(APPEND ALL_TRITON_SOS "${AOTRITON_TRITON_SO}")
  endforeach()
endif(NOT AOTRITON_NOIMAGE_MODE AND AOTRITON_ALT_TRITON_WHEEL_CONFIG_FILE)

if(ALL_TRITON_SOS)
  add_custom_target(aotriton_venv_triton ALL DEPENDS "${ALL_TRITON_SOS}")
elseif(NOT TARGET aotriton_venv_triton)
  # E.g. every altwheel entry is "python:"; image rules still DEPEND on it.
  add_custom_target(aotriton_venv_triton ALL)
endif()

# Two independent pins: the COMPILER wheel (flydsl-compiler.txt, overridden by
# AOTRITON_FLYDSL_PEP508) and the kernel SOURCE TREE (flydsl-kernel.txt).
if(NOT AOTRITON_NOIMAGE_MODE)
  # Not the bundled-MLIR extension: its filename carries an LLVM version.
  set(AOTRITON_FLYDSL_STAMP "${VENV_SITE}/flydsl/__init__.py")
  if(AOTRITON_FLYDSL_PEP508)
    if(AOTRITON_FLYDSL_WHEEL_NAME)
      # flydsl wheels are CPython-ABI specific; pip would reject a mismatch, but
      # only once ninja gets here. Check up front.
      execute_process(COMMAND "${VENV_BIN_PYTHON}" -c
        "import sysconfig; print('cp' + sysconfig.get_config_var('py_version_nodot'), end='')"
        OUTPUT_VARIABLE VENV_ABI_TAG)
      # py3-none-any carries no cp tag and is not a mismatch.
      if(AOTRITON_FLYDSL_WHEEL_NAME MATCHES "-(cp[0-9]+)-" AND NOT CMAKE_MATCH_1 STREQUAL "${VENV_ABI_TAG}")
        message(FATAL_ERROR "AOTRITON_FLYDSL_PEP508 is built for ${CMAKE_MATCH_1} but the build venv is ${VENV_ABI_TAG}: ${AOTRITON_FLYDSL_PEP508}")
      endif()
    endif()
    message(STATUS "[AOTriton] Using FlyDSL ${AOTRITON_FLYDSL_PEP508} "
                   "instead of third_party/flydsl-compiler.txt")
    # --force-reinstall: a rebuilt wheel keeps its version, so pip would call it already
    # satisfied. The helper depends on a local wheel file, so a rebuild in place reruns it.
    aotriton_pip_install_pep508(OUTPUT "${AOTRITON_FLYDSL_STAMP}"
                                VENV "${VENV_DIR}"
                                REQUIREMENT "${AOTRITON_FLYDSL_PEP508}"
                                PIP_ARGS --force-reinstall
                                STAMP "${CMAKE_CURRENT_BINARY_DIR}/flydsl_pep508.txt")
  else()
    # Unreachable while the tripwire beside the pin holds; asserted here so a
    # drift in its conditions fails loudly instead of installing a bad wheel.
    if(FLYDSL_LLVM_PIN)
      message(FATAL_ERROR
        "third_party/flydsl-llvm.txt pins ${FLYDSL_LLVM_PIN}, so the wheel "
        "third_party/flydsl-compiler.txt names must not be installed: it must be "
        "built against an unmainlined LLVM to fix known bugs. Use "
        "-DAOTRITON_FLYDSL_PEP508=<abs path to .whl> instead.")
    endif()
    # A VCS direct reference makes pip build from source
    if(FLYDSL_COMPILER_PIN MATCHES "git\\+" AND NOT FLYDSL_COMPILER_PIN MATCHES "\\.whl$")
      message(WARNING
        "third_party/flydsl-compiler.txt is a VCS direct reference "
        "(${FLYDSL_COMPILER_PIN}), so pip will build FlyDSL FROM SOURCE, which takes time. "
        "Consider prebuilding the wheel and using -DAOTRITON_FLYDSL_PEP508=<abs path to .whl>.")
    endif()
    # DEPENDS on the pin, or an edit leaves the old version installed.
    add_custom_command(OUTPUT "${AOTRITON_FLYDSL_STAMP}"
      COMMAND ${CMAKE_COMMAND} -E env VIRTUAL_ENV=${VENV_DIR}
      "${VENV_BIN_PYTHON}" -m pip install -r
      "${CMAKE_CURRENT_LIST_DIR}/third_party/flydsl-compiler.txt"
      DEPENDS "${CMAKE_CURRENT_LIST_DIR}/third_party/flydsl-compiler.txt"
      VERBATIM)
  endif()
  add_custom_target(aotriton_venv_flydsl ALL DEPENDS "${AOTRITON_FLYDSL_STAMP}")

  ## flydsl-kernel.txt, same shape as third_party/aiter.txt. Supplies kernels/common
  ## and kernels/attention, which modules/flash/flyc/ imports and the wheel omits.
  find_package(Git REQUIRED)
  aotriton_pin_field("${CMAKE_CURRENT_LIST_DIR}/third_party/flydsl-kernel.txt" ref FLYDSL_GIT_TAG)
  aotriton_pin_field("${CMAKE_CURRENT_LIST_DIR}/third_party/flydsl-kernel.txt" origin FLYDSL_GIT_ORIGIN)
  set(AOTRITON_FLYDSL_KERNEL_ROOT "${CMAKE_CURRENT_BINARY_DIR}/flydsl" CACHE PATH
      "Root of a FlyDSL source tree supplying kernels/common and kernels/attention. OPTIONAL: defaults to a shallow clone at the third_party/flydsl-kernel.txt tag, so no build has to set it. Point it at an existing checkout to build against local kernel changes.")
  if(AOTRITON_FLYDSL_KERNEL_ROOT STREQUAL "${CMAKE_CURRENT_BINARY_DIR}/flydsl")
    # CAVEAT: MUST USE GIT TAG OTHERWISE --depth 1 --branch WILL NOT WORK
    aotriton_git_checkout_tag("${AOTRITON_FLYDSL_KERNEL_ROOT}" "${FLYDSL_GIT_ORIGIN}" "${FLYDSL_GIT_TAG}")
  else()
    message(STATUS "[AOTriton] Using existing FlyDSL source tree ${AOTRITON_FLYDSL_KERNEL_ROOT} "
                   "instead of cloning ${FLYDSL_GIT_TAG}")
  endif()
  if(NOT EXISTS "${AOTRITON_FLYDSL_KERNEL_ROOT}/kernels/common")
    message(FATAL_ERROR "[AOTriton] AOTRITON_FLYDSL_KERNEL_ROOT=${AOTRITON_FLYDSL_KERNEL_ROOT} "
                        "has no kernels/common. It must be the ROOT of a FlyDSL source tree.")
  endif()
  message(STATUS "AOTRITON_FLYDSL_KERNEL_ROOT ${AOTRITON_FLYDSL_KERNEL_ROOT}")
endif()

add_subdirectory(v3src)

if(NOT AOTRITON_NO_PYTHON)
  add_subdirectory(bindings) # FIXME: compile python binding
endif()
