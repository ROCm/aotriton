// Copyright © 2023-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../flyc.[[shim_kernel_name]].h"[[selector_includes]]
#include <aotriton/_internal/flyc_kernel.h>
#include <aotriton/_internal/log.h>
#include <assert.h>
#include <string_view>

#define CURRENT_ENTRY_PUBLIC Flytune_[[shim_kernel_name]]__A[[arch_number]]__F[[godel_number]]

namespace { // Anonymous namespace

using namespace std::literals::string_view_literals;

// flyc has no LUT and no PerfFields struct. A functional has one hsaco per
// build its tuning module's per-call rules give it (`ir/runtime_rules.py`),
// and the selector below picks one from the call's runtime values; the boxes
// it tests partition every value, so it always picks one. There is no
// `kernel_psels`/`kernel_copts` JSON string array either -- each knob set is
// stored once in the shim, split into this arch's common part and the
// hsaco-specific part (both indices of the pon_indirect_table), and read back
// via `Pon` from `context.perf()` after `lookup_optimal()`.

// u8R generates char8_t which is poorly supported almost everywhere.
constexpr pstring_view FLATZIP_PATH
#if defined(_WIN32)
{ LR"xyzw([[flatzip_path]])xyzw" };
#else
{ R"xyzw([[flatzip_path]])xyzw" };
#endif
constexpr std::string_view FUNC_NAME { R"xyzw([[func_name]])xyzw" };
constexpr std::string_view ARCH_NAME { R"xyzw([[arch_name]])xyzw" };

// Each row is the index of the image's hsaco-specific knobs in the
// pon_indirect_table.
static AOTRITON_NS::FlycKernelCompactMeta meta_list[] = {
    [[meta_hsacos]]
};

static constexpr int kTotalNumKernels = [[total_kernels]];

using AOTRITON_NS::v3::[[kernel_family_name]]::flytune::[[shim_kernel_name]]_pon_indirect_table;
using AOTRITON_NS::v3::[[kernel_family_name]]::flytune::[[shim_kernel_name]]_packed_string;

static AOTRITON_NS::FlycKernelCluster<kTotalNumKernels>
kernel_cluster(meta_list,
               [[arch_common_index]],  // [[arch_name]]'s common knobs
               [[shim_kernel_name]]_pon_indirect_table,
               [[shim_kernel_name]]_packed_string);

}; // End of anonymous namespace

namespace AOTRITON_NS::v3::[[kernel_family_name]]::flytune {

// Returns the selected kernel_index: the build whose boxes hold the call's
// runtime values (generated from the same rules JIT applies), or 0 for a
// functional with one build. Disabled functionals never get an entry compiled
// at all: their .cc file is simply not emitted
// (FlycShimGenerator::create_sub_generator).
int CURRENT_ENTRY_PUBLIC([[context_class_name]]& context, int mod_number) {
    (void) mod_number;
    [[kernel_selection]]
#if AOTRITON_BUILD_FOR_TUNING
    // A tuner's Manual hsaco_index picks the build outright, as in the Triton
    // autotune entry. The caller owns the choice: a build is only tuned for
    // the calls in its boxes (a D floor build expects hdim_qk above its floor).
    AOTRITON_LOG(LOG_DEBUG,
                 "Flytune_[[shim_kernel_name]]__A[[arch_number]]__F[[godel_number]] "
                 "kTotalNumKernels = %d _has_preferred_kernel = %d rule-selected = %d",
                 kTotalNumKernels, context._has_preferred_kernel, kernel_index);
    if (context._has_preferred_kernel >= 0)
        kernel_index = context._has_preferred_kernel;
    if (kernel_index >= kTotalNumKernels)
        return -1;
#endif
    context.kernel_on_device = kernel_cluster.get(kernel_index);
    context.pp_args_index = [[deduplicated_pp_args_function_index]];
    context.flatzip_path = FLATZIP_PATH;
    // aks2_entry IS the func_name (supplied by f.unified_signature)
    context.aks2_entry   = FUNC_NAME;
    context.func_name = FUNC_NAME;
    context.arch_name = ARCH_NAME;
#if AOTRITON_BUILD_FOR_TUNING
    context._total_number_of_kernels = kTotalNumKernels;
#endif
    return kernel_index;
}

#undef CURRENT_ENTRY_PUBLIC
}

// [[human_readable_signature]]

// [[tuning]]

// vim: set fileencoding=utf-8
