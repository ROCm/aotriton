// Copyright © 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <aotriton/_internal/flyc_kernel.h>
#include <aotriton/_internal/log.h>
#include <string>

namespace AOTRITON_NS {

namespace {

constexpr std::string_view SEC_F    { ";;#F;" };
constexpr std::string_view SEC_P    { ";;#P;" };
constexpr std::string_view SEC_CO   { ";;#CO;" };
constexpr std::string_view SEC_ARCH { ";;arch=" };

// The aks2 stem name, as python/template_instantiation/ir/lib/naming.py's
// entry_name spells it with flyc's `#P` (DedupPonRegistry.psel_section).
std::string construct_flyc_stem_name(std::string_view func_name,
                                     std::string_view arch_common,
                                     std::string_view hsaco_specific,
                                     std::string_view arch_name) {
  const bool both = !arch_common.empty() && !hsaco_specific.empty();
  std::string ret;
  ret.reserve(SEC_F.size() + func_name.size() +
              SEC_P.size() + arch_common.size() + 1 + hsaco_specific.size() +
              SEC_CO.size() +
              SEC_ARCH.size() + arch_name.size());
  ret += SEC_F;    ret += func_name;
  ret += SEC_P;    ret += arch_common;
  if (both)
    ret += ';';
  ret += hsaco_specific;
  ret += SEC_CO;
  ret += SEC_ARCH; ret += arch_name;
  return ret;
}

}

hipError_t
FlycKernel::invoke(std::string_view kernel_name,
                   pstring_view flatzip_path,
                   std::string_view aks2_entry,
                   std::string_view func_name,
                   std::string_view arch_name,
                   dim3 grid,
                   std::vector<void*>& args,
#if AOTRITON_BUILD_FOR_TUNING
                   bool peek_kernel_image,
#endif
                   hipStream_t stream) {
  AOTRITON_LOG(LOG_DEBUG, "Invoking FlycKernel %p with kernel_name = \"%.*s\"",
               static_cast<const void*>(this), int(kernel_name.size()), kernel_name.data());
  auto build_stem_name = [&]() {
    return construct_flyc_stem_name(func_name, arch_common_, hsaco_specific_, arch_name);
  };
  return load_and_launch(kernel_name,
                         flatzip_path,
                         aks2_entry,
                         build_stem_name,
                         grid,
                         args,
#if AOTRITON_BUILD_FOR_TUNING
                         peek_kernel_image,
#endif
                         stream);
}

}
