// Copyright © 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef AOTRITON_MODULES_FLASH_CSRC_OUT_DTYPE_H
#define AOTRITON_MODULES_FLASH_CSRC_OUT_DTYPE_H

#include <aotriton/config.h>
#include <aotriton/dtypes.h>
#include <aotriton/util.h>

namespace AOTRITON_NS::v3::flash::internal {

// The attention Out contract shared by attn_fwd and attn_bwd: Out has Q's dtype,
// or is fp32 for fp16/bf16 Q on the arches FP32_OUT_ARCHES (aot/_common.py) builds.
inline bool out_dtype_supported(DType q, DType out, uint64_t gpu) {
  if (out == q)
    return true;
  const uint32_t arch = Gpu2VendorArch(gpu);
  const bool fp32_out_arch = arch == CAT32(GpuVendor::kAMD, 0x942) ||
                             arch == CAT32(GpuVendor::kAMD, 0x950);
  return out == kFloat32 && (q == kFloat16 || q == kBFloat16) && fp32_out_arch;
}

} // namespace AOTRITON_NS::v3::flash::internal

#endif
