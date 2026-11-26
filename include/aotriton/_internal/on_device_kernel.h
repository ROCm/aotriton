// Copyright © 2023-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef AOTRITON_V3_API_BINARY_KERNEL_H
#define AOTRITON_V3_API_BINARY_KERNEL_H

#include <atomic>
#include <memory>
#include <filesystem>
#include <string>
#include <string_view>
#include <shared_mutex>
#include <unordered_map>
#include <functional>
#include <tuple>
#include <vector>
#include <aotriton/config.h>
#include <aotriton/runtime.h>

using pstring_type = std::filesystem::path::string_type;
using pstring_view = std::basic_string_view<std::filesystem::path::value_type>;

// Native path view -> UTF-8 for logging with "%s" via .data().
// Windows: u8string() yields an owning UTF-8 std::string (console must handle
//   UTF-8, e.g. `chcp 65001`); std::string::data() is always NUL-terminated.
// Linux: the path is already UTF-8, so the view is returned unchanged (no copy).
// "%s" is safe because every logged path views the generated FLATZIP_PATH string
// literal, which is NUL-terminated.
#if defined(_WIN32)
inline std::string pstring_to_utf8(pstring_view sv) {
  auto u8 = std::filesystem::path(sv).u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}
#else
inline pstring_view pstring_to_utf8(pstring_view sv) noexcept { return sv; }
#endif

namespace AOTRITON_NS {

class PackedKernel;

class OnDeviceKernel {
public:
  // TODO: Rename this to InMemoryKernel
  struct Essentials {
    const void* image = nullptr;
    size_t size = 0;
    int shared_memory_size = 0;
    dim3 block { 0, 0, 0 };  // For Kernel who has compile-time determined block size
  };
  struct OnDiskKernelInfo {
    // Must view a NUL-terminated string (logged via "%s"), even though string_view does not require it.
    pstring_view     flatzip_path;  // path to .zip relative to aotriton.images/
    std::string_view aks2_entry;    // ZIP entry name = unified_signature
    std::string_view stem_name;     // HSACO entry name inside AKS2 (;;#F/P/CO/arch)
    std::string_view function_name; // HIP kernel symbol name
  };

  OnDeviceKernel() {
  }
  ~OnDeviceKernel();

  // TODO: Make it const and add mutable to members
  // CAVEAT: calling clear_decompressed_image will also invalidate Essentials.image.
  //         clear_decompressed_image/clear_device_kernel route is not well-tested and should be avoided in production.
  // Returns {func, essentials, error}. `func` is nullptr if and only if `error`
  // is not hipSuccess -- the kernel has no image in aotriton.images (a partial
  // build such as AOTRITON_DEBUG_SKIP_TRITON_KERNELS, or a kernel that failed to
  // compile), or the module would not load.
  //
  // CAVEAT: callers MUST check `error` and MUST NOT launch a null `func`.
  // hipModuleLaunchKernel rejects it with hipErrorInvalidValue and latches that
  // on the HIP context, so the failure resurfaces in whatever unrelated HIP call
  // runs next -- typically a torch op in the following test, far from the cause.
  std::tuple<hipFunction_t, Essentials, hipError_t>
  get_kernel(int device_id, std::function<OnDiskKernelInfo()> lazy);
  void clear_device_kernel();
  void clear_decompressed_image();
#if AOTRITON_BUILD_FOR_TUNING
  // Will not work unless invoke is called at least once, i.e., If-and-only-iF decompressed
  Essentials get_image_info_iff_decompressed() const;
#endif
protected:
  // The launch path TritonKernel::invoke and FlycKernel::invoke share: find
  // the image on this device, loading it from its aks2 the first time, then
  // launch it. Only the stem name differs between the two, so the caller
  // passes how to build it; `build_stem_name` runs only when the image is not
  // loaded yet, so the name is never built on the hot path.
  hipError_t load_and_launch(std::string_view kernel_name,
                             pstring_view flatzip_path,
                             std::string_view aks2_entry,
                             const std::function<std::string()>& build_stem_name,
                             dim3 grid,
                             std::vector<void*>& args,
#if AOTRITON_BUILD_FOR_TUNING
                             bool peek_kernel_image,
#endif
                             hipStream_t stream);
private:
  std::atomic<bool> kernel_loaded_ = false;

  hipFunction_t cfind_function(int device_id) const;
  // AKS2 kernel (-> In-Memory kernel image) -> hipFunction_t on certain given device
  std::tuple<hipFunction_t, hipError_t> load_for_device(int device_id,
                                                        const OnDiskKernelInfo& info);
  struct DeviceFunction {
    DeviceFunction(int device_id_, hipModule_t mod_, hipFunction_t func_);
    ~DeviceFunction();
    int device_id = -1;
    hipModule_t mod = nullptr;
    hipFunction_t func = nullptr;
  };
  std::unordered_map<int, DeviceFunction> funcache_;
  std::shared_mutex funcache_mutex_;

  // AKS2 kernel -> In-Memory kernel image
  Essentials essentials_;
  void decompress_kernel(const OnDiskKernelInfo& info);
  std::shared_ptr<PackedKernel> packed_kernel_ = nullptr;
  std::shared_mutex packedkernel_mutex_;
};

}

#endif // AOTRITON_V3_API_BINARY_KERNEL_H
