// Copyright © 2023-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <aotriton/_internal/packed_kernel.h>
#include <aotriton/_internal/util.h>
#include <aotriton/_internal/on_device_kernel.h>
#include <aotriton/_internal/log.h>
#include <aotriton/runtime.h>
#include <filesystem>
#include <string>
#include <mutex>

namespace AOTRITON_NS {

OnDeviceKernel::~OnDeviceKernel() {
  clear_device_kernel();
  clear_decompressed_image();
}

std::tuple<hipFunction_t, OnDeviceKernel::Essentials, hipError_t>
OnDeviceKernel::get_kernel(int device_id,
                           std::function<OnDiskKernelInfo()> lazy) {
  // Use reader lock to peek the state
  {
    std::shared_lock lock(funcache_mutex_);
    auto func = cfind_function(device_id);
    if (func)
      return {func, essentials_, hipSuccess};
  }

  // Use writer lock to initialize the module for device
  std::unique_lock lock(funcache_mutex_);
  // Check again, in case another waiter has initialized the device
  auto func = cfind_function(device_id);
  if (func)
    return {func, essentials_, hipSuccess};
  // load_for_device's error is returned rather than dropped: it is the only
  // signal that this kernel has no image, and a caller that launches the null
  // hipFunction_t anyway poisons the HIP context for the rest of the process.
  auto [loaded, err] = load_for_device(device_id, lazy());
  return {loaded, essentials_, err};
}

hipError_t
OnDeviceKernel::load_and_launch(std::string_view kernel_name,
                                pstring_view flatzip_path,
                                std::string_view aks2_entry,
                                const std::function<std::string()>& build_stem_name,
                                dim3 grid,
                                std::vector<void*>& args,
#if AOTRITON_BUILD_FOR_TUNING
                                bool peek_kernel_image,
#endif
                                hipStream_t stream) {
  hipDevice_t device_id;
  AOTRITON_HIP_CHECK_RETURN(hipStreamGetDevice(stream, &device_id));
  std::string stem_name;
  auto lazy = [&]() -> OnDiskKernelInfo {
    stem_name = build_stem_name();
    return { flatzip_path, aks2_entry, stem_name, kernel_name };
  };
  auto [func, essentials, err] = get_kernel(device_id, lazy);
#if AOTRITON_BUILD_FOR_TUNING
  if (peek_kernel_image)
    return hipSuccess;
#endif
  if (err != hipSuccess) {
    AOTRITON_LOG(LOG_ERROR,
                 "no kernel image for \"%.*s\" (entry %.*s) in %s -- "
                 "refusing to launch, returning %d",
                 int(kernel_name.size()), kernel_name.data(),
                 int(aks2_entry.size()), aks2_entry.data(),
                 pstring_to_utf8(flatzip_path).data(),
                 static_cast<int>(err));
    return err;
  }
  return hipModuleLaunchKernel(func,
                               grid.x,
                               grid.y,
                               grid.z,
                               essentials.block.x,
                               essentials.block.y,
                               essentials.block.z,
                               essentials.shared_memory_size,
                               stream,
                               args.data(),
                               0);
}

hipFunction_t
OnDeviceKernel::cfind_function(int device_id) const {
  auto iter = funcache_.find(device_id);
  if (iter == funcache_.end())
    return nullptr;
  return iter->second.func;
}


std::tuple<hipFunction_t, hipError_t>
OnDeviceKernel::load_for_device(int device_id,
                                const OnDeviceKernel::OnDiskKernelInfo& info) {
  hipJitOption opt[] = { hipJitOptionErrorLogBufferSizeBytes,
                         hipJitOptionErrorLogBuffer,
                         hipJitOptionInfoLogBufferSizeBytes,
                         hipJitOptionInfoLogBuffer,
                         hipJitOptionLogVerbose };
  const unsigned int errbufsize = 8192;
  const unsigned int logbufsize = 8192;
  std::vector<char> err(errbufsize, 0);
  std::vector<char> log(logbufsize, 0);
  void* optval[] = { (void*)(uintptr_t)err.size(),
                     err.data(),
                     (void*)(uintptr_t)log.size(),
                     log.data(),
                     (void*)(uintptr_t)1 };

  AOTRITON_LOG(LOG_DEBUG,
               "Trying to decompress kernel %s entry=%.*s stem=%.*s",
               pstring_to_utf8(info.flatzip_path).data(),
               int(info.aks2_entry.size()), info.aks2_entry.data(),
               int(info.stem_name.size()), info.stem_name.data());
  decompress_kernel(info);
  AOTRITON_LOG(LOG_DEBUG, "Decompress kernel to %p", static_cast<const void*>(essentials_.image));
  if (!essentials_.image) {
    return std::make_tuple(nullptr, hipErrorInvalidImage);
  }
  hipModule_t mod;
  hipFunction_t func;
  AOTRITON_HIP_CHECK_RETURN(hipModuleLoadDataEx(&mod, essentials_.image, 5, opt, optval));
  AOTRITON_HIP_CHECK_RETURN(hipModuleGetFunction(&func, mod, info.function_name.data()));
  funcache_.emplace(std::piecewise_construct,
                    std::forward_as_tuple(device_id),
                    std::forward_as_tuple(device_id, mod, func));
  return std::make_tuple(func, hipSuccess);
}


// kernel_loaded_ is essential. When build for tuning, it is not possible to
// tell if a kernel is loaded, or the kernel image failed to compile and thus
// does not exists from beginning by testing essentials_.image == nullptr
void
OnDeviceKernel::decompress_kernel(const OnDeviceKernel::OnDiskKernelInfo& info) {
  if (kernel_loaded_) {
    return ;
  }

  std::unique_lock lock(packedkernel_mutex_);
  // Check again, another thread may have updated this when this thread is
  // waiting for the lock
  if (kernel_loaded_) {
    return ;
  }
  if (!packed_kernel_) {
    packed_kernel_ = PackedKernel::open(info.flatzip_path, info.aks2_entry);
  }
  if (packed_kernel_) { // open may fail
    AOTRITON_LOG(LOG_DEBUG, "PackedKernel::open returns %p status: %d",
                 static_cast<const void*>(packed_kernel_.get()),
                 static_cast<int>(packed_kernel_->status()));
    essentials_ = packed_kernel_->filter(info.stem_name);
  }
  kernel_loaded_ = true;
}


void
OnDeviceKernel::clear_device_kernel() {
  std::unique_lock lock(funcache_mutex_);
  funcache_.clear();
  kernel_loaded_ = false;
}

void
OnDeviceKernel::clear_decompressed_image() {
  std::unique_lock lock(packedkernel_mutex_);
  essentials_.image = nullptr;
  packed_kernel_.reset();
}


OnDeviceKernel::DeviceFunction::DeviceFunction(int device_id_, hipModule_t mod_, hipFunction_t func_)
  : device_id(device_id_)
  , mod(mod_)
  , func(func_) {
}

OnDeviceKernel::DeviceFunction::~DeviceFunction() {
  if (mod != nullptr) {
    (void)hipModuleUnload(mod);
  }
}

#if AOTRITON_BUILD_FOR_TUNING
OnDeviceKernel::Essentials
OnDeviceKernel::get_image_info_iff_decompressed() const {
  return essentials_;
}
#endif

} // namespace AOTRITON_NS
