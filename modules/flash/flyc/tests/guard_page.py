# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Device tensors that end right before unmapped memory.

A kernel that reads past the end of an operand usually gets away with it: the
caching allocator packs tensors back to back, so the bytes after a tensor
belong to some other tensor and the read returns garbage the kernel then
discards. Nothing observable happens until the layout changes, and then the
same launch is a GPU memory access fault that kills the process.

`GuardedBuffer` makes the fault deterministic. It reserves a virtual address
range through HIP's virtual memory API, maps physical memory over the front
of it only, and hands out tensors that end exactly at the last mapped byte.
The next page is reserved and never mapped, so the first byte read past the
tensor faults, every time.

A fault ends the process, so a test that launches onto a guarded tensor runs
the launch in a child process (`jit_child`) and reads its exit status.
"""

import ctypes

import torch

HIP_MEM_ALLOCATION_TYPE_PINNED = 1
HIP_MEM_LOCATION_TYPE_DEVICE = 1
HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE = 3


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte),
                ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort)]


class _AllocationProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int),
                ("requestedHandleType", ctypes.c_int),
                ("location", _Location),
                ("win32HandleMetaData", ctypes.c_void_p),
                ("allocFlags", _AllocFlags)]


class _AccessDesc(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class Unsupported(RuntimeError):
    """The HIP runtime here has no virtual memory management."""


def _libhip():
    """The HIP runtime torch already loaded (a second copy would be a second runtime)."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


class _ArrayInterface:
    """A raw device range as `__cuda_array_interface__`, 16-bit words."""

    def __init__(self, ptr, words):
        self.__cuda_array_interface__ = {"shape": (words,), "typestr": "<i2", "data": (ptr, False), "version": 2}


class GuardedBuffer:
    """`nbytes` of device memory directly followed by an unmapped guard.

    `tensor(shape, dtype)` views the buffer's last bytes, so the tensor's last
    element is the last readable byte. The buffer lives as long as this object;
    the mapping is never released (a test process is short-lived).
    """

    def __init__(self, nbytes, device=None):
        torch.cuda.init()
        device = torch.cuda.current_device() if device is None else device
        hip = _libhip()
        prop = _AllocationProp(type=HIP_MEM_ALLOCATION_TYPE_PINNED,
                               requestedHandleType=0,
                               location=_Location(HIP_MEM_LOCATION_TYPE_DEVICE, device))
        gran = ctypes.c_size_t()
        if hip.hipMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0) != 0:
            raise Unsupported("hipMemGetAllocationGranularity failed")
        page = gran.value
        self.size = -(-nbytes // page) * page
        self.base = ctypes.c_void_p()
        # The reservation runs a few pages past the mapping: those pages are the guard.
        if hip.hipMemAddressReserve(ctypes.byref(self.base),
                                    ctypes.c_size_t(self.size + 4 * page),
                                    ctypes.c_size_t(0),
                                    None,
                                    ctypes.c_ulonglong(0)) != 0:
            raise Unsupported("hipMemAddressReserve failed")
        handle = ctypes.c_void_p()
        if hip.hipMemCreate(ctypes.byref(handle), ctypes.c_size_t(self.size), ctypes.byref(prop), ctypes.c_ulonglong(0)) != 0:
            raise Unsupported("hipMemCreate failed")
        if hip.hipMemMap(self.base, ctypes.c_size_t(self.size), ctypes.c_size_t(0), handle, ctypes.c_ulonglong(0)) != 0:
            raise Unsupported("hipMemMap failed")
        access = _AccessDesc(location=_Location(HIP_MEM_LOCATION_TYPE_DEVICE, device),
                             flags=HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE)
        if hip.hipMemSetAccess(self.base, ctypes.c_size_t(self.size), ctypes.byref(access), ctypes.c_size_t(1)) != 0:
            raise Unsupported("hipMemSetAccess failed")

    def tensor(self, shape, dtype):
        """A contiguous `shape` tensor whose last byte is the last mapped byte."""
        numel = 1
        for extent in shape:
            numel *= extent
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        assert nbytes <= self.size and nbytes % 2 == 0, (nbytes, self.size)
        raw = torch.as_tensor(_ArrayInterface(self.base.value + self.size - nbytes, nbytes // 2), device="cuda")
        return raw.view(dtype).view(*shape)


def guarded_copy(t):
    """A copy of `t` (contiguous) that ends at a guard, and the buffer it lives in."""
    t = t.contiguous()
    buf = GuardedBuffer(t.numel() * t.element_size())
    out = buf.tensor(t.shape, t.dtype)
    out.copy_(t)
    return out, buf
