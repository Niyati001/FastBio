import enum
import functools
from dataclasses import dataclass
from typing import Optional

import torch


class Backend(str, enum.Enum):
    CUDA = "cuda"
    ROCM = "rocm"
    CPU = "cpu"


@dataclass(frozen=True)
class DeviceInfo:
    backend: Backend
    name: str
    arch: str
    sm_count: int
    smem_per_block: int
    warp_size: int
    total_memory: int

    @property
    def is_amd(self) -> bool:
        return self.backend == Backend.ROCM

    @property
    def supports_bf16(self) -> bool:
        if self.backend == Backend.ROCM:
            return self.arch.startswith(("gfx90a", "gfx94"))
        major = int(self.arch.split("_")[1][0]) if self.arch.startswith("sm_") else 0
        return major >= 8

    @property
    def supports_fp8(self) -> bool:
        if self.backend == Backend.ROCM:
            return self.arch.startswith("gfx94")
        return self.arch in ("sm_89", "sm_90", "sm_90a")


@functools.lru_cache(maxsize=None)
def device_info(index: Optional[int] = None) -> DeviceInfo:
    if not torch.cuda.is_available():
        return DeviceInfo(Backend.CPU, "cpu", "cpu", 0, 0, 1, 0)
    idx = torch.cuda.current_device() if index is None else index
    p = torch.cuda.get_device_properties(idx)
    if torch.version.hip is not None:
        arch = getattr(p, "gcnArchName", "gfx000").split(":")[0]
        return DeviceInfo(
            Backend.ROCM, p.name, arch, p.multi_processor_count, 65536, 64, p.total_memory
        )
    arch = f"sm_{p.major}{p.minor}"
    smem = getattr(p, "shared_memory_per_block_optin", 49152)
    return DeviceInfo(Backend.CUDA, p.name, arch, p.multi_processor_count, smem, 32, p.total_memory)


def warp_size() -> int:
    return device_info().warp_size


def num_sms() -> int:
    return device_info().sm_count


def has_ext() -> bool:
    try:
        from fastbio import _C  # noqa: F401
        return True
    except ImportError:
        return False
