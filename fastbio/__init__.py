from fastbio.version import __version__
from fastbio.config import Config, config
from fastbio.backend import device_info, Backend
from fastbio.registry import registry, register_kernel, KernelSpec
from fastbio.accelerate import accelerate, AcceleratedModule, Report
from fastbio.verify import verify
from fastbio import kernels
from fastbio import ops

__all__ = [
    "__version__",
    "accelerate",
    "AcceleratedModule",
    "Report",
    "verify",
    "registry",
    "register_kernel",
    "KernelSpec",
    "device_info",
    "Backend",
    "Config",
    "config",
    "kernels",
    "ops",
]
