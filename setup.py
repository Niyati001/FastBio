import os
import glob
from setuptools import setup

import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, ROCM_HOME

ROOT = os.path.dirname(os.path.abspath(__file__))
IS_ROCM = torch.version.hip is not None and ROCM_HOME is not None


def sources():
    srcs = glob.glob(os.path.join("csrc", "**", "*.cu"), recursive=True)
    srcs += glob.glob(os.path.join("csrc", "*.cpp"))
    return sorted(srcs)


def nvcc_flags():
    if IS_ROCM:
        archs = os.environ.get("FASTBIO_ROCM_ARCH", "gfx90a;gfx942").split(";")
        return ["-O3", "-std=c++17", "-DFASTBIO_ROCM"] + [f"--offload-arch={a}" for a in archs]
    archs = os.environ.get("FASTBIO_CUDA_ARCH", "80;86;89;90").split(";")
    flags = ["-O3", "-std=c++17", "--use_fast_math", "-lineinfo", "--expt-relaxed-constexpr"]
    for a in archs:
        flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
    return flags


ext_modules = []
if os.environ.get("FASTBIO_NO_EXT", "0") != "1":
    ext_modules.append(
        CUDAExtension(
            name="fastbio._C",
            sources=sources(),
            include_dirs=[os.path.join(ROOT, "csrc", "include")],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": nvcc_flags()},
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
