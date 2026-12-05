import os
from dataclasses import dataclass, field
from typing import Optional, Set

import torch


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    dtype: torch.dtype = torch.float16
    verify: bool = True
    verify_atol: float = 2e-2
    verify_rtol: float = 2e-2
    fallback: bool = True
    autotune: bool = _env_bool("FASTBIO_AUTOTUNE", True)
    cache_dir: str = os.environ.get(
        "FASTBIO_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "fastbio")
    )
    disabled: Set[str] = field(default_factory=set)
    only: Optional[Set[str]] = None
    verbose: bool = _env_bool("FASTBIO_VERBOSE", False)

    def enabled(self, name: str) -> bool:
        if name in self.disabled:
            return False
        if self.only is not None and name not in self.only:
            return False
        return True


config = Config()
