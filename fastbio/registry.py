from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Type

import torch.nn as nn

from fastbio.backend import Backend, device_info

MatchFn = Callable[[nn.Module], bool]
BuildFn = Callable[[nn.Module], nn.Module]


@dataclass
class KernelSpec:
    name: str
    area: str
    title: str
    match: MatchFn
    build: BuildFn
    backends: Tuple[Backend, ...] = (Backend.CUDA, Backend.ROCM)
    priority: int = 0
    min_arch: Optional[str] = None
    targets: Tuple[Type[nn.Module], ...] = field(default_factory=tuple)

    def available(self) -> bool:
        info = device_info()
        if info.backend not in self.backends:
            return False
        if self.min_arch and info.backend == Backend.CUDA:
            return int(info.arch[3:]) >= int(self.min_arch[3:])
        return True


class Registry:
    def __init__(self) -> None:
        self._specs: Dict[str, KernelSpec] = {}

    def add(self, spec: KernelSpec) -> KernelSpec:
        if spec.name in self._specs:
            raise ValueError(f"kernel '{spec.name}' already registered")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> KernelSpec:
        return self._specs[name]

    def __iter__(self) -> Iterable[KernelSpec]:
        return iter(sorted(self._specs.values(), key=lambda s: -s.priority))

    def __len__(self) -> int:
        return len(self._specs)

    def by_area(self, area: str) -> List[KernelSpec]:
        return [s for s in self if s.area == area]

    def find(self, module: nn.Module, allowed: Optional[Sequence[str]] = None) -> Optional[KernelSpec]:
        for spec in self:
            if allowed is not None and spec.name not in allowed:
                continue
            if spec.targets and not isinstance(module, spec.targets):
                continue
            if spec.available() and spec.match(module):
                return spec
        return None

    def table(self) -> List[Dict[str, str]]:
        return [
            {"name": s.name, "area": s.area, "title": s.title, "available": str(s.available())}
            for s in self
        ]


registry = Registry()


def register_kernel(
    name: str,
    area: str,
    title: str,
    match: MatchFn,
    priority: int = 0,
    targets: Tuple[Type[nn.Module], ...] = (),
    backends: Tuple[Backend, ...] = (Backend.CUDA, Backend.ROCM),
    min_arch: Optional[str] = None,
):
    def deco(build: BuildFn) -> BuildFn:
        registry.add(
            KernelSpec(
                name=name,
                area=area,
                title=title,
                match=match,
                build=build,
                priority=priority,
                targets=targets,
                backends=backends,
                min_arch=min_arch,
            )
        )
        return build

    return deco
