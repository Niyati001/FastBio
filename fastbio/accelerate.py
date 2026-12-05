import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from fastbio.config import config as global_config, Config
from fastbio.registry import registry, KernelSpec
from fastbio.capture import InputCapture
from fastbio.fx_passes import run_fx_passes
from fastbio.verify import compare_outputs

log = logging.getLogger("fastbio")


@dataclass
class Swap:
    path: str
    kernel: str
    original: str
    max_abs_err: float = 0.0
    verified: bool = False


@dataclass
class Report:
    swaps: List[Swap] = field(default_factory=list)
    rejected: List[Tuple[str, str, str]] = field(default_factory=list)
    fx_rewrites: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def kernels_used(self) -> List[str]:
        return sorted({s.kernel for s in self.swaps} | set(self.fx_rewrites))

    def __str__(self) -> str:
        lines = [f"FastBio: {len(self.swaps)} module swaps, {sum(self.fx_rewrites.values())} graph rewrites"]
        for s in self.swaps:
            mark = "ok" if s.verified else "--"
            lines.append(f"  [{mark}] {s.path:<48} {s.original:<24} -> {s.kernel}  err={s.max_abs_err:.2e}")
        for k, n in self.fx_rewrites.items():
            lines.append(f"  [fx] {k} x{n}")
        for path, kern, why in self.rejected:
            lines.append(f"  [fallback] {path} ({kern}): {why}")
        lines.append(f"  done in {self.seconds:.2f}s")
        return "\n".join(lines)


class AcceleratedModule(nn.Module):
    def __init__(self, module: nn.Module, report: Report):
        super().__init__()
        self.module = module
        self.fastbio_report = report

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


def _set_submodule(root: nn.Module, path: str, new: nn.Module) -> None:
    parent_path, _, leaf = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, leaf, new)


def _candidates(model: nn.Module, cfg: Config) -> List[Tuple[str, nn.Module, KernelSpec]]:
    found: List[Tuple[str, nn.Module, KernelSpec]] = []
    claimed: List[str] = []
    for path, mod in model.named_modules():
        if not path or any(path.startswith(c + ".") for c in claimed):
            continue
        spec = registry.find(mod)
        if spec is None or not cfg.enabled(spec.name):
            continue
        found.append((path, mod, spec))
        claimed.append(path)
    return found


@torch.no_grad()
def accelerate(
    model: nn.Module,
    example_inputs: Optional[Sequence[Any]] = None,
    example_kwargs: Optional[Dict[str, Any]] = None,
    *,
    dtype: Optional[torch.dtype] = None,
    verify: Optional[bool] = None,
    only: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    graph_passes: bool = True,
    inplace: bool = False,
) -> AcceleratedModule:
    t0 = time.perf_counter()
    cfg = copy.copy(global_config)
    if dtype is not None:
        cfg.dtype = dtype
    if verify is not None:
        cfg.verify = verify
    if only is not None:
        cfg.only = set(only)
    if exclude is not None:
        cfg.disabled = set(cfg.disabled) | set(exclude)

    if not inplace:
        model = copy.deepcopy(model)
    model.eval()
    device = next(model.parameters()).device
    report = Report()

    candidates = _candidates(model, cfg)
    capture = InputCapture([path for path, _, _ in candidates])
    if cfg.verify and example_inputs is not None:
        capture.attach(model)
        model(*example_inputs, **(example_kwargs or {}))
        capture.detach()

    for path, mod, spec in candidates:
        try:
            fused = spec.build(mod).to(device).eval()
        except Exception as e:
            report.rejected.append((path, spec.name, f"build failed: {e}"))
            continue

        swap = Swap(path=path, kernel=spec.name, original=type(mod).__name__)
        samples = capture.samples(path)
        if cfg.verify and samples:
            ok, err = True, 0.0
            for args, kwargs in samples:
                ref = mod(*args, **kwargs)
                out = fused(*args, **kwargs)
                good, e = compare_outputs(ref, out, cfg.verify_atol, cfg.verify_rtol)
                ok, err = ok and good, max(err, e)
            swap.max_abs_err, swap.verified = err, ok
            if not ok and cfg.fallback:
                report.rejected.append((path, spec.name, f"verification failed (err={err:.3e})"))
                continue

        _set_submodule(model, path, fused)
        report.swaps.append(swap)
        if cfg.verbose:
            log.info("swapped %s -> %s", path, spec.name)

    if graph_passes:
        model, report.fx_rewrites = run_fx_passes(model, cfg, example_inputs)

    report.seconds = time.perf_counter() - t0
    if cfg.verbose:
        log.info("\n%s", report)
    return AcceleratedModule(model, report)
