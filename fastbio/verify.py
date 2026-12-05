from typing import Any, Sequence, Tuple

import torch
import torch.nn as nn


def _flatten(x: Any):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _flatten(v)
    elif isinstance(x, dict):
        for k in sorted(x):
            yield from _flatten(x[k])
    elif hasattr(x, "to_tuple"):
        yield from _flatten(x.to_tuple())


def compare_outputs(ref: Any, out: Any, atol: float, rtol: float) -> Tuple[bool, float]:
    a, b = list(_flatten(ref)), list(_flatten(out))
    if len(a) != len(b):
        return False, float("inf")
    worst, ok = 0.0, True
    for x, y in zip(a, b):
        if x.shape != y.shape:
            return False, float("inf")
        if not x.is_floating_point():
            if not torch.equal(x, y.to(x.dtype)):
                return False, float("inf")
            continue
        x32, y32 = x.float(), y.float()
        diff = (x32 - y32).abs()
        worst = max(worst, diff.max().item() if diff.numel() else 0.0)
        ok = ok and bool(torch.all(diff <= atol + rtol * x32.abs()))
    return ok, worst


def ssim_mask(a: torch.Tensor, b: torch.Tensor, c1: float = 1e-4, c2: float = 9e-4) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(unbiased=False), b.var(unbiased=False)
    cov = ((a - ma) * (b - mb)).mean()
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).item()


@torch.no_grad()
def verify(
    reference: nn.Module,
    accelerated: nn.Module,
    inputs: Sequence[Any],
    atol: float = 2e-2,
    rtol: float = 2e-2,
) -> Tuple[bool, float]:
    ref = reference(*inputs)
    out = accelerated(*inputs)
    return compare_outputs(ref, out, atol, rtol)
