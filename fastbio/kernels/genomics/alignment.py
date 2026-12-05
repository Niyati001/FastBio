from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

from fastbio.registry import register_kernel
from fastbio.kernels.genomics._native import require_ext, pack_reads


@dataclass
class Alignments:
    score: torch.Tensor
    query_end: torch.Tensor
    target_end: torch.Tensor

    def best(self, n: int = 10) -> List[Tuple[int, int]]:
        s, idx = torch.topk(self.score, min(n, self.score.numel()))
        return list(zip(idx.tolist(), s.tolist()))


@torch.no_grad()
def banded_smith_waterman(
    queries: Sequence[str],
    targets: Sequence[str],
    match: int = 2,
    mismatch: int = 4,
    gap_open: int = 6,
    gap_extend: int = 1,
    band: int = 64,
    device: str = "cuda",
) -> Alignments:
    if len(queries) != len(targets):
        raise ValueError("queries and targets must pair up")
    ops = require_ext("banded_smith_waterman")
    q, ql = pack_reads(queries, device)
    t, tl = pack_reads(targets, device)
    score, qe, te = ops.banded_sw(q, ql, t, tl, match, mismatch, gap_open, gap_extend, band)
    return Alignments(score, qe, te)


@torch.no_grad()
def align_to_reference(
    reads: Sequence[str],
    reference: str,
    seeds: torch.Tensor,
    window: int = 64,
    **kw,
) -> Alignments:
    starts = seeds.clamp_min(0).tolist()
    targets = [reference[s : s + len(r) + window] for s, r in zip(starts, reads)]
    return banded_smith_waterman(reads, targets, band=window, **kw)


class FusedAligner(nn.Module):
    _fastbio_fused = True

    def __init__(self, src: nn.Module = None):
        super().__init__()
        self.match = int(getattr(src, "match", 2))
        self.mismatch = int(getattr(src, "mismatch", 4))
        self.gap_open = int(getattr(src, "gap_open", 6))
        self.gap_extend = int(getattr(src, "gap_extend", 1))
        self.band = int(getattr(src, "band", 64))

    def forward(self, queries: Sequence[str], targets: Sequence[str]) -> Alignments:
        return banded_smith_waterman(
            queries, targets, self.match, self.mismatch, self.gap_open, self.gap_extend, self.band
        )


def _is_aligner(m: nn.Module) -> bool:
    n = type(m).__name__.lower()
    return ("smithwaterman" in n or "aligner" in n) and hasattr(m, "gap_open")


@register_kernel(
    name="read_alignment",
    area="genomics",
    title="Read Alignment Kernel",
    match=_is_aligner,
    priority=90,
)
def build(m: nn.Module) -> nn.Module:
    return FusedAligner(m)
