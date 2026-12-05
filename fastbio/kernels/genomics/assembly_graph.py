from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from fastbio.registry import register_kernel
from fastbio.kernels.genomics._native import require_ext, pack_reads, decode_kmer

Reads = Union[Sequence[str], Tuple[torch.Tensor, torch.Tensor]]


@dataclass
class Assembly:
    contigs: List[str]
    n_kmers: int
    n_nodes: int
    n_edges: int

    @property
    def total_length(self) -> int:
        return sum(len(c) for c in self.contigs)

    @property
    def n50(self) -> int:
        lens = sorted((len(c) for c in self.contigs), reverse=True)
        half, acc = self.total_length / 2, 0
        for l in lens:
            acc += l
            if acc >= half:
                return l
        return 0

    def summary(self) -> Dict[str, float]:
        return {
            "contigs": len(self.contigs),
            "total_bp": self.total_length,
            "n50_bp": self.n50,
            "largest_bp": max((len(c) for c in self.contigs), default=0),
        }


def _as_tensors(reads: Reads, device) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(reads, tuple) and isinstance(reads[0], torch.Tensor):
        return reads[0].to(device), reads[1].to(device, torch.int32)
    return pack_reads(reads, device=device)


def count_kmers(reads: Reads, k: int = 31, min_count: int = 2, load_factor: float = 0.6,
                device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    ops = require_ext("count_kmers")
    buf, lens = _as_tensors(reads, device)
    keys, counts = ops.count_kmers(buf, lens, k, min_count, load_factor)
    return keys, counts


def build_debruijn(kmers: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ops = require_ext("build_debruijn")
    nodes, src, dst = ops.debruijn(kmers.contiguous(), k)
    return nodes, src, dst


def compact_unitigs(nodes: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
    ops = require_ext("compact_unitigs")
    tail, rank, in_deg, out_deg = ops.unitigs(src, dst, nodes.numel())
    return tail, rank, in_deg, out_deg


def spell_contigs(nodes: torch.Tensor, tail: torch.Tensor, rank: torch.Tensor, in_deg: torch.Tensor,
                  k: int, min_len: int = 0) -> List[str]:
    order = torch.argsort(tail * (rank.max() + 1) + (rank.max() - rank))
    t = tail[order].cpu().numpy()
    codes = nodes[order].cpu().numpy()
    breaks = np.flatnonzero(np.diff(t)) + 1
    contigs: List[str] = []
    seen = set()
    for grp in np.split(np.arange(len(t)), breaks):
        if len(grp) == 0:
            continue
        seq = [decode_kmer(int(codes[grp[0]]), k - 1)]
        seq += [decode_kmer(int(codes[i]), k - 1)[-1] for i in grp[1:]]
        s = "".join(seq)
        if len(s) < min_len:
            continue
        rc = s[::-1].translate(str.maketrans("ACGT", "TGCA"))
        key = min(s, rc)
        if key in seen:
            continue
        seen.add(key)
        contigs.append(s)
    return contigs


@torch.no_grad()
def assemble(reads: Reads, k: int = 31, min_count: int = 2, min_contig: int = 200,
             device: str = "cuda") -> Assembly:
    kmers, _ = count_kmers(reads, k, min_count, device=device)
    nodes, src, dst = build_debruijn(kmers, k)
    tail, rank, in_deg, _ = compact_unitigs(nodes, src, dst)
    contigs = spell_contigs(nodes, tail, rank, in_deg, k, min_contig)
    contigs.sort(key=len, reverse=True)
    return Assembly(contigs, kmers.numel(), nodes.numel(), src.numel())


class FusedAssembler(nn.Module):
    _fastbio_fused = True

    def __init__(self, src: nn.Module = None, k: int = 31, min_count: int = 2, min_contig: int = 200):
        super().__init__()
        self.k = int(getattr(src, "k", k))
        self.min_count = int(getattr(src, "min_count", min_count))
        self.min_contig = int(getattr(src, "min_contig", min_contig))

    def forward(self, reads: Reads) -> Assembly:
        return assemble(reads, self.k, self.min_count, self.min_contig)

    def assemble(self, reads: Reads) -> Assembly:
        return self.forward(reads)


def _is_assembler(m: nn.Module) -> bool:
    name = type(m).__name__.lower()
    return ("assembler" in name or "debruijn" in name) and hasattr(m, "k") and hasattr(m, "assemble")


@register_kernel(
    name="assembly_graph",
    area="genomics",
    title="Genome Assembly Graph Kernel",
    match=_is_assembler,
    priority=100,
)
def build(m: nn.Module) -> nn.Module:
    return FusedAssembler(m)
