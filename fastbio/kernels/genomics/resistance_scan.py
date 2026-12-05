from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel
from fastbio.kernels.genomics._native import pack_reads

U64_MAX = (1 << 63) - 1


@triton.jit
def _mix64(x):
    x = x ^ (x >> 33)
    x = x * -49064778989728563
    x = x ^ (x >> 33)
    x = x * -4265267296055464877
    x = x ^ (x >> 33)
    return x


@triton.jit
def _kmer_hash_kernel(
    Seq, Lens, Out,
    L, stride,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(Lens + row)
    valid = pos + K <= n
    fwd = tl.zeros((BLOCK,), dtype=tl.int64)
    rev = tl.zeros((BLOCK,), dtype=tl.int64)
    bad = tl.zeros((BLOCK,), dtype=tl.int1)
    for i in tl.static_range(K):
        b = tl.load(Seq + row * stride + pos + i, mask=valid, other=4).to(tl.int64)
        bad = bad | (b > 3)
        fwd = (fwd << 2) | (b & 3)
        rev = rev | ((3 - (b & 3)) << (2 * i))
    can = tl.where(fwd < rev, fwd, rev)
    h = _mix64(can) & 0x7FFFFFFFFFFFFFFF
    h = tl.where(valid & ~bad, h, 0x7FFFFFFFFFFFFFFF)
    tl.store(Out + row * L + pos, h, mask=pos < L)


@triton.jit
def _db_lookup_kernel(
    Hashes, DbHash, DbGene, Hits,
    n_query, n_db,
    LOG2_DB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_query
    h = tl.load(Hashes + offs, mask=m, other=0x7FFFFFFFFFFFFFFF)
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.zeros((BLOCK,), dtype=tl.int64) + n_db
    for _ in tl.static_range(LOG2_DB + 1):
        mid = (lo + hi) // 2
        v = tl.load(DbHash + mid, mask=mid < n_db, other=0x7FFFFFFFFFFFFFFF)
        go_right = v < h
        lo = tl.where(go_right & (lo < hi), mid + 1, lo)
        hi = tl.where(~go_right & (lo < hi), mid, hi)
    found = lo < n_db
    v = tl.load(DbHash + lo, mask=found & m, other=-1)
    hit = m & found & (v == h) & (h != 0x7FFFFFFFFFFFFFFF)
    gene = tl.load(DbGene + lo, mask=hit, other=0)
    tl.atomic_add(Hits + gene, 1, mask=hit)


def kmer_hashes(buf: torch.Tensor, lens: torch.Tensor, k: int = 21) -> torch.Tensor:
    N, L = buf.shape
    out = torch.empty((N, L), device=buf.device, dtype=torch.int64)
    BLOCK = 256
    _kmer_hash_kernel[(triton.cdiv(L, BLOCK), N)](buf, lens, out, L, buf.stride(0), K=k, BLOCK=BLOCK)
    return out


def minhash_sketch(seqs: Sequence[str], k: int = 21, size: int = 1000, device: str = "cuda") -> torch.Tensor:
    buf, lens = pack_reads(seqs, device)
    h = kmer_hashes(buf, lens, k)
    s = min(size, h.shape[1])
    return torch.topk(h, s, dim=1, largest=False, sorted=True).values


@dataclass
class ResistanceDB:
    names: List[str]
    drug_class: List[str]
    hashes: torch.Tensor
    gene_of: torch.Tensor
    kmers_per_gene: torch.Tensor
    k: int

    @classmethod
    def from_fasta(cls, path: str, k: int = 21, device: str = "cuda") -> "ResistanceDB":
        names, classes, seqs, cur = [], [], [], []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if cur:
                        seqs.append("".join(cur))
                        cur = []
                    head = line[1:].split("|")
                    names.append(head[0])
                    classes.append(head[1] if len(head) > 1 else "unknown")
                elif line:
                    cur.append(line)
        if cur:
            seqs.append("".join(cur))
        return cls.from_sequences(names, classes, seqs, k, device)

    @classmethod
    def from_sequences(cls, names, classes, seqs, k=21, device="cuda") -> "ResistanceDB":
        buf, lens = pack_reads(seqs, device)
        h = kmer_hashes(buf, lens, k)
        gene = torch.arange(len(seqs), device=device).view(-1, 1).expand_as(h)
        keep = h != U64_MAX
        hv, gv = h[keep], gene[keep]
        hv, order = torch.sort(hv)
        gv = gv[order]
        uniq = torch.ones_like(hv, dtype=torch.bool)
        uniq[1:] = hv[1:] != hv[:-1]
        hv, gv = hv[uniq], gv[uniq]
        per = torch.bincount(gv, minlength=len(seqs))
        return cls(list(names), list(classes), hv.contiguous(), gv.contiguous(), per, k)


@dataclass
class ResistanceHit:
    gene: str
    drug_class: str
    coverage: float
    kmers: int


@torch.no_grad()
def resistance_scan(contigs: Sequence[str], db: ResistanceDB, min_coverage: float = 0.8) -> List[ResistanceHit]:
    device = db.hashes.device
    buf, lens = pack_reads(contigs, device)
    h = kmer_hashes(buf, lens, db.k).flatten()
    h = h[h != U64_MAX]
    h = torch.unique(h)
    hits = torch.zeros(len(db.names), device=device, dtype=torch.int32)
    n_db = db.hashes.numel()
    _db_lookup_kernel[(triton.cdiv(h.numel(), 1024),)](
        h, db.hashes, db.gene_of, hits, h.numel(), n_db,
        LOG2_DB=max(1, int(n_db).bit_length()), BLOCK=1024,
    )
    cov = hits.float() / db.kmers_per_gene.clamp_min(1).float()
    idx = torch.nonzero(cov >= min_coverage).flatten().tolist()
    out = [ResistanceHit(db.names[i], db.drug_class[i], cov[i].item(), int(hits[i])) for i in idx]
    return sorted(out, key=lambda r: -r.coverage)


class FusedResistanceScanner(nn.Module):
    _fastbio_fused = True

    def __init__(self, src: nn.Module):
        super().__init__()
        self.db: ResistanceDB = src.db if isinstance(getattr(src, "db", None), ResistanceDB) else ResistanceDB.from_fasta(src.db_path, getattr(src, "k", 21))
        self.min_coverage = float(getattr(src, "min_coverage", 0.8))

    def forward(self, contigs: Sequence[str]) -> List[ResistanceHit]:
        return resistance_scan(contigs, self.db, self.min_coverage)


def _is_scanner(m: nn.Module) -> bool:
    n = type(m).__name__.lower()
    return ("resist" in n or "amr" in n) and (hasattr(m, "db") or hasattr(m, "db_path"))


@register_kernel(
    name="resistance_scan",
    area="genomics",
    title="Antibiotic Resistance Gene Search Kernel",
    match=_is_scanner,
    priority=80,
)
def build(m: nn.Module) -> nn.Module:
    return FusedResistanceScanner(m)
