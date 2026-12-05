import random

import pytest
import torch

from fastbio.backend import has_ext
from fastbio.kernels.genomics import assemble, banded_smith_waterman, ResistanceDB, resistance_scan
from tests.conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu, pytest.mark.skipif(not has_ext(), reason="native ext not built")]


def _genome(n, seed=1):
    rnd = random.Random(seed)
    return "".join(rnd.choice("ACGT") for _ in range(n))


def test_assembly_recovers_genome():
    g = _genome(20_000)
    reads = [g[i : i + 150] for i in range(0, len(g) - 150, 10)]
    asm = assemble(reads, k=31, min_count=1, min_contig=100)
    assert asm.n50 > 15_000
    assert asm.contigs[0] in g or asm.contigs[0][::-1].translate(str.maketrans("ACGT", "TGCA")) in g


def _sw_ref(a, b, ma=2, mm=4, go=6, ge=1):
    n, m = len(a), len(b)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    E = [[-10**9] * (m + 1) for _ in range(n + 1)]
    F = [[-10**9] * (m + 1) for _ in range(n + 1)]
    best = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            E[i][j] = max(H[i - 1][j] - go, E[i - 1][j] - ge)
            F[i][j] = max(H[i][j - 1] - go, F[i][j - 1] - ge)
            s = ma if a[i - 1] == b[j - 1] else -mm
            H[i][j] = max(0, H[i - 1][j - 1] + s, E[i][j], F[i][j])
            best = max(best, H[i][j])
    return best


def test_banded_sw_matches_reference():
    rnd = random.Random(3)
    qs, ts = [], []
    for _ in range(32):
        t = _genome(180, rnd.randint(0, 10**6))
        q = list(t[10:160])
        for _ in range(6):
            q[rnd.randrange(len(q))] = rnd.choice("ACGT")
        qs.append("".join(q))
        ts.append(t)
    res = banded_smith_waterman(qs, ts, band=64)
    ref = torch.tensor([_sw_ref(q, t) for q, t in zip(qs, ts)], dtype=torch.int32)
    assert torch.equal(res.score.cpu(), ref)


def test_resistance_scan():
    genes = [_genome(900, s) for s in range(5)]
    db = ResistanceDB.from_sequences([f"gene{i}" for i in range(5)], ["beta-lactam"] * 5, genes, k=21)
    contig = _genome(3000, 99) + genes[2] + _genome(2000, 98)
    hits = resistance_scan([contig], db)
    assert [h.gene for h in hits] == ["gene2"]
