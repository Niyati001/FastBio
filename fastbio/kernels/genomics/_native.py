import torch

from fastbio.backend import has_ext

if has_ext():
    from fastbio import _C  # noqa: F401

_ops = torch.ops.fastbio if has_ext() else None

BASES = "ACGT"
_LUT = torch.full((256,), 4, dtype=torch.uint8)
for _i, _c in enumerate(BASES):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def require_ext(name: str):
    if _ops is None:
        raise RuntimeError(
            f"{name} needs the FastBio native extension. Reinstall with `pip install -e .` "
            "on a machine with CUDA or ROCm."
        )
    return _ops


def pack_reads(reads, device="cuda", pad: int = 8):
    lens = [len(r) for r in reads]
    L = (max(lens) + pad - 1) // pad * pad
    buf = torch.full((len(reads), L), ord("N"), dtype=torch.uint8)
    for i, r in enumerate(reads):
        b = r.encode() if isinstance(r, str) else bytes(r)
        buf[i, : len(b)] = torch.frombuffer(bytearray(b), dtype=torch.uint8)
    return buf.to(device, non_blocking=True), torch.tensor(lens, dtype=torch.int32, device=device)


def decode_kmer(code: int, k: int) -> str:
    out = []
    for _ in range(k):
        out.append(BASES[code & 3])
        code >>= 2
    return "".join(reversed(out))
