from typing import Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel

REF_HE = torch.tensor([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
REF_MAX_C = torch.tensor([1.9705, 1.0308])


@triton.jit
def _od_stats_kernel(
    Img, Cov, Count,
    n_pix, Io, beta,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_pix
    base = Img + b * n_pix * 3 + offs * 3
    r = tl.load(base + 0, mask=m, other=255).to(tl.float32)
    g = tl.load(base + 1, mask=m, other=255).to(tl.float32)
    bl = tl.load(base + 2, mask=m, other=255).to(tl.float32)
    odr = -tl.log((r + 1.0) / Io)
    odg = -tl.log((g + 1.0) / Io)
    odb = -tl.log((bl + 1.0) / Io)
    keep = m & (odr > beta) & (odg > beta) & (odb > beta)
    odr = tl.where(keep, odr, 0.0)
    odg = tl.where(keep, odg, 0.0)
    odb = tl.where(keep, odb, 0.0)
    out = Cov + b * 9
    tl.atomic_add(out + 0, tl.sum(odr * odr, 0))
    tl.atomic_add(out + 1, tl.sum(odr * odg, 0))
    tl.atomic_add(out + 2, tl.sum(odr * odb, 0))
    tl.atomic_add(out + 4, tl.sum(odg * odg, 0))
    tl.atomic_add(out + 5, tl.sum(odg * odb, 0))
    tl.atomic_add(out + 8, tl.sum(odb * odb, 0))
    tl.atomic_add(Count + b, tl.sum(keep.to(tl.float32), 0))


@triton.jit
def _project_kernel(
    Img, Basis, Phi,
    n_pix, Io, beta,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_pix
    base = Img + b * n_pix * 3 + offs * 3
    odr = -tl.log((tl.load(base + 0, mask=m, other=255).to(tl.float32) + 1.0) / Io)
    odg = -tl.log((tl.load(base + 1, mask=m, other=255).to(tl.float32) + 1.0) / Io)
    odb = -tl.log((tl.load(base + 2, mask=m, other=255).to(tl.float32) + 1.0) / Io)
    keep = m & (odr > beta) & (odg > beta) & (odb > beta)
    e = Basis + b * 6
    x = odr * tl.load(e + 0) + odg * tl.load(e + 1) + odb * tl.load(e + 2)
    y = odr * tl.load(e + 3) + odg * tl.load(e + 4) + odb * tl.load(e + 5)
    phi = tl.math.atan2(y, x)
    tl.store(Phi + b * n_pix + offs, tl.where(keep, phi, float("nan")), mask=m)


@triton.jit
def _normalize_kernel(
    Img, Out, Hinv, Href, Scale,
    n_pix, Io,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_pix
    base = Img + b * n_pix * 3 + offs * 3
    odr = -tl.log((tl.load(base + 0, mask=m, other=255).to(tl.float32) + 1.0) / Io)
    odg = -tl.log((tl.load(base + 1, mask=m, other=255).to(tl.float32) + 1.0) / Io)
    odb = -tl.log((tl.load(base + 2, mask=m, other=255).to(tl.float32) + 1.0) / Io)
    hi = Hinv + b * 6
    c0 = (odr * tl.load(hi + 0) + odg * tl.load(hi + 1) + odb * tl.load(hi + 2)) * tl.load(Scale + b * 2 + 0)
    c1 = (odr * tl.load(hi + 3) + odg * tl.load(hi + 4) + odb * tl.load(hi + 5)) * tl.load(Scale + b * 2 + 1)
    obase = Out + b * n_pix * 3 + offs * 3
    for ch in tl.static_range(3):
        od = c0 * tl.load(Href + ch * 2 + 0) + c1 * tl.load(Href + ch * 2 + 1)
        v = Io * tl.exp(-od)
        v = tl.minimum(tl.maximum(v, 0.0), 255.0)
        tl.store(obase + ch, v.to(tl.uint8), mask=m)


def _stain_matrix(img: torch.Tensor, Io: float, beta: float, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    Bsz, H, W, _ = img.shape
    n = H * W
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK), Bsz)
    cov = torch.zeros((Bsz, 9), device=img.device, dtype=torch.float32)
    cnt = torch.zeros((Bsz,), device=img.device, dtype=torch.float32)
    _od_stats_kernel[grid](img, cov, cnt, n, Io, beta, BLOCK=BLOCK)
    cov = cov.view(Bsz, 3, 3)
    cov = torch.triu(cov) + torch.triu(cov, 1).transpose(1, 2)
    cov = cov / cnt.clamp_min(1).view(-1, 1, 1)
    _, vecs = torch.linalg.eigh(cov)
    basis = vecs[:, :, 1:3].flip(-1)
    basis = basis * torch.sign(basis[:, :1, :]).clamp_min(0).mul(2).sub(1)
    phi = torch.empty((Bsz, n), device=img.device, dtype=torch.float32)
    _project_kernel[grid](img, basis.transpose(1, 2).contiguous(), phi, n, Io, beta, BLOCK=BLOCK)
    lo = torch.nanquantile(phi, alpha / 100.0, dim=1)
    hi = torch.nanquantile(phi, 1.0 - alpha / 100.0, dim=1)
    v1 = torch.einsum("bij,bj->bi", basis, torch.stack([lo.cos(), lo.sin()], -1))
    v2 = torch.einsum("bij,bj->bi", basis, torch.stack([hi.cos(), hi.sin()], -1))
    first_h = (v1[:, 0] > v2[:, 0]).view(-1, 1)
    he = torch.stack([torch.where(first_h, v1, v2), torch.where(first_h, v2, v1)], -1)
    return he, cnt


def macenko_normalize(
    img: torch.Tensor,
    target_he: Optional[torch.Tensor] = None,
    target_max_c: Optional[torch.Tensor] = None,
    Io: float = 240.0,
    alpha: float = 1.0,
    beta: float = 0.15,
) -> torch.Tensor:
    squeeze = img.dim() == 3
    if squeeze:
        img = img.unsqueeze(0)
    img = img.contiguous()
    Bsz, H, W, _ = img.shape
    n = H * W
    href = (target_he if target_he is not None else REF_HE).to(img.device, torch.float32).contiguous()
    maxc_ref = (target_max_c if target_max_c is not None else REF_MAX_C).to(img.device, torch.float32)

    he, _ = _stain_matrix(img, Io, beta, alpha)
    hinv = torch.linalg.pinv(he)
    od = -torch.log((img.float().view(Bsz, -1, 3) + 1.0) / Io)
    conc = torch.einsum("bij,bnj->bni", hinv, od)
    maxc = torch.quantile(conc, 0.99, dim=1)
    scale = (maxc_ref.view(1, 2) / maxc.clamp_min(1e-6)).contiguous()

    out = torch.empty_like(img)
    _normalize_kernel[(triton.cdiv(n, 1024), Bsz)](
        img, out, hinv.contiguous(), href, scale, n, Io, BLOCK=1024
    )
    return out.squeeze(0) if squeeze else out


class FusedMacenko(nn.Module):
    _fastbio_fused = True

    def __init__(self, src: Optional[nn.Module] = None, Io: float = 240.0, alpha: float = 1.0, beta: float = 0.15):
        super().__init__()
        he = getattr(src, "HERef", None)
        mc = getattr(src, "maxCRef", None)
        self.register_buffer("target_he", torch.as_tensor(he, dtype=torch.float32) if he is not None else REF_HE.clone())
        self.register_buffer("target_max_c", torch.as_tensor(mc, dtype=torch.float32) if mc is not None else REF_MAX_C.clone())
        self.Io = float(getattr(src, "Io", Io))
        self.alpha = float(getattr(src, "alpha", alpha))
        self.beta = float(getattr(src, "beta", beta))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        chw = img.dim() >= 3 and img.shape[-3] == 3 and img.shape[-1] != 3
        if chw:
            img = img.movedim(-3, -1)
        if img.dtype != torch.uint8:
            img = (img.clamp(0, 1) * 255).to(torch.uint8) if img.max() <= 1.0 else img.to(torch.uint8)
        out = macenko_normalize(img, self.target_he, self.target_max_c, self.Io, self.alpha, self.beta)
        return out.movedim(-1, -3) if chw else out


def _is_macenko(m: nn.Module) -> bool:
    name = type(m).__name__.lower()
    return "macenko" in name and (hasattr(m, "HERef") or hasattr(m, "normalize"))


@register_kernel(
    name="stain_normalization",
    area="pathology",
    title="Stain Normalization Kernel",
    match=_is_macenko,
    priority=90,
)
def build(m: nn.Module) -> nn.Module:
    return FusedMacenko(m)
