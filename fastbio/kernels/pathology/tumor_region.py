import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel
from fastbio.kernels.common.attention import flash_attention
from fastbio.kernels.common.norms import fused_layernorm, fused_add_layernorm
from fastbio.kernels.common.linear import linear_bias_act, ACT_GELU, ACT_NONE
from fastbio.kernels.common.graphs import GraphRunner

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@triton.jit
def _patch_embed_kernel(
    Img, W, B, Pos, Out,
    H, Wd, n_pw, n_patches, D,
    sib, sic, sih, siw,
    m0, m1, m2, r0, r1, r2,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    U8: tl.constexpr,
    HAS_POS: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = tl.program_id(2)

    patches = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    dims = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    py = (patches // n_pw) * P
    px = (patches % n_pw) * P
    KTOT: tl.constexpr = 3 * P * P

    acc = tl.zeros((BLOCK_P, BLOCK_D), dtype=tl.float32)
    for k0 in range(0, KTOT, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        c = kk // (P * P)
        rem = kk % (P * P)
        dy = rem // P
        dx = rem % P
        ptr = Img + b * sib + c[None, :] * sic + (py[:, None] + dy[None, :]) * sih + (px[:, None] + dx[None, :]) * siw
        msk = (patches[:, None] < n_patches) & (kk[None, :] < KTOT)
        pix = tl.load(ptr, mask=msk, other=0).to(tl.float32)
        if U8:
            pix = pix * (1.0 / 255.0)
        mean = tl.where(c == 0, m0, tl.where(c == 1, m1, m2))
        rstd = tl.where(c == 0, r0, tl.where(c == 1, r1, r2))
        pix = (pix - mean[None, :]) * rstd[None, :]
        w = tl.load(W + dims[None, :] * KTOT + kk[:, None], mask=(dims[None, :] < D) & (kk[:, None] < KTOT), other=0.0)
        acc += tl.dot(pix.to(w.dtype), w)

    acc += tl.load(B + dims, mask=dims < D, other=0.0).to(tl.float32)[None, :]
    if HAS_POS:
        acc += tl.load(Pos + (patches[:, None] + 1) * D + dims[None, :],
                       mask=(patches[:, None] < n_patches) & (dims[None, :] < D), other=0.0).to(tl.float32)
    optr = Out + b * (n_patches + 1) * D + (patches[:, None] + 1) * D + dims[None, :]
    tl.store(optr, acc.to(Out.dtype.element_ty), mask=(patches[:, None] < n_patches) & (dims[None, :] < D))


@triton.jit
def _region_head_kernel(
    Tok, W, Out, Flags,
    n_patches, D, bias, thresh,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    acc = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d = d0 + tl.arange(0, BLOCK_D)
        t = tl.load(Tok + b * (n_patches + 1) * D + (p[:, None] + 1) * D + d[None, :],
                    mask=(p[:, None] < n_patches) & (d[None, :] < D), other=0.0).to(tl.float32)
        w = tl.load(W + d, mask=d < D, other=0.0).to(tl.float32)
        acc += tl.sum(t * w[None, :], 1)
    prob = tl.sigmoid(acc + bias)
    tl.store(Out + b * n_patches + p, prob, mask=p < n_patches)
    tl.store(Flags + b * n_patches + p, (prob > thresh).to(tl.int8), mask=p < n_patches)


class FusedPatchEmbed(nn.Module):
    _fastbio_fused = True

    def __init__(self, proj: nn.Conv2d, cls_token: torch.Tensor, pos_embed: Optional[torch.Tensor],
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.patch = proj.kernel_size[0]
        self.dim = proj.out_channels
        self.weight = nn.Parameter(proj.weight.detach().reshape(self.dim, -1).contiguous(), requires_grad=False)
        self.bias = nn.Parameter(
            proj.bias.detach() if proj.bias is not None else torch.zeros(self.dim), requires_grad=False
        )
        self.cls_token = cls_token
        self.pos_embed = pos_embed
        self.mean = tuple(float(m) for m in mean)
        self.rstd = tuple(1.0 / float(s) for s in std)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        Bsz, C, H, W = img.shape
        P, D = self.patch, self.dim
        n_ph, n_pw = H // P, W // P
        n = n_ph * n_pw
        out = torch.empty((Bsz, n + 1, D), device=img.device, dtype=self.weight.dtype)
        cls = self.cls_token.reshape(1, D)
        if self.pos_embed is not None:
            cls = cls + self.pos_embed.reshape(-1, D)[:1]
        out[:, 0] = cls.to(out.dtype)
        BLOCK_P, BLOCK_D, BLOCK_K = 64, 64, 32
        grid = (triton.cdiv(n, BLOCK_P), triton.cdiv(D, BLOCK_D), Bsz)
        pos = self.pos_embed.reshape(-1, D) if self.pos_embed is not None else out
        _patch_embed_kernel[grid](
            img, self.weight, self.bias, pos, out,
            H, W, n_pw, n, D,
            *img.stride(),
            *self.mean, *self.rstd,
            P=P, BLOCK_P=BLOCK_P, BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K,
            U8=img.dtype == torch.uint8,
            HAS_POS=self.pos_embed is not None,
            num_warps=4,
        )
        return out


class FusedViTBlock(nn.Module):
    _fastbio_fused = True

    def __init__(self, blk: nn.Module):
        super().__init__()
        attn = blk.attn
        self.heads = attn.num_heads
        self.norm1, self.norm2 = blk.norm1, blk.norm2
        self.qkv_w, self.qkv_b = attn.qkv.weight, attn.qkv.bias
        self.proj_w, self.proj_b = attn.proj.weight, attn.proj.bias
        self.fc1_w, self.fc1_b = blk.mlp.fc1.weight, blk.mlp.fc1.bias
        self.fc2_w, self.fc2_b = blk.mlp.fc2.weight, blk.mlp.fc2.bias
        self.ls1 = getattr(getattr(blk, "ls1", None), "gamma", None)
        self.ls2 = getattr(getattr(blk, "ls2", None), "gamma", None)
        self.scale = attn.scale if hasattr(attn, "scale") else attn.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bsz, N, C = x.shape
        h = fused_layernorm(x, self.norm1.weight, self.norm1.bias, self.norm1.eps)
        qkv = linear_bias_act(h, self.qkv_w, self.qkv_b, ACT_NONE)
        qkv = qkv.view(Bsz, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = flash_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
        a = linear_bias_act(a.transpose(1, 2).reshape(Bsz, N, C), self.proj_w, self.proj_b, ACT_NONE)
        if self.ls1 is not None:
            a = a * self.ls1
        h, x = fused_add_layernorm(a, x, self.norm2.weight, self.norm2.bias, self.norm2.eps, return_residual=True)
        m = linear_bias_act(h, self.fc1_w, self.fc1_b, ACT_GELU)
        m = linear_bias_act(m, self.fc2_w, self.fc2_b, ACT_NONE)
        if self.ls2 is not None:
            m = m * self.ls2
        return x + m


class TumorRegionEncoder(nn.Module):
    _fastbio_fused = True

    def __init__(self, vit: nn.Module):
        super().__init__()
        pe = vit.patch_embed
        self.embed = FusedPatchEmbed(pe.proj, vit.cls_token, getattr(vit, "pos_embed", None))
        self.blocks = nn.ModuleList(FusedViTBlock(b) for b in vit.blocks)
        self.norm = vit.norm
        self.head = vit.head if isinstance(vit.head, nn.Linear) else None
        self.global_pool = getattr(vit, "global_pool", "token")

    def forward_tokens(self, img: torch.Tensor) -> torch.Tensor:
        x = self.embed(img)
        for blk in self.blocks:
            x = blk(x)
        return fused_layernorm(x, self.norm.weight, self.norm.bias, self.norm.eps)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.forward_tokens(img)
        x = x[:, 1:].mean(1) if self.global_pool == "avg" else x[:, 0]
        return self.head(x) if self.head is not None else x


class TumorRegionDetector(nn.Module):
    _fastbio_fused = True

    def __init__(self, encoder: nn.Module, head_w: torch.Tensor, head_b: float, threshold: float = 0.5,
                 cuda_graph: bool = True):
        super().__init__()
        self.encoder = TumorRegionEncoder(encoder)
        self.head_w = nn.Parameter(head_w.detach().flatten(), requires_grad=False)
        self.head_b = float(head_b)
        self.threshold = threshold
        self.runner = GraphRunner(self._tokens) if cuda_graph else None

    def _tokens(self, img):
        return self.encoder.forward_tokens(img)

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tok = self.runner(img) if self.runner is not None else self._tokens(img)
        Bsz, n1, D = tok.shape
        n = n1 - 1
        probs = torch.empty((Bsz, n), device=img.device, dtype=torch.float32)
        flags = torch.empty((Bsz, n), device=img.device, dtype=torch.int8)
        _region_head_kernel[(triton.cdiv(n, 64), Bsz)](
            tok, self.head_w, probs, flags, n, D, self.head_b, self.threshold,
            BLOCK_P=64, BLOCK_D=128, num_warps=4,
        )
        side = int(math.isqrt(n))
        return probs.view(Bsz, side, side), flags.view(Bsz, side, side)


@torch.no_grad()
def detect_regions(slide: torch.Tensor, detector: TumorRegionDetector, tile: int = 224, batch: int = 64):
    C, H, W = slide.shape
    tiles = slide.unfold(1, tile, tile).unfold(2, tile, tile)
    ny, nx = tiles.shape[1], tiles.shape[2]
    tiles = tiles.permute(1, 2, 0, 3, 4).reshape(-1, C, tile, tile).contiguous()
    probs, flags = [], []
    for i in range(0, tiles.shape[0], batch):
        p, f = detector(tiles[i : i + batch])
        probs.append(p)
        flags.append(f)
    probs = torch.cat(probs).view(ny, nx, *probs[0].shape[1:])
    flags = torch.cat(flags).view(ny, nx, *flags[0].shape[1:])
    return probs, flags


def _is_vit(m: nn.Module) -> bool:
    return (
        type(m).__name__ == "VisionTransformer"
        and hasattr(m, "patch_embed")
        and isinstance(getattr(m.patch_embed, "proj", None), nn.Conv2d)
        and all(hasattr(b, "attn") and hasattr(b.attn, "qkv") for b in m.blocks)
    )


@register_kernel(
    name="tumor_region",
    area="pathology",
    title="Tumor Region Detection Kernel",
    match=_is_vit,
    priority=100,
)
def build(vit: nn.Module) -> nn.Module:
    return GraphRunner(TumorRegionEncoder(vit))
