from typing import Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel


@triton.jit
def _gated_score_kernel(
    H, Va, Ba, Ub, Bb, Wc, Score,
    N, D, L, bc,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for l0 in range(0, L, BLOCK_L):
        ls = l0 + tl.arange(0, BLOCK_L)
        a = tl.zeros((BLOCK_N, BLOCK_L), dtype=tl.float32)
        g = tl.zeros((BLOCK_N, BLOCK_L), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            ds = d0 + tl.arange(0, BLOCK_D)
            h = tl.load(H + rows[:, None] * D + ds[None, :], mask=(rows[:, None] < N) & (ds[None, :] < D), other=0.0)
            va = tl.load(Va + ls[None, :] * D + ds[:, None], mask=(ls[None, :] < L) & (ds[:, None] < D), other=0.0)
            ub = tl.load(Ub + ls[None, :] * D + ds[:, None], mask=(ls[None, :] < L) & (ds[:, None] < D), other=0.0)
            a += tl.dot(h, va)
            g += tl.dot(h, ub)
        a += tl.load(Ba + ls, mask=ls < L, other=0.0).to(tl.float32)[None, :]
        g += tl.load(Bb + ls, mask=ls < L, other=0.0).to(tl.float32)[None, :]
        t = 2.0 * tl.sigmoid(2.0 * a) - 1.0
        gated = t * tl.sigmoid(g)
        wc = tl.load(Wc + ls, mask=ls < L, other=0.0).to(tl.float32)
        score += tl.sum(gated * wc[None, :], 1)
    tl.store(Score + rows, score + bc, mask=rows < N)


@triton.jit
def _softmax_pool_kernel(
    H, Score, Out, Attn,
    N, D, max_s, inv_sum,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    ds = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        rows = n0 + tl.arange(0, BLOCK_N)
        s = tl.load(Score + rows, mask=rows < N, other=float("-inf"))
        w = tl.exp(s - max_s) * inv_sum
        if pid_d == 0:
            tl.store(Attn + rows, w, mask=rows < N)
        h = tl.load(H + rows[:, None] * D + ds[None, :], mask=(rows[:, None] < N) & (ds[None, :] < D), other=0.0)
        acc += tl.sum(h.to(tl.float32) * w[:, None], 0)
    tl.store(Out + ds, acc, mask=ds < D)


def gated_attention_pool(
    h: torch.Tensor,
    va: torch.Tensor, ba: torch.Tensor,
    ub: torch.Tensor, bb: torch.Tensor,
    wc: torch.Tensor, bc: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h = h.contiguous()
    N, D = h.shape
    L = va.shape[0]
    score = torch.empty(N, device=h.device, dtype=torch.float32)
    _gated_score_kernel[(triton.cdiv(N, 64),)](
        h, va, ba, ub, bb, wc, score, N, D, L, bc,
        BLOCK_N=64, BLOCK_D=64, BLOCK_L=64, num_warps=4,
    )
    max_s = score.max()
    inv = 1.0 / torch.exp(score - max_s).sum()
    out = torch.empty(D, device=h.device, dtype=torch.float32)
    attn = torch.empty(N, device=h.device, dtype=torch.float32)
    _softmax_pool_kernel[(triton.cdiv(D, 128),)](
        h, score, out, attn, N, D, max_s.item(), inv.item(),
        BLOCK_N=128, BLOCK_D=128, num_warps=4,
    )
    return out.to(h.dtype), attn


class FusedGatedMIL(nn.Module):
    _fastbio_fused = True

    def __init__(self, m: nn.Module):
        super().__init__()
        a, b, c = _find_gated_layers(m)
        self.va, self.ba = a.weight, a.bias
        self.ub, self.bb = b.weight, b.bias
        self.wc = c.weight.flatten()
        self.bc = float(c.bias.item()) if c.bias is not None else 0.0
        self.classifier = getattr(m, "classifier", None)
        self.fc = getattr(m, "fc", None)

    def forward(self, bag: torch.Tensor, return_attention: bool = False):
        squeeze = bag.dim() == 3
        bags = bag if squeeze else bag.unsqueeze(0)
        pooled, attns = [], []
        for x in bags:
            if self.fc is not None:
                x = self.fc(x)
            p, a = gated_attention_pool(x, self.va, self.ba, self.ub, self.bb, self.wc, self.bc)
            pooled.append(p)
            attns.append(a)
        z = torch.stack(pooled)
        logits = self.classifier(z) if self.classifier is not None else z
        if not squeeze:
            logits = logits.squeeze(0)
        return (logits, torch.stack(attns)) if return_attention else logits


def _find_gated_layers(m: nn.Module):
    net = getattr(m, "attention_net", m)
    gate = getattr(net, "attention_a", None), getattr(net, "attention_b", None), getattr(net, "attention_c", None)
    if all(g is not None for g in gate):
        lin = lambda s: s if isinstance(s, nn.Linear) else next(x for x in s if isinstance(x, nn.Linear))
        return lin(gate[0]), lin(gate[1]), lin(gate[2])
    raise ValueError("no gated attention head")


def _is_gated_mil(m: nn.Module) -> bool:
    try:
        _find_gated_layers(m)
        return type(m).__name__ in ("Attn_Net_Gated", "CLAM_SB", "CLAM_MB", "GatedAttentionMIL", "ABMIL")
    except (ValueError, StopIteration):
        return False


@register_kernel(
    name="mil_pooling",
    area="pathology",
    title="Whole-Slide Aggregation Kernel",
    match=_is_gated_mil,
    priority=80,
)
def build(m: nn.Module) -> nn.Module:
    return FusedGatedMIL(m)
