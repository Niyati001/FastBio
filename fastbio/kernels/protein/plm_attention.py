import math
from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel
from fastbio.kernels.common.linear import linear_bias_act, ACT_NONE
from fastbio.kernels.common.tuning import attention_configs


@triton.autotune(configs=attention_configs(), key=["N_CTX", "HEAD_DIM"])
@triton.jit
def _rotary_attn_fwd(
    QKV, Cos, Sin, Mask, Out,
    sb, sn, sh,
    sob, son, soh,
    H, N_CTX, sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    HALF: tl.constexpr = HEAD_DIM // 2

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    rot_d = tl.where(offs_d < HALF, offs_d + HALF, offs_d - HALF)
    sign = tl.where(offs_d < HALF, -1.0, 1.0)

    base = QKV + b * sb + h * sh
    q_off = offs_m[:, None] * sn + offs_d[None, :]
    qm = offs_m[:, None] < N_CTX
    q = tl.load(base + q_off, mask=qm, other=0.0).to(tl.float32)
    q_r = tl.load(base + offs_m[:, None] * sn + rot_d[None, :], mask=qm, other=0.0).to(tl.float32)
    cq = tl.load(Cos + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=qm, other=1.0)
    sq = tl.load(Sin + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=qm, other=0.0)
    q = (q * cq + sign[None, :] * q_r * sq) * (sm_scale * 1.44269504)
    q = q.to(QKV.dtype.element_ty)

    k_base = base + H * HEAD_DIM
    v_base = base + 2 * H * HEAD_DIM

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start in range(0, N_CTX, BLOCK_N):
        cols = start + offs_n
        km = cols[:, None] < N_CTX
        k = tl.load(k_base + cols[:, None] * sn + offs_d[None, :], mask=km, other=0.0).to(tl.float32)
        k_r = tl.load(k_base + cols[:, None] * sn + rot_d[None, :], mask=km, other=0.0).to(tl.float32)
        ck = tl.load(Cos + cols[:, None] * HEAD_DIM + offs_d[None, :], mask=km, other=1.0)
        sk = tl.load(Sin + cols[:, None] * HEAD_DIM + offs_d[None, :], mask=km, other=0.0)
        k = (k * ck + sign[None, :] * k_r * sk).to(QKV.dtype.element_ty)

        s = tl.dot(q, tl.trans(k))
        valid = cols[None, :] < N_CTX
        if HAS_MASK:
            pad = tl.load(Mask + b * N_CTX + cols, mask=cols < N_CTX, other=0)
            valid = valid & (pad[None, :] != 0)
        s = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + cols[:, None] * sn + offs_d[None, :], mask=km, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    o = Out + b * sob + h * soh + offs_m[:, None] * son + offs_d[None, :]
    tl.store(o, acc.to(Out.dtype.element_ty), mask=qm)


_ROPE_CACHE = {}


def _rope_tables(n: int, d: int, device, base: float = 10000.0):
    key = (n, d, device)
    if key not in _ROPE_CACHE:
        inv = 1.0 / (base ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / d))
        t = torch.arange(n, device=device, dtype=torch.float32)
        f = torch.outer(t, inv)
        emb = torch.cat([f, f], dim=-1)
        _ROPE_CACHE[key] = (emb.cos().contiguous(), emb.sin().contiguous())
    return _ROPE_CACHE[key]


def rotary_attention(qkv: torch.Tensor, heads: int, attention_mask: Optional[torch.Tensor] = None,
                     scale: Optional[float] = None) -> torch.Tensor:
    Bsz, N, three_c = qkv.shape
    C = three_c // 3
    D = C // heads
    qkv = qkv.contiguous()
    cos, sin = _rope_tables(N, D, qkv.device)
    out = torch.empty((Bsz, N, C), device=qkv.device, dtype=qkv.dtype)
    mask = attention_mask.to(torch.int8).contiguous() if attention_mask is not None else out
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]), Bsz * heads)
    _rotary_attn_fwd[grid](
        qkv, cos, sin, mask, out,
        qkv.stride(0), qkv.stride(1), D,
        out.stride(0), out.stride(1), D,
        heads, N, scale if scale is not None else 1.0 / math.sqrt(D),
        HEAD_DIM=D,
        HAS_MASK=attention_mask is not None,
    )
    return out


class FusedESMSelfAttention(nn.Module):
    _fastbio_fused = True

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.heads = attn.num_attention_heads
        w = torch.cat([attn.query.weight, attn.key.weight, attn.value.weight], 0)
        b = torch.cat([attn.query.bias, attn.key.bias, attn.value.bias], 0)
        self.qkv_w = nn.Parameter(w.detach().contiguous(), requires_grad=False)
        self.qkv_b = nn.Parameter(b.detach().contiguous(), requires_grad=False)
        self.scale = attn.attention_head_size ** -0.5

    def forward(self, hidden_states, attention_mask=None, head_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, past_key_value=None, output_attentions=False, **kw):
        qkv = linear_bias_act(hidden_states, self.qkv_w, self.qkv_b, ACT_NONE)
        pad = None
        if attention_mask is not None:
            m = attention_mask
            pad = (m.view(m.shape[0], -1) > -1).to(torch.int8) if m.dtype.is_floating_point else m
        ctx = rotary_attention(qkv, self.heads, pad, self.scale)
        return (ctx, None) if output_attentions else (ctx,)


def _is_esm_attention(m: nn.Module) -> bool:
    return (
        type(m).__name__ == "EsmSelfAttention"
        and getattr(m, "position_embedding_type", "rotary") == "rotary"
        and getattr(m, "rotary_embeddings", None) is not None
    )


@register_kernel(
    name="plm_attention",
    area="protein",
    title="Protein Language Model Attention Kernel",
    match=_is_esm_attention,
    priority=100,
)
def build(m: nn.Module) -> nn.Module:
    return FusedESMSelfAttention(m)
