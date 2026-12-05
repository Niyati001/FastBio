import math
from typing import Optional

import torch
import triton
import triton.language as tl

from fastbio.kernels.common.tuning import attention_configs


@triton.autotune(configs=attention_configs(), key=["N_CTX_Q", "N_CTX_K", "HEAD_DIM", "CAUSAL"])
@triton.jit
def _attn_fwd(
    Q, K, V, Out, Mask, Lse,
    sqz, sqh, sqm, sqd,
    skz, skh, skn, skd,
    svz, svh, svn, svd,
    soz, soh, som, sod,
    smz, smn,
    H, N_CTX_Q, N_CTX_K, sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_MASK: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_zh = tl.program_id(1)
    z = pid_zh // H
    h = pid_zh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + z * sqz + h * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqd
    k_base = K + z * skz + h * skh
    v_base = V + z * svz + h * svh

    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX_Q, other=0.0)
    qk_scale = sm_scale * 1.44269504

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX_K) if CAUSAL else N_CTX_K
    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cols = start_n + offs_n
        k = tl.load(
            k_base + cols[None, :] * skn + offs_d[:, None] * skd,
            mask=cols[None, :] < N_CTX_K,
            other=0.0,
        )
        qk = tl.dot(q, k) * qk_scale
        valid = cols[None, :] < N_CTX_K
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= cols[None, :])
        if HAS_MASK:
            pad = tl.load(Mask + z * smz + cols * smn, mask=cols < N_CTX_K, other=0)
            valid = valid & (pad[None, :] != 0)
        qk = tl.where(valid, qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(qk - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + cols[:, None] * svn + offs_d[None, :] * svd,
            mask=cols[:, None] < N_CTX_K,
            other=0.0,
        )
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]

    if STORE_LSE:
        tl.store(Lse + pid_zh * N_CTX_Q + offs_m, m_i + tl.math.log2(l_safe), mask=offs_m < N_CTX_Q)

    o_ptrs = Out + z * soz + h * soh + offs_m[:, None] * som + offs_d[None, :] * sod
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX_Q)


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float] = None,
    causal: bool = False,
    key_padding_mask: Optional[torch.Tensor] = None,
    return_lse: bool = False,
):
    squeeze = q.dim() == 3
    if squeeze:
        q, k, v = q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
    Z, H, M, D = q.shape
    N = k.shape[2]
    if D not in (16, 32, 64, 128, 256):
        pad = triton.next_power_of_2(D) - D
        q, k, v = (torch.nn.functional.pad(t, (0, pad)) for t in (q, k, v))
    Dp = q.shape[-1]
    scale = scale if scale is not None else 1.0 / math.sqrt(D)

    out = torch.empty_like(q)
    lse = torch.empty((Z * H, M), device=q.device, dtype=torch.float32) if return_lse else out
    mask = key_padding_mask.to(torch.int8).contiguous() if key_padding_mask is not None else q
    sm = (mask.stride(0), mask.stride(1)) if key_padding_mask is not None else (0, 0)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), Z * H)
    _attn_fwd[grid](
        q, k, v, out, mask, lse,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        *sm,
        H, M, N, scale,
        HEAD_DIM=Dp,
        CAUSAL=causal,
        HAS_MASK=key_padding_mask is not None,
        STORE_LSE=return_lse,
    )
    out = out[..., :D]
    if squeeze:
        out = out.squeeze(1)
    return (out, lse) if return_lse else out
