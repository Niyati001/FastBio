from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel
from fastbio.kernels.common.norms import fused_layernorm
from fastbio.kernels.common.linear import linear_bias_act, ACT_NONE
from fastbio.kernels.common.tuning import matmul_configs


@triton.jit
def _ln_gated_proj_kernel(
    Z, Mask, LnW, LnB, Wp, Bp, Wg, Bg, Out,
    M, NN, CZ, CH, eps,
    CZP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    which = tl.program_id(2)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cz = tl.arange(0, CZP)
    rm = rows < M
    zm = rm[:, None] & (cz[None, :] < CZ)
    z = tl.load(Z + rows[:, None] * CZ + cz[None, :], mask=zm, other=0.0).to(tl.float32)
    mean = tl.sum(z, 1) / CZ
    zc = tl.where(zm, z - mean[:, None], 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(zc * zc, 1) / CZ + eps)
    lw = tl.load(LnW + cz, mask=cz < CZ, other=0.0).to(tl.float32)
    lb = tl.load(LnB + cz, mask=cz < CZ, other=0.0).to(tl.float32)
    zn = (zc * rstd[:, None] * lw[None, :] + lb[None, :]).to(Wp.dtype.element_ty)

    ch = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = ch < CH
    off = which * CH
    wmask = (cz[:, None] < CZ) & cm[None, :]
    wp = tl.load(Wp + (off + ch[None, :]) * CZ + cz[:, None], mask=wmask, other=0.0)
    wg = tl.load(Wg + (off + ch[None, :]) * CZ + cz[:, None], mask=wmask, other=0.0)
    p = tl.dot(zn, wp) + tl.load(Bp + off + ch, mask=cm, other=0.0).to(tl.float32)[None, :]
    g = tl.dot(zn, wg) + tl.load(Bg + off + ch, mask=cm, other=0.0).to(tl.float32)[None, :]
    v = tl.sigmoid(g) * p
    if HAS_MASK:
        v = v * tl.load(Mask + rows, mask=rm, other=0.0).to(tl.float32)[:, None]

    bidx = rows // NN
    ij = rows % NN
    dst = Out + which * (M * CH) + (bidx[:, None] * CH + ch[None, :]) * NN + ij[:, None]
    tl.store(dst, v.to(Out.dtype.element_ty), mask=rm[:, None] & cm[None, :])


@triton.autotune(configs=matmul_configs(), key=["N", "OUTGOING"])
@triton.jit
def _triangle_matmul_kernel(
    A, B, X,
    N, CH,
    OUTGOING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    bc = tl.program_id(1)
    num_m = tl.cdiv(N, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first = (pid // group) * GROUP_M
    gs = tl.minimum(num_m - first, GROUP_M)
    pid_m = first + (pid % group) % gs
    pid_n = (pid % group) // gs

    ri = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rj = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_base = A + bc * N * N
    b_base = B + bc * N * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, N, BLOCK_K):
        kk = k0 + rk
        if OUTGOING:
            a = tl.load(a_base + ri[:, None] * N + kk[None, :], mask=(ri[:, None] < N) & (kk[None, :] < N), other=0.0)
            b = tl.load(b_base + rj[None, :] * N + kk[:, None], mask=(rj[None, :] < N) & (kk[:, None] < N), other=0.0)
        else:
            a = tl.load(a_base + kk[None, :] * N + ri[:, None], mask=(ri[:, None] < N) & (kk[None, :] < N), other=0.0)
            b = tl.load(b_base + kk[:, None] * N + rj[None, :], mask=(rj[None, :] < N) & (kk[:, None] < N), other=0.0)
        acc += tl.dot(a, b)

    bidx = bc // CH
    c = bc % CH
    dst = X + ((bidx * N + ri[:, None]) * N + rj[None, :]) * CH + c
    tl.store(dst, acc.to(X.dtype.element_ty), mask=(ri[:, None] < N) & (rj[None, :] < N))


def triangle_multiplication(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    ln_in_w, ln_in_b,
    w_proj, b_proj, w_gate, b_gate,
    ln_out_w, ln_out_b,
    w_z, b_z, w_g, b_g,
    outgoing: bool = True,
    eps: float = 1e-5,
) -> torch.Tensor:
    Bsz, N, N2, CZ = z.shape
    assert N == N2
    CH = w_proj.shape[0] // 2
    z = z.contiguous()
    M = Bsz * N * N
    ab = torch.empty((2, Bsz, CH, N, N), device=z.device, dtype=z.dtype)
    CZP = triton.next_power_of_2(CZ)
    BLOCK_M, BLOCK_C = 64, 64
    mflat = mask.reshape(-1).to(z.dtype).contiguous() if mask is not None else z
    _ln_gated_proj_kernel[(triton.cdiv(M, BLOCK_M), triton.cdiv(CH, BLOCK_C), 2)](
        z, mflat, ln_in_w, ln_in_b, w_proj, b_proj, w_gate, b_gate, ab,
        M, N * N, CZ, CH, eps,
        CZP=CZP, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, HAS_MASK=mask is not None,
        num_warps=4,
    )
    x = torch.empty((Bsz, N, N, CH), device=z.device, dtype=z.dtype)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), Bsz * CH)
    _triangle_matmul_kernel[grid](ab[0], ab[1], x, N, CH, OUTGOING=outgoing)

    x = fused_layernorm(x, ln_out_w, ln_out_b, eps)
    x = linear_bias_act(x, w_z, b_z, ACT_NONE)
    zn = fused_layernorm(z, ln_in_w, ln_in_b, eps)
    g = torch.sigmoid(linear_bias_act(zn, w_g, b_g, ACT_NONE))
    return x * g


class FusedTriangleMultiplication(nn.Module):
    _fastbio_fused = True

    def __init__(self, m: nn.Module):
        super().__init__()
        self.outgoing = getattr(m, "_outgoing", None)
        if self.outgoing is None:
            self.outgoing = "Incoming" not in type(m).__name__
        self.ln_in, self.ln_out = m.layer_norm_in, m.layer_norm_out
        self.w_proj = nn.Parameter(torch.cat([m.linear_a_p.weight, m.linear_b_p.weight]).detach(), requires_grad=False)
        self.b_proj = nn.Parameter(torch.cat([m.linear_a_p.bias, m.linear_b_p.bias]).detach(), requires_grad=False)
        self.w_gate = nn.Parameter(torch.cat([m.linear_a_g.weight, m.linear_b_g.weight]).detach(), requires_grad=False)
        self.b_gate = nn.Parameter(torch.cat([m.linear_a_g.bias, m.linear_b_g.bias]).detach(), requires_grad=False)
        self.linear_z, self.linear_g = m.linear_z, m.linear_g

    def forward(self, z: torch.Tensor, mask: Optional[torch.Tensor] = None, **kw) -> torch.Tensor:
        return triangle_multiplication(
            z, mask,
            self.ln_in.weight, self.ln_in.bias,
            self.w_proj, self.b_proj, self.w_gate, self.b_gate,
            self.ln_out.weight, self.ln_out.bias,
            self.linear_z.weight, self.linear_z.bias, self.linear_g.weight, self.linear_g.bias,
            outgoing=self.outgoing, eps=self.ln_in.eps,
        )


def _is_triangle_mult(m: nn.Module) -> bool:
    return type(m).__name__ in (
        "TriangleMultiplicativeUpdate",
        "TriangleMultiplicationOutgoing",
        "TriangleMultiplicationIncoming",
        "FusedTriangleMultiplicativeUpdate",
    ) and all(hasattr(m, a) for a in ("linear_a_p", "linear_b_p", "linear_a_g", "linear_b_g", "linear_z"))


@register_kernel(
    name="triangle_update",
    area="protein",
    title="Protein Structure Pair Update Kernel",
    match=_is_triangle_mult,
    priority=100,
)
def build(m: nn.Module) -> nn.Module:
    return FusedTriangleMultiplication(m)
