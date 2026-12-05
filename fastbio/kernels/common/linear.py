from typing import Optional

import torch
import triton
import triton.language as tl

from fastbio.kernels.common.tuning import matmul_configs

ACT_NONE, ACT_GELU, ACT_SILU, ACT_RELU = 0, 1, 2, 3


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.autotune(configs=matmul_configs(), key=["M", "N", "K"])
@triton.jit
def _linear_act(
    A, W, Bias, C,
    M, N, K,
    sam, sak, swn, swk, scm, scn,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    gid = pid // group
    first_m = gid * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % gsize
    pid_n = (pid % group) // gsize

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptr = A + rm[:, None] * sam + rk[None, :] * sak
    w_ptr = W + rn[None, :] * swn + rk[:, None] * swk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k * BLOCK_K + rk
        a = tl.load(a_ptr, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr, mask=(rn[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc += tl.dot(a, w)
        a_ptr += BLOCK_K * sak
        w_ptr += BLOCK_K * swk

    if HAS_BIAS:
        acc += tl.load(Bias + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if ACT == 1:
        acc = _gelu(acc)
    elif ACT == 2:
        acc = acc * tl.sigmoid(acc)
    elif ACT == 3:
        acc = tl.maximum(acc, 0.0)

    c_ptr = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def linear_bias_act(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], act: int) -> torch.Tensor:
    shape = x.shape
    a = x.reshape(-1, shape[-1])
    M, K = a.shape
    N = weight.shape[0]
    c = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _linear_act[grid](
        a, weight, bias if bias is not None else a, c,
        M, N, K,
        a.stride(0), a.stride(1), weight.stride(0), weight.stride(1), c.stride(0), c.stride(1),
        HAS_BIAS=bias is not None,
        ACT=act,
    )
    return c.view(*shape[:-1], N)


def linear_gelu(x, weight, bias=None):
    return linear_bias_act(x, weight, bias, ACT_GELU)


class FusedLinearAct(torch.nn.Module):
    _fastbio_fused = True

    def __init__(self, linear: torch.nn.Linear, act: int):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.act = act

    def forward(self, x):
        return linear_bias_act(x, self.weight, self.bias, self.act)
