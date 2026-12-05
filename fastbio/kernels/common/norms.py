import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_fwd(
    X, R, Y, Rout, W, B, Mean, Rstd,
    stride, N, eps,
    HAS_RES: tl.constexpr,
    STORE_RES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + row * stride + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_RES:
        x += tl.load(R + row * stride + cols, mask=m, other=0.0).to(tl.float32)
        if STORE_RES:
            tl.store(Rout + row * stride + cols, x.to(Rout.dtype.element_ty), mask=m)
    mean = tl.sum(x, 0) / N
    xc = tl.where(m, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    w = tl.load(W + cols, mask=m, other=1.0).to(tl.float32)
    b = tl.load(B + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + row * stride + cols, (xc * rstd * w + b).to(Y.dtype.element_ty), mask=m)


def _launch(x, residual, weight, bias, eps, store_res):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, N = x2.shape
    y = torch.empty_like(x2)
    r = residual.reshape(-1, N).contiguous() if residual is not None else x2
    rout = torch.empty_like(x2) if store_res else x2
    mean = torch.empty(M, device=x.device, dtype=torch.float32)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    BLOCK = triton.next_power_of_2(N)
    warps = min(max(BLOCK // 256, 1), 16)
    _layernorm_fwd[(M,)](
        x2, r, y, rout, weight, bias, mean, rstd,
        x2.stride(0), N, eps,
        HAS_RES=residual is not None,
        STORE_RES=store_res,
        BLOCK=BLOCK,
        num_warps=warps,
    )
    return y.view(shape), rout.view(shape)


def fused_layernorm(x, weight, bias, eps=1e-5):
    return _launch(x, None, weight, bias, eps, False)[0]


def fused_add_layernorm(x, residual, weight, bias, eps=1e-5, return_residual=False):
    y, r = _launch(x, residual, weight, bias, eps, return_residual)
    return (y, r) if return_residual else y


class FusedLayerNorm(torch.nn.Module):
    _fastbio_fused = True

    def __init__(self, ln: torch.nn.LayerNorm):
        super().__init__()
        self.weight = ln.weight
        self.bias = ln.bias if ln.bias is not None else torch.nn.Parameter(torch.zeros_like(ln.weight))
        self.eps = ln.eps

    def forward(self, x, residual=None):
        if residual is None:
            return fused_layernorm(x, self.weight, self.bias, self.eps)
        return fused_add_layernorm(x, residual, self.weight, self.bias, self.eps)
