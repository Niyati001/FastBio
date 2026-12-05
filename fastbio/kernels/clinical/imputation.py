from typing import Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel
from fastbio.kernels.clinical.vitals import recurrent_layer, CELL_GRU


@triton.jit
def _grud_decay_kernel(
    X, Mask, Ts, Mean, Wx, Bx, Wh, Bh,
    Xhat, Delta, GammaH,
    B, T, F,
    sxb, sxt, stb,
    BLOCK_F: tl.constexpr,
):
    b = tl.program_id(0)
    pf = tl.program_id(1)
    f = pf * BLOCK_F + tl.arange(0, BLOCK_F)
    fm = f < F

    mean = tl.load(Mean + f, mask=fm, other=0.0).to(tl.float32)
    wx = tl.load(Wx + f, mask=fm, other=0.0).to(tl.float32)
    bx = tl.load(Bx + f, mask=fm, other=0.0).to(tl.float32)
    wh = tl.load(Wh + f, mask=fm, other=0.0).to(tl.float32)
    bh = tl.load(Bh + f, mask=fm, other=0.0).to(tl.float32)

    last = mean
    delta = tl.zeros((BLOCK_F,), dtype=tl.float32)
    t_prev = tl.load(Ts + b * stb).to(tl.float32)
    for t in range(0, T):
        off = b * sxb + t * sxt + f
        x = tl.load(X + off, mask=fm, other=0.0).to(tl.float32)
        m = tl.load(Mask + off, mask=fm, other=0).to(tl.float32)
        ts = tl.load(Ts + b * stb + t).to(tl.float32)
        if t > 0:
            delta = (ts - t_prev) + (1.0 - m) * delta
        gx = tl.exp(-tl.maximum(wx * delta + bx, 0.0))
        gh = tl.exp(-tl.maximum(wh * delta + bh, 0.0))
        x_hat = m * x + (1.0 - m) * (gx * last + (1.0 - gx) * mean)
        last = tl.where(m > 0, x, last)
        t_prev = ts
        tl.store(Xhat + off, x_hat.to(Xhat.dtype.element_ty), mask=fm)
        tl.store(Delta + off, delta.to(Delta.dtype.element_ty), mask=fm)
        tl.store(GammaH + off, gh.to(GammaH.dtype.element_ty), mask=fm)


def grud_impute(
    x: torch.Tensor,
    mask: torch.Tensor,
    timestamps: torch.Tensor,
    mean: torch.Tensor,
    w_x: torch.Tensor, b_x: torch.Tensor,
    w_h: torch.Tensor, b_h: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    mask = mask.contiguous()
    ts = timestamps.contiguous().float()
    Bsz, T, F = x.shape
    xhat = torch.empty_like(x)
    delta = torch.empty_like(x)
    gamma_h = torch.empty_like(x)
    BLOCK_F = min(128, triton.next_power_of_2(F))
    _grud_decay_kernel[(Bsz, triton.cdiv(F, BLOCK_F))](
        x, mask, ts, mean, w_x, b_x, w_h, b_h,
        xhat, delta, gamma_h,
        Bsz, T, F,
        x.stride(0), x.stride(1), ts.stride(0),
        BLOCK_F=BLOCK_F,
    )
    return xhat, delta, gamma_h


class FusedGRUD(nn.Module):
    _fastbio_fused = True

    def __init__(self, m: nn.Module):
        super().__init__()
        self.register_buffer("x_mean", m.x_mean.detach().flatten().float())
        self.w_x = m.gamma_x.weight.detach().diagonal().contiguous() if m.gamma_x.weight.dim() == 2 else m.gamma_x.weight
        self.b_x = m.gamma_x.bias
        self.w_h_full = m.gamma_h
        self.cell = m.rnn_cell if hasattr(m, "rnn_cell") else m.gru
        self.head = getattr(m, "head", None) or getattr(m, "classifier", None)
        self.hidden = self.cell.hidden_size
        F = self.x_mean.numel()
        self.register_buffer("_zeros_f", torch.zeros(F))

    def _weights(self):
        c = self.cell
        if isinstance(c, nn.GRU):
            return c.weight_ih_l0, c.bias_ih_l0, c.weight_hh_l0, c.bias_hh_l0
        return c.weight_ih, c.bias_ih, c.weight_hh, c.bias_hh

    @torch.no_grad()
    def forward(self, x: torch.Tensor, mask: torch.Tensor, timestamps: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        xhat, delta, _ = grud_impute(
            x, mask, timestamps, self.x_mean, self.w_x, self.b_x, self._zeros_f, self._zeros_f
        )
        feats = torch.cat([xhat, mask.to(xhat.dtype), delta], dim=-1)
        decay_h = torch.exp(-torch.relu(self.w_h_full(delta)))
        wi, bi, wh, bh = self._weights()
        seq, hn, _ = recurrent_layer(feats, wi, bi, wh, bh, CELL_GRU, lengths=lengths, store_seq=False)
        h = hn * decay_h[:, -1]
        out = self.head(h) if self.head is not None else h
        return torch.sigmoid(out).squeeze(-1)


def _is_grud(m: nn.Module) -> bool:
    return (
        type(m).__name__.replace("_", "").lower() in ("grud", "grudmodel", "grudclassifier")
        and hasattr(m, "gamma_x")
        and hasattr(m, "gamma_h")
        and hasattr(m, "x_mean")
    )


@register_kernel(
    name="vitals_imputation",
    area="clinical",
    title="Irregular Vitals Imputation Kernel",
    match=_is_grud,
    priority=95,
)
def build(m: nn.Module) -> nn.Module:
    return FusedGRUD(m)
