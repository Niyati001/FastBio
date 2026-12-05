from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl

from fastbio.registry import register_kernel
from fastbio.kernels.common.linear import linear_bias_act, ACT_NONE

CELL_GRU, CELL_LSTM = 0, 1


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _tanh(x):
    return 2.0 * _sigmoid(2.0 * x) - 1.0


@triton.jit
def _recurrent_kernel(
    Gx, Whh, Bhh, H0, C0, Out, Hn, Cn, Lengths,
    B, T, Hd,
    sgb, sgt, sob, sot,
    CELL: tl.constexpr,
    HP: tl.constexpr,
    BLOCK_B: tl.constexpr,
    STORE_SEQ: tl.constexpr,
    HAS_LEN: tl.constexpr,
    HAS_H0: tl.constexpr,
):
    pid = tl.program_id(0)
    rb = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    hk = tl.arange(0, HP)
    bm = rb < B
    hm = hk < Hd
    m2 = bm[:, None] & hm[None, :]
    wmask = hm[:, None] & hm[None, :]

    w0 = tl.load(Whh + (0 * Hd + hk[None, :]) * Hd + hk[:, None], mask=wmask, other=0.0)
    w1 = tl.load(Whh + (1 * Hd + hk[None, :]) * Hd + hk[:, None], mask=wmask, other=0.0)
    w2 = tl.load(Whh + (2 * Hd + hk[None, :]) * Hd + hk[:, None], mask=wmask, other=0.0)
    b0 = tl.load(Bhh + 0 * Hd + hk, mask=hm, other=0.0).to(tl.float32)
    b1 = tl.load(Bhh + 1 * Hd + hk, mask=hm, other=0.0).to(tl.float32)
    b2 = tl.load(Bhh + 2 * Hd + hk, mask=hm, other=0.0).to(tl.float32)
    if CELL == 1:
        w3 = tl.load(Whh + (3 * Hd + hk[None, :]) * Hd + hk[:, None], mask=wmask, other=0.0)
        b3 = tl.load(Bhh + 3 * Hd + hk, mask=hm, other=0.0).to(tl.float32)

    if HAS_H0:
        h = tl.load(H0 + rb[:, None] * Hd + hk[None, :], mask=m2, other=0.0).to(tl.float32)
        c = tl.load(C0 + rb[:, None] * Hd + hk[None, :], mask=m2, other=0.0).to(tl.float32)
    else:
        h = tl.zeros((BLOCK_B, HP), dtype=tl.float32)
        c = tl.zeros((BLOCK_B, HP), dtype=tl.float32)

    if HAS_LEN:
        lens = tl.load(Lengths + rb, mask=bm, other=0)

    for t in range(0, T):
        gx = Gx + rb[:, None] * sgb + t * sgt + hk[None, :]
        x0 = tl.load(gx + 0 * Hd, mask=m2, other=0.0).to(tl.float32)
        x1 = tl.load(gx + 1 * Hd, mask=m2, other=0.0).to(tl.float32)
        x2 = tl.load(gx + 2 * Hd, mask=m2, other=0.0).to(tl.float32)
        hh = h.to(w0.dtype)
        g0 = tl.dot(hh, w0) + b0[None, :]
        g1 = tl.dot(hh, w1) + b1[None, :]
        g2 = tl.dot(hh, w2) + b2[None, :]
        if CELL == 0:
            r = _sigmoid(x0 + g0)
            z = _sigmoid(x1 + g1)
            n = _tanh(x2 + r * g2)
            h_new = (1.0 - z) * n + z * h
            c_new = c
        else:
            x3 = tl.load(gx + 3 * Hd, mask=m2, other=0.0).to(tl.float32)
            g3 = tl.dot(hh, w3) + b3[None, :]
            i = _sigmoid(x0 + g0)
            f = _sigmoid(x1 + g1)
            gg = _tanh(x2 + g2)
            o = _sigmoid(x3 + g3)
            c_new = f * c + i * gg
            h_new = o * _tanh(c_new)
        if HAS_LEN:
            alive = (t < lens)[:, None]
            h = tl.where(alive, h_new, h)
            c = tl.where(alive, c_new, c)
            h_out = tl.where(alive, h_new, 0.0)
        else:
            h = h_new
            c = c_new
            h_out = h_new
        if STORE_SEQ:
            tl.store(Out + rb[:, None] * sob + t * sot + hk[None, :], h_out.to(Out.dtype.element_ty), mask=m2)

    tl.store(Hn + rb[:, None] * Hd + hk[None, :], h.to(Hn.dtype.element_ty), mask=m2)
    if CELL == 1:
        tl.store(Cn + rb[:, None] * Hd + hk[None, :], c.to(Cn.dtype.element_ty), mask=m2)


def recurrent_layer(
    x: torch.Tensor,
    w_ih: torch.Tensor, b_ih: Optional[torch.Tensor],
    w_hh: torch.Tensor, b_hh: Optional[torch.Tensor],
    cell: int,
    h0: Optional[torch.Tensor] = None,
    c0: Optional[torch.Tensor] = None,
    lengths: Optional[torch.Tensor] = None,
    store_seq: bool = True,
):
    Bsz, T, _ = x.shape
    Hd = w_hh.shape[1]
    gx = linear_bias_act(x, w_ih, b_ih, ACT_NONE).contiguous()
    out = torch.empty((Bsz, T, Hd), device=x.device, dtype=x.dtype) if store_seq else gx
    hn = torch.empty((Bsz, Hd), device=x.device, dtype=x.dtype)
    cn = torch.empty_like(hn) if cell == CELL_LSTM else hn
    bhh = b_hh if b_hh is not None else torch.zeros(w_hh.shape[0], device=x.device, dtype=x.dtype)
    HP = max(16, triton.next_power_of_2(Hd))
    BLOCK_B = 16 if HP >= 128 else 32
    _recurrent_kernel[(triton.cdiv(Bsz, BLOCK_B),)](
        gx, w_hh.contiguous(), bhh,
        h0 if h0 is not None else hn, c0 if c0 is not None else hn,
        out, hn, cn,
        lengths if lengths is not None else hn,
        Bsz, T, Hd,
        gx.stride(0), gx.stride(1), out.stride(0), out.stride(1),
        CELL=cell, HP=HP, BLOCK_B=BLOCK_B,
        STORE_SEQ=store_seq, HAS_LEN=lengths is not None, HAS_H0=h0 is not None,
        num_warps=4 if HP <= 64 else 8,
    )
    return out, hn, (cn if cell == CELL_LSTM else None)


class FusedRecurrent(nn.Module):
    _fastbio_fused = True

    def __init__(self, rnn: nn.RNNBase):
        super().__init__()
        self.cell = CELL_LSTM if isinstance(rnn, nn.LSTM) else CELL_GRU
        self.num_layers = rnn.num_layers
        self.batch_first = rnn.batch_first
        self.hidden_size = rnn.hidden_size
        self.rnn = rnn

    def _w(self, l: int):
        r = self.rnn
        return (
            getattr(r, f"weight_ih_l{l}"),
            getattr(r, f"bias_ih_l{l}", None),
            getattr(r, f"weight_hh_l{l}"),
            getattr(r, f"bias_hh_l{l}", None),
        )

    def forward(self, x: torch.Tensor, hx=None, lengths: Optional[torch.Tensor] = None):
        if not self.batch_first:
            x = x.transpose(0, 1)
        h0s, c0s = None, None
        if hx is not None:
            h0s, c0s = (hx if self.cell == CELL_LSTM else (hx, None))
        hs, cs = [], []
        for l in range(self.num_layers):
            wi, bi, wh, bh = self._w(l)
            h0 = h0s[l] if h0s is not None else None
            c0 = c0s[l] if c0s is not None else None
            x, hn, cn = recurrent_layer(x, wi, bi, wh, bh, self.cell, h0, c0, lengths, store_seq=True)
            hs.append(hn)
            cs.append(cn)
        out = x if self.batch_first else x.transpose(0, 1)
        h = torch.stack(hs)
        if self.cell == CELL_LSTM:
            return out, (h, torch.stack(cs))
        return out, h


class VitalsDeteriorationModel(nn.Module):
    _fastbio_fused = True

    def __init__(self, m: nn.Module):
        super().__init__()
        self.encoder = FusedRecurrent(m.rnn if hasattr(m, "rnn") else m.encoder)
        self.input_norm = getattr(m, "input_norm", None)
        self.head = m.head if hasattr(m, "head") else m.classifier

    @torch.no_grad()
    def forward(self, vitals: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.input_norm is not None:
            vitals = self.input_norm(vitals)
        _, h = self.encoder(vitals, lengths=lengths)
        h = h[0] if isinstance(h, tuple) else h
        return torch.sigmoid(self.head(h[-1])).squeeze(-1)


def vitals_encoder_forward(model: VitalsDeteriorationModel, ward: torch.Tensor, lengths=None) -> torch.Tensor:
    return model(ward, lengths)


def _is_fusable_rnn(m: nn.Module) -> bool:
    if not isinstance(m, (nn.GRU, nn.LSTM)) or m.bidirectional or m.hidden_size > 256:
        return False
    return not isinstance(m, nn.LSTM) or m.proj_size == 0


def _is_vitals_model(m: nn.Module) -> bool:
    enc = getattr(m, "rnn", None) or getattr(m, "encoder", None)
    head = getattr(m, "head", None) or getattr(m, "classifier", None)
    return isinstance(enc, (nn.GRU, nn.LSTM)) and _is_fusable_rnn(enc) and isinstance(head, (nn.Linear, nn.Sequential))


@register_kernel(
    name="vitals_deterioration",
    area="clinical",
    title="Vitals Deterioration Prediction Kernel",
    match=_is_vitals_model,
    priority=100,
)
def build_model(m: nn.Module) -> nn.Module:
    return VitalsDeteriorationModel(m)


@register_kernel(
    name="fused_recurrent",
    area="common",
    title="Fused Recurrent Encoder",
    match=_is_fusable_rnn,
    targets=(nn.GRU, nn.LSTM),
    priority=10,
)
def build_rnn(m: nn.Module) -> nn.Module:
    return FusedRecurrent(m)
