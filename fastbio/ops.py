from typing import Optional

import torch

from fastbio.kernels.common.attention import flash_attention
from fastbio.kernels.common.norms import fused_layernorm, fused_add_layernorm
from fastbio.kernels.common.linear import linear_gelu as _linear_gelu
from fastbio.kernels.pathology.stain_norm import macenko_normalize
from fastbio.kernels.pathology.mil_pool import gated_attention_pool
from fastbio.kernels.clinical.vitals import vitals_encoder_forward
from fastbio.kernels.clinical.imputation import grud_impute
from fastbio.kernels.genomics.assembly_graph import build_debruijn, count_kmers
from fastbio.kernels.genomics.alignment import banded_smith_waterman
from fastbio.kernels.genomics.resistance_scan import minhash_sketch, resistance_scan
from fastbio.kernels.protein.plm_attention import rotary_attention
from fastbio.kernels.protein.triangle_update import triangle_multiplication


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float] = None,
    causal: bool = False,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return flash_attention(q, k, v, scale=scale, causal=causal, key_padding_mask=mask)


def layernorm(x, weight, bias, eps: float = 1e-5):
    return fused_layernorm(x, weight, bias, eps)


def add_layernorm(x, residual, weight, bias, eps: float = 1e-5):
    return fused_add_layernorm(x, residual, weight, bias, eps)


def linear_gelu(x, weight, bias=None):
    return _linear_gelu(x, weight, bias)


__all__ = [
    "attention",
    "layernorm",
    "add_layernorm",
    "linear_gelu",
    "macenko_normalize",
    "gated_attention_pool",
    "vitals_encoder_forward",
    "grud_impute",
    "build_debruijn",
    "count_kmers",
    "banded_smith_waterman",
    "minhash_sketch",
    "resistance_scan",
    "rotary_attention",
    "triangle_multiplication",
]
