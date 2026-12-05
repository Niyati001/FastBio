import pytest
import torch
import torch.nn.functional as F

from fastbio import ops
from tests.conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize("B,H,N,D", [(2, 4, 128, 64), (1, 8, 1000, 64), (3, 2, 257, 32), (1, 4, 64, 80)])
@pytest.mark.parametrize("causal", [False, True])
def test_attention(dev, B, H, N, D, causal):
    q, k, v = (torch.randn(B, H, N, D, device=dev, dtype=torch.float16) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out = ops.attention(q, k, v, causal=causal)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_attention_padding(dev):
    q, k, v = (torch.randn(2, 4, 200, 64, device=dev, dtype=torch.float16) for _ in range(3))
    keep = torch.ones(2, 200, dtype=torch.bool, device=dev)
    keep[1, 150:] = False
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
    out = ops.attention(q, k, v, mask=keep)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("shape", [(4, 197, 1024), (8, 768), (2, 64, 64, 128)])
def test_layernorm(dev, shape):
    x = torch.randn(*shape, device=dev, dtype=torch.float16)
    w = torch.randn(shape[-1], device=dev, dtype=torch.float16)
    b = torch.randn(shape[-1], device=dev, dtype=torch.float16)
    r = torch.randn_like(x)
    torch.testing.assert_close(ops.layernorm(x, w, b), F.layer_norm(x, shape[-1:], w, b), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(ops.add_layernorm(x, r, w, b), F.layer_norm(x + r, shape[-1:], w, b), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("M,K,N", [(197, 1024, 4096), (64, 128, 384), (1000, 96, 33)])
def test_linear_gelu(dev, M, K, N):
    x = torch.randn(M, K, device=dev, dtype=torch.float16)
    lin = torch.nn.Linear(K, N).to(dev, torch.float16)
    torch.testing.assert_close(ops.linear_gelu(x, lin.weight, lin.bias), F.gelu(lin(x)), atol=3e-2, rtol=3e-2)
