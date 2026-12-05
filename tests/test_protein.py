import pytest
import torch

from fastbio.kernels.protein import FusedTriangleMultiplication
from benchmarks.cases import TriangleMultiplicationOutgoing
from tests.conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize("n", [64, 128, 257])
def test_triangle_outgoing(dev, n):
    m = TriangleMultiplicationOutgoing(64, 64).to(dev, torch.float16).eval()
    z = torch.randn(1, n, n, 64, device=dev, dtype=torch.float16)
    mask = (torch.rand(1, n, n, device=dev) > 0.1).half()
    with torch.no_grad():
        torch.testing.assert_close(FusedTriangleMultiplication(m)(z, mask), m(z, mask), atol=5e-2, rtol=5e-2)


def test_esm_attention(dev):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.EsmConfig(vocab_size=33, hidden_size=320, num_hidden_layers=2, num_attention_heads=20,
                                 intermediate_size=1280, position_embedding_type="rotary", token_dropout=False)
    model = transformers.EsmModel(cfg).to(dev, torch.float16).eval()
    ids = torch.randint(4, 29, (2, 300), device=dev)
    import fastbio
    acc = fastbio.accelerate(model, [ids])
    assert "plm_attention" in acc.fastbio_report.kernels_used
    with torch.no_grad():
        a = model(ids).last_hidden_state
        b = acc(ids).last_hidden_state
    assert torch.nn.functional.cosine_similarity(a.float(), b.float(), -1).min() > 0.999
