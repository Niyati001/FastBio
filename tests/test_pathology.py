import pytest
import torch
import torch.nn as nn

import fastbio
from fastbio.kernels.pathology import TumorRegionEncoder, FusedGatedMIL, macenko_normalize
from tests.conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]
timm = pytest.importorskip("timm")


@pytest.mark.parametrize("arch", ["vit_small_patch16_224", "vit_base_patch16_224", "vit_large_patch16_224"])
def test_tumor_region_encoder(dev, arch):
    vit = timm.create_model(arch, pretrained=False, num_classes=0).to(dev, torch.float16).eval()
    x = torch.rand(4, 3, 224, 224, device=dev, dtype=torch.float16)
    with torch.no_grad():
        ref = vit(x)
        out = TumorRegionEncoder(vit)(x)
    cos = torch.nn.functional.cosine_similarity(ref.float(), out.float(), dim=-1)
    assert cos.min() > 0.999


def test_accelerate_swaps_vit(dev):
    vit = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=2).to(dev, torch.float16).eval()
    x = torch.rand(2, 3, 224, 224, device=dev, dtype=torch.float16)
    acc = fastbio.accelerate(vit, [x])
    assert "tumor_region" in acc.fastbio_report.kernels_used
    torch.testing.assert_close(acc(x), vit(x), atol=5e-2, rtol=5e-2)


def test_macenko_shapes(dev):
    img = torch.randint(30, 230, (2, 512, 512, 3), device=dev, dtype=torch.uint8)
    out = macenko_normalize(img)
    assert out.shape == img.shape and out.dtype == torch.uint8


class Attn_Net_Gated(nn.Module):
    def __init__(self, L=1024, D=256):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(L, D), nn.Tanh())
        self.attention_b = nn.Sequential(nn.Linear(L, D), nn.Sigmoid())
        self.attention_c = nn.Linear(D, 1)
        self.classifier = nn.Linear(L, 2)

    def forward(self, h):
        a = self.attention_c(self.attention_a(h) * self.attention_b(h))
        w = torch.softmax(a.squeeze(-1), 0)
        return self.classifier((w[:, None] * h).sum(0))


def test_gated_mil(dev):
    m = Attn_Net_Gated().to(dev).eval()
    bag = torch.randn(5000, 1024, device=dev)
    with torch.no_grad():
        torch.testing.assert_close(FusedGatedMIL(m)(bag), m(bag), atol=1e-3, rtol=1e-3)
