import pytest
import torch
import torch.nn as nn

import fastbio
from fastbio.kernels.clinical import FusedRecurrent
from tests.conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize("cell", [nn.GRU, nn.LSTM])
@pytest.mark.parametrize("hidden,layers", [(64, 1), (128, 2), (256, 1)])
def test_fused_recurrent(dev, cell, hidden, layers):
    rnn = cell(12, hidden, layers, batch_first=True).to(dev, torch.float16).eval()
    x = torch.randn(64, 96, 12, device=dev, dtype=torch.float16)
    with torch.no_grad():
        ref_out, ref_h = rnn(x)
        out, h = FusedRecurrent(rnn)(x)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


class ICUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(12)
        self.rnn = nn.GRU(12, 128, 2, batch_first=True)
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        _, h = self.rnn(self.input_norm(x))
        return torch.sigmoid(self.head(h[-1])).squeeze(-1)


def test_vitals_model(dev):
    m = ICUModel().to(dev, torch.float16).eval()
    ward = torch.randn(64, 288, 12, device=dev, dtype=torch.float16)
    acc = fastbio.accelerate(m, [ward])
    assert "vitals_deterioration" in acc.fastbio_report.kernels_used
    with torch.no_grad():
        torch.testing.assert_close(acc(ward), m(ward), atol=1e-2, rtol=1e-2)
