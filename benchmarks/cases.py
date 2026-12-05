import random

import torch
import torch.nn as nn

import fastbio
from fastbio.kernels.protein.triangle_update import FusedTriangleMultiplication

DEV = "cuda"
DT = torch.float16


class VitalsModel(nn.Module):
    def __init__(self, features=12, hidden=128, layers=2):
        super().__init__()
        self.input_norm = nn.LayerNorm(features)
        self.rnn = nn.GRU(features, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.rnn(self.input_norm(x))
        return torch.sigmoid(self.head(h[-1])).squeeze(-1)


class TriangleMultiplicationOutgoing(nn.Module):
    def __init__(self, cz=128, ch=128):
        super().__init__()
        self.layer_norm_in = nn.LayerNorm(cz)
        self.layer_norm_out = nn.LayerNorm(ch)
        self.linear_a_p, self.linear_a_g = nn.Linear(cz, ch), nn.Linear(cz, ch)
        self.linear_b_p, self.linear_b_g = nn.Linear(cz, ch), nn.Linear(cz, ch)
        self.linear_z, self.linear_g = nn.Linear(ch, cz), nn.Linear(cz, cz)

    def forward(self, z, mask=None):
        z_in = self.layer_norm_in(z)
        m = mask.unsqueeze(-1) if mask is not None else 1.0
        a = torch.sigmoid(self.linear_a_g(z_in)) * self.linear_a_p(z_in) * m
        b = torch.sigmoid(self.linear_b_g(z_in)) * self.linear_b_p(z_in) * m
        x = torch.einsum("bikc,bjkc->bijc", a, b)
        return torch.sigmoid(self.linear_g(z_in)) * self.linear_z(self.layer_norm_out(x))


def case_attention():
    q, k, v = (torch.randn(8, 16, 1024, 64, device=DEV, dtype=DT) for _ in range(3))
    ref = lambda: torch.softmax(q @ k.transpose(-1, -2) / 8.0, -1) @ v
    fast = lambda: fastbio.ops.attention(q, k, v)
    return ref, fast


def case_tumor_region():
    import timm
    vit = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0).to(DEV, DT).eval()
    x = torch.randn(64, 3, 224, 224, device=DEV, dtype=DT)
    acc = fastbio.accelerate(vit, [x])
    return (lambda: vit(x)), (lambda: acc(x))


def case_vitals():
    m = VitalsModel().to(DEV, DT).eval()
    x = torch.randn(64, 288, 12, device=DEV, dtype=DT)
    acc = fastbio.accelerate(m, [x])
    return (lambda: m(x)), (lambda: acc(x))


def case_triangle():
    m = TriangleMultiplicationOutgoing().to(DEV, DT).eval()
    z = torch.randn(1, 384, 384, 128, device=DEV, dtype=DT)
    f = FusedTriangleMultiplication(m)
    return (lambda: m(z)), (lambda: f(z))


def case_stain():
    img = torch.randint(0, 255, (16, 1024, 1024, 3), device=DEV, dtype=torch.uint8)

    def ref():
        out = []
        for im in img:
            od = -torch.log((im.float().view(-1, 3) + 1) / 240)
            od = od[(od > 0.15).all(1)]
            _, vec = torch.linalg.eigh(torch.cov(od.T))
            out.append(vec)
        return out

    return ref, (lambda: fastbio.ops.macenko_normalize(img))


def case_assembly():
    genome = "".join(random.choice("ACGT") for _ in range(200_000))
    reads = [genome[i : i + 150] for i in range(0, len(genome) - 150, 20)]
    return None, (lambda: fastbio.kernels.genomics.assemble(reads, k=31, min_count=1))


CASES = {
    "attention": case_attention,
    "tumor_region": case_tumor_region,
    "vitals_deterioration": case_vitals,
    "triangle_update": case_triangle,
    "stain_normalization": case_stain,
    "assembly_graph": case_assembly,
}
