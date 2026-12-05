import torch.nn as nn

import fastbio
from fastbio.registry import registry


def test_ten_application_kernels():
    areas = {}
    for s in registry:
        if s.area != "common":
            areas.setdefault(s.area, []).append(s.name)
    assert sum(len(v) for v in areas.values()) == 10
    assert set(areas) == {"pathology", "clinical", "genomics", "protein"}


def test_unknown_model_untouched():
    m = nn.Sequential(nn.Conv1d(4, 8, 3), nn.ReLU())
    acc = fastbio.accelerate(m, verify=False, graph_passes=False)
    assert acc.fastbio_report.swaps == []
