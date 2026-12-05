import torch

import fastbio

model = torch.load("checkpoints/icu_deterioration.pt", weights_only=False).cuda().half().eval()
ward = torch.load("data/ward_3B.pt").cuda().half()

fast = fastbio.accelerate(model, [ward])
print(fast.fastbio_report)

with torch.no_grad():
    risk = fast(ward)
for bed, r in enumerate(risk.tolist(), 1):
    if r > 0.5:
        print(f"bed {bed:02d}  risk={r:.2f}  ALERT")
