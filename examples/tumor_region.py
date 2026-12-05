import sys

import numpy as np
import timm
import torch
from PIL import Image

from fastbio.kernels.pathology import TumorRegionDetector, detect_regions

slide = sys.argv[1] if len(sys.argv) > 1 else "tissue_004.png"
img = torch.from_numpy(np.array(Image.open(slide).convert("RGB"))).permute(2, 0, 1).cuda()

uni = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
uni = uni.cuda().half().eval()
head = torch.load("checkpoints/uni_tumor_head.pt")

det = TumorRegionDetector(uni, head["weight"], head["bias"], threshold=0.5)
probs, flags = detect_regions(img, det, tile=224)
print(f"{slide}: {int(flags.sum())} / {flags.numel()} regions flagged")
