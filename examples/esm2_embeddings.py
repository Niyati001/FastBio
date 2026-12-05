import torch
from transformers import AutoTokenizer

import fastbio
import fastbio.models

tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
model = fastbio.models.load("facebook/esm2_t33_650M_UR50D", accelerate=False).cuda().half().eval()

seqs = ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQ"] * 32
batch = tok(seqs, return_tensors="pt", padding=True).to("cuda")
fast = fastbio.accelerate(model, [batch["input_ids"]], {"attention_mask": batch["attention_mask"]})
print(fast.fastbio_report)

with torch.no_grad():
    emb = fast(**batch).last_hidden_state.mean(1)
print(emb.shape)
