---
title: FastBio
hide:
  - navigation
  - toc
---

<div class="fb-hero" markdown>
<div class="fb-hero-text" markdown>
<div class="fb-eyebrow">GPU kernel library · biomedical AI</div>

# FastBio

<div class="fb-tag">Fused GPU kernels for biomedical AI, <em>on NVIDIA and AMD.</em></div>

<div class="fb-chip">model = <b>fastbio.accelerate</b>(model)</div>

[Get started](getting-started.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/DevManpreet5/FastBio){ .md-button }
</div>
<div class="fb-lanes">
  <div class="fb-lane-head"><span style="color:var(--fb-pink)">PyTorch</span><small>81,792 tiny kernel launches</small></div>
  <div class="fb-ticks"></div>
  <div class="fb-lane-head"><span class="fb-purple">FastBio</span><small>6 fused kernels · same output</small></div>
  <div class="fb-blocks"><i style="flex:150"></i><i style="flex:96;opacity:.9"></i><i style="flex:80;opacity:.8"></i><i style="flex:62;opacity:.7"></i><i style="flex:48;opacity:.6"></i><i style="flex:34;opacity:.5"></i></div>
</div>
</div>

<div class="fb-stats">
  <div><b>10</b>fused kernels</div>
  <div><b>12</b>supported models</div>
  <div><b>4</b>GPUs · 2 vendors</div>
  <div><b>5.6×</b>geomean speedup</div>
  <div><b>44.6×</b>best (ICU, MI300X)</div>
</div>

![Live run](assets/demo.gif)
<p class="fb-caption">Tumor detection on an RTX A4000. PyTorch finishes 1 slide while FastBio finishes 5, and every flagged patch is identical.</p>

## Same model, same answers, less time

Biomedical models ship as reference PyTorch code, which spends most of its time launching thousands of tiny GPU kernels. The fast kernels that exist were written for LLMs, mostly on NVIDIA. FastBio swaps in fused kernels built for **pathology, ICU, genomics and protein** models, checks the outputs still match, and runs the same code on NVIDIA and AMD.

```python
import fastbio

model = fastbio.accelerate(model, example_inputs=[x])
print(model.fastbio_report)
```

```
FastBio: 1 module swaps, 0 graph rewrites
  [ok] encoder        VisionTransformer  ->  tumor_region   err=1.2e-03
  done in 1.84s
```

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg } **One line**

    ---

    No retraining, no export, no new weights. Pass your model, get a faster one back.

-   :material-check-decagram:{ .lg } **Verified**

    ---

    Every swapped part is checked against PyTorch. Anything that doesn't match falls back.

-   :material-chip:{ .lg } **NVIDIA and AMD**

    ---

    Written once in Triton. Runs on A4000, A100, H100 and MI300X with no changes.

-   :material-dna:{ .lg } **Built for biomedicine**

    ---

    ViT pathology encoders, ICU GRUs, genome assembly, protein language models.

</div>

## Results

![Twelve models](assets/models.png)

![Four GPUs](assets/gpus.png)

[See every benchmark →](results.md){ .md-button }

## Where to next

<div class="grid cards" markdown>

-   :material-rocket-launch: **[Getting started](getting-started.md)**

    Install and accelerate your first model in five minutes.

-   :material-toolbox: **[Usage](usage.md)**

    Every option, direct kernels, the CLI, your own kernels.

-   :material-cog: **[How it works](how-it-works.md)**

    Fusion, the registry, verification and fallback.

-   :material-monitor: **[Demo app](demo-app.md)**

    PyTorch and FastBio side by side, plus a cost calculator.

</div>

---

<div align="center" markdown>
**Manpreet Singh · Aditi Sikarwar · Niyati Gupta**<br>
Mentored by Dr. Prashant S. Rana and Dr. Shabnam Bawa<br>
<small>Capstone CPG 2026-135 · Computer Science and Engineering Department · Thapar Institute of Engineering and Technology, Patiala · [Report (PDF)](report/FastBio_Capstone_Report.pdf)</small>
</div>
