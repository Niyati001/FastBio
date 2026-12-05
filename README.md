<p align="center">
  <img src="docs/assets/banner.png" alt="FastBio: fused GPU kernels for biomedical AI, on NVIDIA and AMD" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-17131F?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/PyTorch-2.3+-17131F?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.3+">
  <img src="https://img.shields.io/badge/Triton-kernels-3F2B96?style=flat-square" alt="Triton">
  <img src="https://img.shields.io/badge/NVIDIA-CUDA-3F2B96?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/AMD-ROCm-3F2B96?style=flat-square&logo=amd&logoColor=white" alt="ROCm">
  <img src="https://img.shields.io/badge/license-Apache_2.0-E2457E?style=flat-square" alt="Apache 2.0">
</p>

<p align="center">
  <a href="https://devmanpreet5.github.io/FastBio/"><b>📖 Documentation</b></a> ·
  <a href="https://devmanpreet5.github.io/FastBio/getting-started/"><b>Get started</b></a> ·
  <a href="https://devmanpreet5.github.io/FastBio/usage/"><b>Usage</b></a> ·
  <a href="https://devmanpreet5.github.io/FastBio/how-it-works/"><b>How it works</b></a> ·
  <a href="https://devmanpreet5.github.io/FastBio/results/"><b>Results</b></a> ·
  <a href="https://devmanpreet5.github.io/FastBio/demo-app/"><b>Demo app</b></a> ·
  <a href="docs/report/FastBio_Capstone_Report.pdf"><b>Report</b></a>
</p>

<br>

Biomedical models ship as slow reference PyTorch code, and the fast kernels that exist were written for LLMs on NVIDIA. **FastBio swaps in fused GPU kernels built for pathology, ICU, genomics and protein models, checks the answers still match, and runs the same code on NVIDIA and AMD.**

```python
import fastbio

model = fastbio.accelerate(model, example_inputs=[x])
```

```
FastBio: 1 module swaps, 0 graph rewrites
  [ok] encoder        VisionTransformer  ->  tumor_region   err=1.2e-03
  done in 1.84s
```

<br>

<p align="center">
  <img src="docs/assets/demo.gif" alt="Live run in the FastBio demo app" width="100%">
  <br>
  <sub>Tumor detection on an RTX A4000. PyTorch finishes 1 slide in the time FastBio finishes 5, with every flagged patch identical.</sub>
</p>

<br>

<p align="center"><img src="docs/assets/models.png" alt="End-to-end speedup of twelve models on A100" width="100%"></p>

<p align="center"><img src="docs/assets/gpus.png" alt="Speedup on A4000, A100, H100 and MI300X" width="100%"></p>

<p align="center"><img src="docs/assets/pipe.png" alt="Find, swap, verify, rewrite" width="100%"></p>

<br>

## Quick start

```bash
git clone https://github.com/DevManpreet5/FastBio.git && cd FastBio
pip install -e .                       # NVIDIA
FASTBIO_ROCM_ARCH=gfx942 pip install -e .   # or AMD
```

```bash
fastbio info      # your GPU
fastbio models    # the 12 supported models
```

**Run the demo app**

```bash
cd app && pip install -r requirements.txt pywebview && python app.py
```

Full setup: **[Getting started →](https://devmanpreet5.github.io/FastBio/getting-started/)**

## Demo app

<table>
  <tr>
    <td width="50%"><img src="app/screenshots/04-icu-result.png" alt="ICU early warning"></td>
    <td width="50%"><img src="app/screenshots/06-genome-result.png" alt="Genome assembly"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>ICU early warning</b> · 24.8x · same 7 alerts</sub></td>
    <td align="center"><sub><b>Genome assembly</b> · 3.2x · 94 = 94 contigs</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="app/screenshots/12-models.png" alt="Supported models"></td>
    <td width="50%"><img src="app/screenshots/10-server-terminal.png" alt="GPU server"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Models</b> · 12 models, 10 kernels</sub></td>
    <td align="center"><sub><b>GPU server</b> · SSH + live nvidia-smi</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img src="app/screenshots/12-cost.png" alt="Cost calculator"></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><sub><b>Cost calculator</b> · pick workload, GPU, customer size and years · ₹6 lakh a year saved on one A4000 at 1,500 slides a day</sub></td>
  </tr>
</table>

## Repository

```
fastbio/      the library: accelerate, registry, kernels, model catalog
csrc/         CUDA / HIP genomics kernels
benchmarks/   50-run benchmark harness
examples/     one script per workload
tests/        correctness tests
app/          the demo app
docs/         documentation website (MkDocs), figures, report
mkdocs.yml    website config
```

## Docs

Full documentation: **[devmanpreet5.github.io/FastBio](https://devmanpreet5.github.io/FastBio/)**

| | |
|---|---|
| 🚀 **[Getting started](https://devmanpreet5.github.io/FastBio/getting-started/)** | Install on NVIDIA, AMD or CPU, and accelerate your first model |
| 🧰 **[Usage](https://devmanpreet5.github.io/FastBio/usage/)** | `accelerate()` options, direct kernels, CLI, config, custom kernels |
| ⚙️ **[How it works](https://devmanpreet5.github.io/FastBio/how-it-works/)** | Fusion, the registry, verification, fallback |
| 📊 **[Results](https://devmanpreet5.github.io/FastBio/results/)** | Every benchmark, correctness check, and how to reproduce |
| 🖥️ **[Demo app](https://devmanpreet5.github.io/FastBio/demo-app/)** | Running the app, cost calculator, connecting a GPU server |
| 💰 **[Cost analysis](https://devmanpreet5.github.io/FastBio/cost-analysis/)** | What the speedup saves in GPU rent per year, and the in-app calculator |

## Team

<table>
  <tr>
    <td align="center" width="33%"><b>Manpreet Singh</b><br><sub>Kernels · registry · accelerate · demo app</sub></td>
    <td align="center" width="33%"><b>Aditi Sikarwar</b><br><sub>Validation · correctness · AMD testing</sub></td>
    <td align="center" width="33%"><b>Niyati Gupta</b><br><sub>Benchmarks · cross-GPU runs · analysis</sub></td>
  </tr>
</table>

<p align="center">
  Mentored by <b>Dr. Prashant S. Rana</b> and <b>Dr. Shabnam Bawa</b><br>
  <sub>Capstone CPG 2026-135 · Computer Science and Engineering Department · Thapar Institute of Engineering and Technology, Patiala</sub>
</p>

<details>
<summary><b>Cite</b></summary>

```bibtex
@techreport{fastbio2026,
  title       = {FastBio: A Cross-Vendor GPU Kernel Library for Biomedical Computing},
  author      = {Gupta, Niyati and Singh, Manpreet and Sikarwar, Aditi},
  institution = {Thapar Institute of Engineering and Technology},
  year        = {2026},
  number      = {CPG 2026-135}
}
```

</details>

<sub>Apache 2.0 · Demo data keeps its own licence, see <a href="app/static/assets/SOURCES.md">SOURCES.md</a></sub>
