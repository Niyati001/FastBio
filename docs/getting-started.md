# 🚀 Getting started

From zero to an accelerated model in five minutes.


---

## 1 · Install

You need **Python 3.9+** and a PyTorch build for your GPU ([pytorch.org](https://pytorch.org/get-started/locally/)).

```bash
git clone https://github.com/DevManpreet5/FastBio.git
cd FastBio
```

Pick your hardware:

=== "NVIDIA"

    ```bash
    pip install -e .
    ```
    A4000 · A100 · L40S · H100. To build for one GPU only: `FASTBIO_CUDA_ARCH=86 pip install -e .`

=== "AMD"

    ```bash
    FASTBIO_ROCM_ARCH=gfx942 pip install -e .
    ```
    `gfx942` for MI300X, `gfx90a` for MI250X.

=== "No native build"

    ```bash
    FASTBIO_NO_EXT=1 pip install -e .
    ```
    Skips the CUDA/HIP genomics kernels. Everything else works.

!!! tip

    Most catalog models come from Hugging Face or timm. Add them with `pip install -e ".[hf]"`.

## 2 · Check it sees your GPU

```bash
fastbio info
```

```
fastbio 1.0.0
device   NVIDIA RTX A4000 (cuda, sm_86, 48 CUs)
memory   16.0 GB
native   yes
kernels  11 registered
```

## 3 · Accelerate a model

Any model you already have:

```python
import torch, fastbio

model = model.cuda().half().eval()
x = torch.randn(8, 3, 224, 224, device="cuda", dtype=torch.float16)

fast = fastbio.accelerate(model, example_inputs=[x])
print(fast.fastbio_report)

with torch.no_grad():
    y = fast(x)          # use it exactly like the original
```

Or one from the catalog, already accelerated:

```python
esm = fastbio.models.load("facebook/esm2_t33_650M_UR50D")
```

!!! note

    Always pass `example_inputs`. FastBio uses them to check every swapped part gives the same answer as PyTorch. Without them nothing is verified.

## 4 · Try the examples

```bash
python examples/tumor_region.py       # pathology ViT
python examples/icu_ward.py           # ICU early warning
python examples/assemble_isolate.py   # genome assembly + AMR search
python examples/esm2_embeddings.py    # protein embeddings
```

<sub>Examples read weights from `checkpoints/` and inputs from `data/`.</sub>

## Troubleshooting

<details markdown>
<summary><b>Native extension fails to build</b></summary>

Check that `nvcc --version` (or `hipcc --version`) matches the CUDA/ROCm version of your PyTorch. To build for just your GPU: `FASTBIO_CUDA_ARCH=86 pip install -e .`. Or skip it with `FASTBIO_NO_EXT=1`.
</details>

<details markdown>
<summary><b><code>fastbio info</code> shows no GPU</b></summary>

You have the CPU build of PyTorch. Reinstall the CUDA or ROCm wheel from pytorch.org.
</details>

<details markdown>
<summary><b>First run is slow</b></summary>

Triton compiles and autotunes each kernel once. Results are cached in `~/.cache/fastbio` (`FASTBIO_CACHE` to change). `FASTBIO_AUTOTUNE=0` skips tuning.
</details>

