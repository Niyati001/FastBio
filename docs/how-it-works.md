# ⚙️ How it works


---

## The problem in one picture

![PyTorch vs FastBio](assets/screens/01-tumor-result.png)

PyTorch runs a model as **thousands of tiny GPU kernels**, the pink stripes above. Each one reads its input from GPU memory, does a little work and writes the result back. For a ViT tile batch from UNI that is **81,792 launches**. The GPU spends most of its time waiting on memory and launch overhead, not computing.

FastBio replaces those runs of small kernels with **a few large fused ones**, the purple blocks. Data is loaded once, all the steps happen in fast on-chip memory, and the result is written once.

| Around one ViT block | PyTorch | FastBio |
|---|:---:|:---:|
| Operations | 8 | 8 |
| Kernel launches | 8 | 1 |
| Memory round trips | **16** | **2** |

## What one call does

![Find, swap, verify, rewrite](assets/pipe.png)

```mermaid
flowchart LR
    M[Your model] --> F[Find]
    F --> S[Swap]
    S --> V{Verify}
    V -- match --> R[Rewrite]
    V -- mismatch --> P[Keep PyTorch]
    P --> R
    R --> A[Accelerated model]
```

| Step | Code | What happens |
|---|---|---|
| **Find** | [`registry.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/registry.py) | Every submodule is checked against each kernel's `match` function. Highest priority wins. |
| **Swap** | [`accelerate.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/accelerate.py) | The kernel's `build` creates the fused module from the **original weights**. |
| **Verify** | [`verify.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/verify.py), [`capture.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/capture.py) | Real inputs to each part are captured; old and new outputs are compared within tolerance. |
| **Rewrite** | [`fx_passes.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/fx_passes.py) | `torch.fx` fuses leftover attention and linear+GELU patterns elsewhere in the graph. |

!!! warning

    **Wrong answers never ship.** Any part that fails to build or fails verification falls back to PyTorch, and the report says so.

## One source, two vendors

The kernels are written in **[Triton](https://github.com/triton-lang/triton)**, which compiles the same Python source to NVIDIA (CUDA) and AMD (ROCm). At run time FastBio detects the GPU and picks tile sizes tuned for it ([`kernels/common/tuning.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/kernels/common/tuning.py)).

| | NVIDIA | AMD |
|---|---|---|
| Threads per group | warp = 32 | wavefront = 64 |
| Fast on-chip memory | shared memory | LDS |
| Architectures | sm_80 · sm_86 · sm_89 · sm_90 | gfx90a · gfx942 |

The genomics kernels (hash tables, banded alignment) are CUDA C++ in [`csrc/`](https://github.com/DevManpreet5/FastBio/tree/main/csrc) with a HIP path for AMD.

## The ten kernels

| | Kernel | Replaces | What gets fused |
|---|---|---|---|
| 🔬 | **Tumor Region Detection** | ViT encoders (UNI, GigaPath, Virchow2) | Patch embedding, ViT blocks, region head |
| 🔬 | **Stain Normalization** | Macenko normalizers | Optical density, stain projection, normalization |
| 🔬 | **Whole-Slide Aggregation** | Gated attention MIL (CLAM) | Gated attention scores, softmax, pooling |
| 🫀 | **Vitals Deterioration Prediction** | GRU / LSTM early-warning | The whole timestep loop in one kernel |
| 🫀 | **Irregular Vitals Imputation** | GRU-D | Time decay and imputation |
| 🧬 | **Genome Assembly Graph** | de Bruijn assemblers | GPU k-mer hash table and graph build |
| 🧬 | **Read Alignment** | Banded Smith-Waterman | Anti-diagonal DP in on-chip memory |
| 🧬 | **Antibiotic Resistance Gene Search** | k-mer AMR scanners | k-mer hashing + database lookup (CARD) |
| 🧪 | **Protein LM Attention** | ESM-2 / ESMFold attention | Rotary embedding + flash-style attention |
| 🧪 | **Protein Structure Pair Update** | Triangle multiplicative update | LayerNorm + gated projections, triangle product |

!!! note

    The ICU kernel gets the biggest speedup (35.7x on A100) because PyTorch runs a GRU **one timestep at a time from Python**. FastBio runs all 288 timesteps inside a single kernel.

## Code map

```
fastbio/
├── accelerate.py     find → swap → verify, builds the report
├── registry.py       KernelSpec, register_kernel, matching
├── verify.py         output comparison
├── capture.py        records real inputs for each submodule
├── fx_passes.py      graph rewrites
├── backend.py        detects CUDA vs ROCm, architecture
├── config.py         defaults + env vars
├── ops.py            public kernel API
├── cli.py            fastbio info / kernels / models / bench
├── models/           catalog of 12 supported models
└── kernels/
    ├── common/       attention, layernorm, fused linear, CUDA graphs, tuning
    ├── pathology/    tumor_region, stain_norm, mil_pool
    ├── clinical/     vitals, imputation
    ├── genomics/     assembly_graph, alignment, resistance_scan
    └── protein/      plm_attention, triangle_update
```

