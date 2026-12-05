# 🧰 Usage


**On this page:** [accelerate](#accelerate) · [Reading the report](#reading-the-report) · [Model catalog](#model-catalog) · [Direct kernels](#direct-kernels) · [CLI](#cli) · [Configuration](#configuration) · [Your own kernel](#your-own-kernel)

---

## accelerate

```python
fast = fastbio.accelerate(model, example_inputs=[x])
```

You get back an `AcceleratedModule`. Call it like the original; attributes pass through to the wrapped model.

| Argument | Default | What it does |
|---|---|---|
| `example_inputs` | `None` | Positional inputs used to verify each swap |
| `example_kwargs` | `None` | Keyword inputs, same purpose |
| `dtype` | `float16` | Compute dtype |
| `verify` | `True` | Compare fused vs PyTorch; fall back on mismatch |
| `only` | all | Use only these kernels |
| `exclude` | none | Never use these kernels |
| `graph_passes` | `True` | Run `torch.fx` rewrites on the rest of the graph |
| `inplace` | `False` | `False` deep-copies the model first |

```python
# only the pathology kernels, keep the original model untouched
fast = fastbio.accelerate(model, [x], only=["tumor_region", "mil_pooling"])
```

<details markdown>
<summary><b>All kernel names</b></summary>

| Area | Names |
|---|---|
| 🔬 Pathology | `tumor_region` · `stain_normalization` · `mil_pooling` |
| 🫀 Clinical | `vitals_deterioration` · `fused_recurrent` · `vitals_imputation` |
| 🧬 Genomics | `assembly_graph` · `read_alignment` · `resistance_scan` |
| 🧪 Protein | `plm_attention` · `triangle_update` |

</details>

## Reading the report

```python
print(fast.fastbio_report)
fast.fastbio_report.kernels_used     # ['tumor_region']
```

```
FastBio: 1 module swaps, 0 graph rewrites
  [ok] encoder        VisionTransformer  ->  tumor_region   err=1.2e-03
  done in 1.84s
```

Each line shows **where** (submodule path), **what it was** (original type), **what replaced it** (kernel) and **how close** (largest output difference). Anything that failed to build or to verify is listed as rejected and left on PyTorch.

## Model catalog

```bash
fastbio models
fastbio models --area protein
```

```python
model = fastbio.models.load("facebook/esm2_t33_650M_UR50D")                 # accelerated
raw   = fastbio.models.load("facebook/esm2_t33_650M_UR50D", accelerate=False)
```

| 🔬 Pathology | 🫀 Clinical | 🧬 Genomics | 🧪 Protein |
|---|---|---|---|
| MahmoodLab/UNI | ICU Early Warning (GRU) | Isolate Assembler | ESM-2 650M |
| Prov-GigaPath | GRU-D | AMR Scanner (CARD) | ESM-2 3B |
| Paige Virchow2 | | | ESMFold |
| CLAM | | | OpenFold |

!!! tip

    Not in the catalog? `accelerate` still works. Kernels match by **pattern**, not by name, so a ViT FastBio has never seen still gets the ViT kernel.

## Direct kernels

Use the kernels on their own, no model needed:

```python
from fastbio import ops
from fastbio.kernels.genomics import assemble, ResistanceDB, resistance_scan

out  = ops.attention(q, k, v, mask=padding)          # fused attention
norm = ops.macenko_normalize(tiles_uint8)            # stain normalization

asm  = assemble(reads, k=31)                         # genome assembly
hits = resistance_scan(asm.contigs, ResistanceDB.from_fasta("card.fasta"))
```

## CLI

| Command | |
|---|---|
| `fastbio info` | GPU, vendor, architecture, native build |
| `fastbio kernels [--json]` | Kernels and whether each runs on this GPU |
| `fastbio models [--area A]` | Supported models |
| `fastbio bench [KERNEL] [--iters N] [--json]` | Benchmark |

## Configuration

```python
fastbio.config.verify_atol = 1e-2
fastbio.config.disabled.add("fused_recurrent")
```

| Setting | Default | Env var |
|---|---|---|
| `verify_atol` / `verify_rtol` | `2e-2` | |
| `fallback` | `True` | |
| `autotune` | `True` | `FASTBIO_AUTOTUNE` |
| `cache_dir` | `~/.cache/fastbio` | `FASTBIO_CACHE` |
| `verbose` | `False` | `FASTBIO_VERBOSE` |

## Your own kernel

Register a **match** function and a **builder**. `accelerate` picks it up automatically.

```python
from fastbio import register_kernel

@register_kernel(
    name="my_block",
    area="clinical",
    title="My Fused Block",
    match=lambda m: type(m).__name__ == "MyBlock",
    priority=50,                 # higher wins if several match
)
def build(m):
    return MyFusedBlock(m)       # built from m's weights
```

!!! warning

    Verification still applies to your kernel. If `MyFusedBlock` gives a different answer, FastBio rejects it and keeps the original. See [`fastbio/kernels/clinical/vitals.py`](https://github.com/DevManpreet5/FastBio/blob/main/fastbio/kernels/clinical/vitals.py) for a full example.

