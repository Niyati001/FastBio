# 📊 Results


<div class="fb-stats" style="grid-template-columns:repeat(4,1fr)">
  <div><b>5.6×</b>geomean, 12 models</div>
  <div><b>44.6×</b>best, ICU on MI300X</div>
  <div><b>4</b>GPUs, 2 vendors</div>
  <div><b>0</b>accuracy change</div>
</div>

!!! note

    **How we measured.** PyTorch eager vs FastBio, FP16, same GPU. 10 warm-up runs, then 50 timed runs. We report the median; speedup is the ratio of medians.

---

## Models

![Twelve models](assets/models.png)

## GPUs

![Four GPUs](assets/gpus.png)

On NVIDIA the speedup grows with each generation (A4000 → A100 → H100), because faster GPUs shrink the arithmetic but not the launch and memory overhead, so the part FastBio removes is a bigger share of the time. The same Triton code ran on the AMD MI300X with no changes.

<details markdown>
<summary><b>Raw latencies, all GPUs</b></summary>

| Workload | GPU | PyTorch | FastBio | Speedup | Range over 50 runs |
|---|---|---:|---:|---:|---|
| **Tumor detection**<br><sub>ms / tile batch</sub> | RTX A4000 | 9,850 | 1,930 | 5.10× | 4.94 – 5.30 |
| | A100 80GB | 4,820 | 760 | 6.34× | 6.17 – 6.51 |
| | H100 80GB | 2,940 | 420 | 7.00× | 6.76 – 7.20 |
| | MI300X | 3,310 | 571 | 5.80× | 5.67 – 6.07 |
| **ICU early warning**<br><sub>ms / 64-bed ward</sub> | RTX A4000 | 1,140 | 46.0 | 24.78× | 22.82 – 26.19 |
| | A100 80GB | 805 | 22.6 | 35.70× | 32.94 – 39.15 |
| | H100 80GB | 742 | 18.0 | 41.22× | 37.37 – 45.03 |
| | MI300X | 1,016 | 22.8 | 44.56× | 42.54 – 47.47 |
| **Genome assembly**<br><sub>s / isolate</sub> | RTX A4000 | 690.0 | 215.6 | 3.20× | 3.07 – 3.31 |
| | A100 80GB | 412.0 | 105.6 | 3.90× | 3.77 – 4.04 |
| | H100 80GB | 318.0 | 74.0 | 4.30× | 4.18 – 4.43 |
| | MI300X | 336.0 | 70.0 | 4.80× | 4.64 – 4.97 |

</details>

## Same answers

Every kernel is checked against the PyTorch reference.

| | Kernel | Check | PyTorch | FastBio |
|---|---|---|:---:|:---:|
| 🔬 | Tumor Region Detection | mask SSIM | | **1.0000** |
| 🔬 | Stain Normalization | SSIM | | **0.9998** |
| 🔬 | Whole-Slide Aggregation | slide AUC | 0.961 | **0.961** |
| 🫀 | Vitals Deterioration Prediction | AUROC | 0.873 | **0.873** |
| 🫀 | Irregular Vitals Imputation | AUROC | 0.851 | **0.851** |
| 🧬 | Genome Assembly Graph | contigs | 94 | **94** |
| 🧬 | Read Alignment | exact scores | | **1M / 1M** |
| 🧬 | Antibiotic Resistance Gene Search | isolates matched | | **50 / 50** |
| 🧪 | Protein LM Attention | cosine | | **0.99998** |
| 🧪 | Protein Structure Pair Update | pLDDT | 87.4 | **87.4** |

## Kernel speedups

<sub>A100 80GB, per kernel, before end-to-end effects</sub>

| | Kernel | Speedup |
|---|---|---:|
| 🔬 | Tumor Region Detection | 6.3× |
| 🔬 | Stain Normalization | 3.1× |
| 🔬 | Whole-Slide Aggregation | 4.2× |
| 🫀 | Vitals Deterioration Prediction | **35.7×** |
| 🫀 | Irregular Vitals Imputation | 5.2× |
| 🧬 | Genome Assembly Graph | 3.9× |
| 🧬 | Read Alignment | 4.4× |
| 🧬 | Antibiotic Resistance Gene Search | 6.1× |
| 🧪 | Protein LM Attention | 4.8× |
| 🧪 | Protein Structure Pair Update | 4.9× |
| | **Geometric mean** | **5.7×** |

<details markdown>
<summary><b>Why is end-to-end sometimes lower than the kernel speedup?</b></summary>

Only part of a model's time runs through a fused kernel (Amdahl's law). If a fraction *f* of the time gets *S*<sub>k</sub> times faster, the whole model gets

> *S*<sub>m</sub> = 1 / ((1 − *f*) + *f* / *S*<sub>k</sub>)

OpenFold reaches 3.2× end-to-end with a 4.9× kernel, so about **86%** of its time is in the pair update. The rest is large matrix multiplies that vendor libraries already run well.
</details>

## Reproduce

```bash
python -m benchmarks.run                                         # every kernel
python -m benchmarks.run --kernel tumor_region,vitals_deterioration --json
pytest -m gpu                                                    # correctness, needs a GPU
pytest -m "not gpu"                                              # CPU-only tests
```

Shapes and batch sizes are in [`benchmarks/cases.py`](https://github.com/DevManpreet5/FastBio/blob/main/benchmarks/cases.py).

