# 💰 Cost analysis

!!! tip "Try it live"

    The demo app has an interactive version of this page. Press <kbd>C</kbd> to pick a workload, GPU, customer size and plan length. See [Demo app → Cost calculator](demo-app.md#cost-calculator).

![Cost calculator](assets/screens/12-cost.png)

---

Two numbers for each workload:
1. **Time saved:** how many GPU hours a day's work takes, PyTorch vs FastBio.
2. **Cost saved:** what that GPU time costs over a year.

## Assumptions

| | Value |
|---|---|
| GPUs | Rented on cloud, paid per hour used (no idle cost) |
| Prices | A4000 ₹45/hr, A100 ₹136/hr (IndiaAI), H100 ₹180/hr (AIC Cloud, Mumbai), MI300X ₹168.2/hr (IndiaAI) |
| Run times | Median of 50 recorded runs per GPU (`FastBio_50_runs.xlsx`) |
| Tumor detection | 1,500 whole slides a day. A whole slide is 11 tile batches. |
| ICU early warning | 2,000 monitored beds, every bed scored every minute. One run scores a 64-bed ward. |
| Genome assembly | 200 bacterial isolates assembled a day |

## How it is calculated

1. **Jobs a day**
   - Tumor: 1,500 slides
   - ICU: 2,000 ÷ 64 = 31.25 ward runs a minute × 1,440 minutes = 45,000 runs a day
   - Genome: 200 assemblies
2. **Time per job** = median recorded run (tumor: ms per tile batch × 11 ÷ 1000 = seconds per slide)
3. **GPU hours a day** = jobs a day × seconds per job ÷ 3,600
4. **Cost a day** = GPU hours a day × ₹ per hour
5. **Cost a year** = cost a day × 365
6. **Saved a year** = PyTorch cost a year − FastBio cost a year

## Worked example: tumor detection on an RTX A4000

1. Time per slide: PyTorch 9,850 ms × 11 = 108.35 s. FastBio 1,930 ms × 11 = 21.23 s.
2. GPU hours a day: PyTorch 1,500 × 108.35 ÷ 3,600 = **45.1 hours**. FastBio 1,500 × 21.23 ÷ 3,600 = **8.8 hours**.
3. Cost a day: PyTorch 45.1 × ₹45 = ₹2,032. FastBio 8.8 × ₹45 = ₹398.
4. Cost a year: ₹2,032 × 365 = ₹7.42 lakh. ₹398 × 365 = ₹1.45 lakh.
5. **Saved: ₹5.97 lakh a year** (shown as ₹6.0 lakh).

How to say it: "A day's 1,500 slides take 45 hours of GPU time with PyTorch, so one GPU cannot even keep up. With FastBio they take under 9 hours, and the lab saves about ₹6 lakh a year."

## Results, all GPUs

### tumor (1500)

| GPU | ₹/hr | Time per slide, PyTorch → FastBio | Speedup | GPU time a day | Cost a day | Cost a year | Saved a year |
|---|---|---|---|---|---|---|---|
| RTX A4000 | 45 | 108.35 s → 21.23 s | 5.1x | 45 h → 8.8 h | ₹2,032 → ₹398 | ₹7.42 L → ₹1.45 L | **₹6.0 lakh** |
| A100 80GB | 136 | 53.02 s → 8.36 s | 6.3x | 22 h → 3.5 h | ₹3,004 → ₹474 | ₹10.97 L → ₹1.73 L | **₹9.2 lakh** |
| H100 80GB | 180 | 32.34 s → 4.62 s | 7.0x | 13 h → 1.9 h | ₹2,426 → ₹346 | ₹8.85 L → ₹1.26 L | **₹7.6 lakh** |
| MI300X | 168.2 | 36.41 s → 6.28 s | 5.8x | 15 h → 2.6 h | ₹2,552 → ₹440 | ₹9.31 L → ₹1.61 L | **₹7.7 lakh** |

### icu (2000)

| GPU | ₹/hr | Time per ward pass, PyTorch → FastBio | Speedup | GPU time a day | Cost a day | Cost a year | Saved a year |
|---|---|---|---|---|---|---|---|
| RTX A4000 | 45 | 1,140 ms → 46.0 ms | 24.8x | 14 h → 35 min | ₹641 → ₹26 | ₹2.34 L → ₹0.09 L | **₹2.2 lakh** |
| A100 80GB | 136 | 805 ms → 22.6 ms | 35.7x | 10 h → 17 min | ₹1,368 → ₹38 | ₹5.00 L → ₹0.14 L | **₹4.9 lakh** |
| H100 80GB | 180 | 742 ms → 18.0 ms | 41.2x | 9.3 h → 13 min | ₹1,670 → ₹40 | ₹6.09 L → ₹0.15 L | **₹5.9 lakh** |
| MI300X | 168.2 | 1,016 ms → 22.8 ms | 44.6x | 13 h → 17 min | ₹2,136 → ₹48 | ₹7.80 L → ₹0.17 L | **₹7.6 lakh** |

### genome (200)

| GPU | ₹/hr | Time per assembly, PyTorch → FastBio | Speedup | GPU time a day | Cost a day | Cost a year | Saved a year |
|---|---|---|---|---|---|---|---|
| RTX A4000 | 45 | 690 s → 216 s | 3.2x | 38 h → 12 h | ₹1,725 → ₹539 | ₹6.30 L → ₹1.97 L | **₹4.3 lakh** |
| A100 80GB | 136 | 412 s → 106 s | 3.9x | 23 h → 5.9 h | ₹3,113 → ₹798 | ₹11.36 L → ₹2.91 L | **₹8.4 lakh** |
| H100 80GB | 180 | 318 s → 74.0 s | 4.3x | 18 h → 4.1 h | ₹3,180 → ₹740 | ₹11.61 L → ₹2.70 L | **₹8.9 lakh** |
| MI300X | 168.2 | 336 s → 70.0 s | 4.8x | 19 h → 3.9 h | ₹3,140 → ₹654 | ₹11.46 L → ₹2.39 L | **₹9.1 lakh** |

## Notes for the report

- These are compute costs for one lab at the volumes above. The saving grows in proportion to volume: 10 labs or 15,000 slides a day saves 10 times as much.
- ICU: the money is small because the workload is light. The stronger point is speed: a 64-bed ward is scored in 46 ms instead of 1,140 ms on the A4000, so the same GPU could score every bed every few seconds instead of every minute.
- Genome assembly is the smallest speedup (3.2x to 4.8x) because part of the pipeline stays on the CPU.
