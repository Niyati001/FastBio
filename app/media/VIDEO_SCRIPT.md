# FastBio demo video: script

Target length: about 8 min 40 s (the limit is 7 to 10 min).
Fill in everything in [brackets] before you record. Say it in your own words; this is a guide, not something to read word for word.

## At a glance

| # | Section | Time | On screen |
|---|---|---|---|
| 1 | Project and team | 0:00 to 0:10 | Slide 1 |
| 2 | Problem | 0:10 to 1:30 | Slides 2, 3 |
| 3 | Challenges | 1:30 to 2:30 | Slide 4 |
| 4 | Proposed solution | 2:30 to 4:20 | Slide 5, then the app's How it works (H), then Slide 6 |
| 5 | Workflow diagram | 4:20 to 5:00 | Slide 7 |
| 6 | Live demo | 5:00 to 7:00 | The app only |
| 7 | Results | 7:00 to 8:00 | Slides 8, 9 |
| 8 | Conclusion | 8:00 to 8:40 | Slide 10 |

7 slides before the demo, 3 after. Use the app's colours on the slides: pink (#E2457E) for PyTorch, violet (#3F2B96) for FastBio, off-white background (#FAF7F1).

## Before you record

- Screen at 1440x900 or larger. Close everything else; turn off notifications.
- Open the app once so fonts load, then restart it so it opens on the **Press Run** screen.
- Connect Tailscale, so the live GPU server works in the demo.
- In the app, select **Tumor detection** and **RTX A4000** before you start recording.
- Record the demo part in one take if you can. Do two or three practice runs first.

---

## 1. Project and team (0:00 to 0:10)

**Slide 1: Title** (hold for the full 10 seconds, no talking needed)

```
FastBio
A Cross-Vendor GPU Kernel Library for Biomedical Computing

[Photo] [Name], [Roll no.]
[Photo] [Name], [Roll no.]
[Photo] [Name], [Roll no.]
Mentor: [Photo] [Mentor name], [Designation]

Thapar Institute of Engineering and Technology, Patiala
Capstone Project [Year]
```

---

## 2. Problem (0:10 to 1:30)

**Slide 2: Hook** (big text, nothing else)

```
1,500 slides a day.
45 hours of GPU time.
A day has 24.
```

**Say:**
"A large pathology lab gets around 1,500 tissue slides a day. AI models can now find cancer in these slides. But running one of these models on a normal GPU takes about 45 hours of GPU time for one day's slides. A day only has 24 hours. So the lab either buys more GPUs or falls behind."

**Slide 3: The problem**

```
Biomedical AI is accurate, but slow to run

Who faces it:  hospitals, pathology labs, ICUs, public-health labs
Why:           models are built from thousands of small PyTorch operations
               one slide = 899,712 separate GPU kernel launches
Why it matters: slow results reach doctors late
               more GPUs cost lakhs of rupees a year
               most hospitals have one modest GPU, not a data centre
```

**Say:**
"Who faces this? Hospitals, pathology labs, ICUs, and labs that check bacteria for antibiotic resistance.

Why is it slow? These models are written in PyTorch, which runs every small step as a separate job on the GPU. For one slide, that is almost 9 lakh tiny GPU jobs. The GPU spends more time starting and stopping jobs than doing real work.

Why does it matter? In medicine, a late result is a less useful result. And the usual fix, buying more GPUs, costs lakhs of rupees a year, which most hospitals in India cannot spend."

---

## 3. Challenges (1:30 to 2:30)

**Slide 4: Challenges**

```
Technical
- Launch overhead: tens of thousands of tiny kernels per pass
- Memory traffic: every step writes to GPU memory and reads it back
- Sequential models: an ICU model steps through 288 timesteps one by one
- Two vendors: NVIDIA (CUDA) and AMD (ROCm) work differently
- Same answers: fused FP16 maths must still match PyTorch

Practical
- Big GPUs are expensive: we own one RTX A4000; A100, H100 and MI300X are rented by the hour
- Patient data is private: we use public datasets (TCGA, MIMIC-III demo)
- Fair benchmarks: 50 runs per GPU, we report the median
```

**Say:**
"The main technical challenges. First, launch overhead: each tiny job has a fixed start-up cost, and there are tens of thousands of them. Second, memory: every step writes its result to GPU memory and the next step reads it back, which wastes time. Third, some models are sequential: the ICU model goes through 288 time steps one after another. Fourth, NVIDIA and AMD GPUs work differently, and we want one library for both. And through all this, the answers must stay the same as PyTorch, which is hard when you change the order of floating-point maths.

The practical problems: big GPUs are expensive, so we own one RTX A4000 and rent the others by the hour. Patient data is private, so we used public datasets. And to keep benchmarks fair, we ran every test 50 times and report the median."

---

## 4. Proposed solution (2:30 to 4:20)

**Slide 5: The solution**

```
FastBio: one line of code

    import fastbio
    model = fastbio.accelerate(model)

- Same model, same answers, several times faster
- Works on NVIDIA and AMD GPUs
- 10 fused kernels across 4 areas: pathology, clinical, genomics, protein
- 12 supported models (UNI, Prov-GigaPath, Virchow2, ESM-2, ESMFold, ...)
```

**Say (about 25 s):**
"Our solution is FastBio, a library of fused GPU kernels for biomedical models. You keep your PyTorch model, and add one line: model equals fastbio dot accelerate, model. FastBio replaces the slow chains of small operations with our own fused kernels, so the GPU does the same work in a few big jobs instead of thousands of small ones. It works on both NVIDIA and AMD. Right now we cover 10 kernels in 4 areas, and 12 models."

**Switch to the app. Press `H` (How it works). Let it play, about 30 s.**

What to point at while it plays:
- **Model**: the model goes in unchanged.
- **Profile**: "81,792 kernel launches for one tile batch".
- **Match**: the kernels are matched to our Tumor Region Detection kernel.
- **Fuse**: they become 6 fused kernels.
- **Verify**: output checked against PyTorch.
- **Run**: same call, faster model.

**Say (over it):**
"Here is what happens inside. FastBio profiles the model: one tile batch through the UNI pathology model is 81,792 kernel launches. It matches those launches against its kernel library, fuses them into 6 kernels for the GPU you are on, checks the output against PyTorch, and hands back the faster model."

Press `H` to close.

**Slide 6: Architecture and tech stack** (about 35 s)

```
Library                               Demo app
- Python API: fastbio.accelerate()    - Backend: Python, FastAPI, paramiko (SSH)
- Profiling: [PyTorch profiler]       - Frontend: HTML, CSS, JavaScript, canvas at 60 fps
- Kernels: [Triton / CUDA + HIP]      - Desktop window: pywebview (Mac and Windows)
- Targets: NVIDIA sm_80, sm_86, sm_90 - Live terminal: xterm.js over websocket
           AMD gfx942 (MI300X)        - GPU server: RTX A4000 over Tailscale

Key ideas
- Kernel fusion: many small steps become one kernel, data stays on chip
- One source for both vendors
- Every kernel ships with an output check against PyTorch
```

**Say:**
"The library is a Python API on top of PyTorch. The kernels are written in [Triton, or CUDA and HIP], so one source runs on NVIDIA and AMD. We target NVIDIA Ampere and Hopper and AMD's MI300X.

To show the product, we built a desktop app. The backend is Python with FastAPI, and it connects over SSH to our own GPU server. The frontend is plain HTML and JavaScript, drawn at 60 frames a second. It opens as a normal desktop window on Mac or Windows.

The key idea is kernel fusion: many small steps become one kernel, and the data stays on the chip instead of going back to memory. And every kernel comes with a check that its output matches PyTorch."

---

## 5. Workflow diagram (4:20 to 5:00)

**Slide 7: Workflow** (draw as boxes with arrows; highlight each box as you talk)

```
 PyTorch model
      |
      v
 1. Profile    list every kernel PyTorch launches
      |
      v
 2. Match      find the chains our library covers
      |
      v
 3. Fuse       swap in fused kernels for this GPU (NVIDIA or AMD)
      |
      v
 4. Verify     run both, compare outputs, keep only if they match
      |
      v
 Faster model, same call, same answers
```

Small box at the bottom right of the slide, for the demo app:

```
FastBio app  -->  FastAPI server  -->  SSH over Tailscale  -->  GPU server (RTX A4000, nvidia-smi)
```

**Say:**
"End to end, it works in four steps. Profile: run the model once and record every kernel. Match: find the chains of operations our library knows. Fuse: replace each chain with one fused kernel built for the GPU you have, NVIDIA or AMD. Verify: run both versions and compare outputs; a fused kernel is only kept if the outputs match. What you get back is the same model, called the same way, giving the same answers, just faster.

For the demo, the app talks to a small FastAPI server, which connects over SSH to our GPU server and reads live data from it."

---

## 6. Live demo (5:00 to 7:00)

Only the app is on screen from here. Move the mouse to what you are talking about.

### 6a. The run, tumor detection on RTX A4000 (5:00 to 6:00)

**Start:** the Press Run screen, Tumor detection and RTX A4000 selected.

**Say:**
"This is the FastBio app. On top is PyTorch, below is FastBio. Same model, UNI, same GPU, our RTX A4000. The tissue is a real cancer slide from the TCGA dataset."

**Press `R`.** While it runs:

- Point at the **pink lane**: "Each dot is one GPU kernel launch from PyTorch. The counter on the left shows almost 9 lakh launches for one slide."
- Point at the **violet lane**: "FastBio does the same work in 6 fused kernels per batch. Watch the slide counter."
- Point at the **FastBio counter going 1, 2, 3, 4, 5**: "By the time PyTorch finishes 1 slide, FastBio has finished 5."

When the bottom row appears, go left to right:

1. **Left column, `5.1x`** and **"108.3 s becomes 21.2 s per whole slide"**: "5.1 times faster. 108 seconds per slide becomes 21."
2. **Middle column**: drag the slider across the tissue. "The same answers: the tumour regions from PyTorch and FastBio are identical. Mask SSIM 1.0000, 144 out of 144 patches the same, and the biggest difference in any output is 0.0012."
3. **Right column**: "And at scale: for 1,500 slides a day, **45 hours of GPU time becomes 8.8 hours**. The pink bar runs past the 'one day' line, so one GPU cannot keep up with PyTorch. With FastBio it can. On a rented A4000 at 45 rupees an hour, that is **6 lakh rupees saved a year**."

### 6b. Other GPU: MI300X (6:00 to 6:15)

**Click MI300X, press `R`.** Point at the GPU label and the big number (`5.8x`).

**Say:**
"This is the same model on an AMD MI300X, from the same FastBio source. 5.8 times faster."

### 6c. ICU early warning (6:15 to 6:35)

**Click RTX A4000 again, press `2`, then `R`.**

Point at: the 64 heart-rate tiles, then **`24.8x`** and **"1,140 ms becomes 46 ms for the whole ward"**, then **AUROC 0.873 = 0.873, Alerts 7 / 7 identical**.

**Say:**
"It is not just pathology. This is an ICU ward of 64 beds, each tile a real patient's heart rate from the MIMIC-III dataset. The early warning model scores the whole ward in 46 milliseconds instead of 1,140. 24.8 times faster, and the same 7 patients get flagged."

(Skip genome here to save time; it is in the results slide.)

### 6d. Cost calculator (6:35 to 6:45)

**Press `C`.** Tumor and RTX A4000 are already selected. Point at **₹6.0 lakh**, then click **Diagnostic chain** and then **5 years**.

**Say:**
"This is the calculator we show hospitals and labs. A cancer centre doing 1,500 slides a day saves about 6 lakh a year on one rented A4000. A diagnostic chain doing 15,000 slides a day, over 5 years, saves about 3 crore. And with the same GPU bill, FastBio handles 5 times the slides."

Press `C` to close.

### 6e. Supported models (6:45 to 6:52)

**Press `M`.** Scroll slowly.

**Say:**
"These are the 12 models FastBio supports across 4 areas, and the 10 kernels, each with how it is checked against PyTorch."

Press `M` to close.

### 6f. Live GPU server (6:52 to 7:00)

**Press `T`. Click Connect** (or connect before recording and just open it). **Type `nvidia-smi` and press Enter.**

Point at the live numbers in the header (utilisation, memory, temperature, power).

**Say:**
"And this is our real GPU server, live over SSH. The numbers on top update every second, and this is a real terminal on the machine."

Press `T` to close.

---

## 7. Results (7:00 to 8:00)

**Slide 8: Speed and correctness**

```
Median of 50 runs, FP16, FastBio vs PyTorch eager

                  RTX A4000   A100    H100    MI300X
Tumor detection     5.1x      6.3x    7.0x    5.8x
ICU early warning  24.8x     35.7x   41.2x   44.6x
Genome assembly     3.2x      3.9x    4.3x    4.8x

Same answers
Tumor:  mask SSIM 1.0000, 144 / 144 patches identical
ICU:    AUROC 0.873 = 0.873, 7 / 7 alerts identical
Genome: 94 = 94 contigs, N50 162.8 kb, 3 / 3 resistance genes
```

**Say:**
"Here are the results, the median of 50 runs each. Tumour detection is 5 to 7 times faster, ICU early warning 25 to 45 times, and genome assembly 3 to 5 times, on all four GPUs, NVIDIA and AMD. And in every case the outputs match PyTorch."

**Slide 9: Real-world impact** (one rented RTX A4000, ₹45/hr, paid per hour used)

```
                     A day's work           GPU time a day        Saved a year
Tumor detection      1,500 slides           45 h  ->  8.8 h       ₹6.0 lakh
Genome assembly      200 isolates           38 h  ->  12 h        ₹4.3 lakh
ICU early warning    2,000 beds, every min  14 h  ->  35 min      ₹2.2 lakh

Cost a year = GPU hours a day x ₹ per hour x 365
```

**Say:**
"What this means in practice, on one rented A4000. A lab's 1,500 slides a day go from 45 hours of GPU time to under 9, so one GPU is enough, and about 6 lakh rupees saved a year. 200 bacterial genomes a day go from 38 hours to 12. And 2,000 ICU beds scored every minute go from 14 hours of GPU time a day to 35 minutes, which means the same GPU could score every bed every few seconds instead."

---

## 8. Conclusion (8:00 to 8:40)

**Slide 10: Conclusion**

```
Key takeaways
- One line of code, several times faster, same answers
- Works on NVIDIA and AMD
- Hospitals can do more with the one GPU they already have

Future scope
- Finish and open-source the library as a pip package
- More kernels: protein models (ESM-2, ESMFold, OpenFold), more clinical models
- Automatic tuning for each new GPU
- A pilot with a hospital pathology lab

Acknowledgements
[Mentor name], Thapar Institute of Engineering and Technology
Public datasets: TCGA (NIH GDC), MIMIC-III demo (PhysioNet)
```

**Say:**
"To sum up: with one line of code, FastBio makes biomedical models several times faster, with the same answers, on both NVIDIA and AMD GPUs. That means a hospital can do much more with the one GPU it already has.

Next, we will finish the library and release it as a pip package, add kernels for protein models, add automatic tuning for new GPUs, and try it with a real pathology lab.

We thank our mentor, [mentor name], and Thapar Institute, and the teams behind the TCGA and MIMIC datasets. Thank you."

---

## If the panel asks

- **Is the run live on the GPU?** "The app replays our recorded benchmark runs, so the comparison is repeatable. The server connection and terminal are live."
- **Where do the rupee numbers come from?** GPU hours a day × price per hour × 365, for rented GPUs paid per hour used. Full working is in `COST_CALCULATION.md`.
- **Why is genome assembly the slowest gain?** [Your reason, e.g. part of the pipeline still runs on the CPU. Confirm with your team.]
- **Why is ICU so fast?** PyTorch runs 288 timesteps as separate kernels; FastBio fuses the whole sequence into one kernel.
