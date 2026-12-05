# 🖥️ Demo app


The same model, on the same GPU, PyTorch on top and FastBio below. Press one key and watch.

![Demo run](assets/demo.gif)

---

## Run it

```bash
cd app
pip install -r requirements.txt pywebview
python app.py
```

| | |
|---|---|
| 🪟 Desktop window | `python app.py` |
| 🌐 Browser | `python server.py` → http://localhost:8000 |
| 🍎 macOS | double-click `app/FastBio.app` |

Fonts and libraries are bundled, so it **works offline**.

## Keys

| | |
|:---:|---|
| <kbd>R</kbd> | Run |
| <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> | Tumor · ICU · Genome |
| <kbd>H</kbd> | How it works (<kbd>Space</kbd> pause, <kbd>←</kbd> <kbd>→</kbd> step) |
| <kbd>M</kbd> | Models and kernels |
| <kbd>C</kbd> | Cost calculator |
| <kbd>T</kbd> | GPU server |

Pick a GPU at the top right (A100, H100, MI300X, A4000) before you press <kbd>R</kbd>.

## Three workloads

<table markdown>
<tr>
<td width="33%"><img src="../assets/screens/01-tumor-result.png"></td>
<td width="33%"><img src="../assets/screens/04-icu-result.png"></td>
<td width="33%"><img src="../assets/screens/06-genome-result.png"></td>
</tr>
<tr>
<td><b>🔬 Tumor detection</b><br><sub>UNI on an H&E tile<br>144 / 144 patches identical</sub></td>
<td><b>🫀 ICU early warning</b><br><sub>GRU on 64 beds<br>AUROC 0.873 = 0.873, same 7 alerts</sub></td>
<td><b>🧬 Genome assembly</b><br><sub>2.1M paired reads<br>94 = 94 contigs, same 3 AMR genes</sub></td>
</tr>
</table>

Each result screen shows three things: **how much faster**, **proof the answer is the same**, and **what it saves** in GPU time and rupees.

## Cost calculator

Press <kbd>C</kbd> (or **Cost** in the header) to see what switching to FastBio saves in GPU rent.

![Cost calculator](assets/screens/12-cost.png)

| Control | Options |
|---|---|
| **Workload** | Tumor · ICU · Genome |
| **GPU** | RTX A4000 (₹45/hr) · A100 (₹136/hr) · H100 (₹180/hr) · MI300X (₹168.2/hr) |
| **Who is it for** | One-click presets, below |
| **Volume** | Slides, beds or isolates a day: type it or drag the slider |
| **Score every bed every** | 15 s · 1 min · 5 min (ICU only) |
| **Plan for** | 1 · 3 · 5 years |

| Workload | Presets |
|---|---|
| 🔬 Tumor | Hospital lab (300 slides/day) · Cancer centre (1,500) · Diagnostic chain (15,000) |
| 🫀 ICU | Hospital (200 beds) · City network (2,000) · State network (20,000) |
| 🧬 Genome | Research lab (20 isolates/day) · Public-health lab (200) · National surveillance (2,000) |

You get:

- **Money saved** over the plan, plus the GPU bill with PyTorch and with FastBio
- **GPU time a day**, **GPUs needed to keep up**, and **how much more FastBio handles** for the same bill
- **The working**, line by line, so every number can be checked
- **The same need on the other GPUs**, side by side

The main screen uses the same cost function, so the ₹ figure after a run always matches the calculator. All timings are the median of 50 recorded runs; how the maths works is in [Cost analysis](cost-analysis.md).

## Connect a real GPU

Press <kbd>T</kbd>, enter host, port, user and password. You get live `nvidia-smi` (utilisation, memory, temperature, power) every second and a full terminal.

![GPU server drawer](assets/screens/10-server-terminal.png)

!!! tip

    **No server?** Run `python tools/fake_sshd.py 2222` and connect to `127.0.0.1`, port `2222`, password `demo`.

## Customise

| To change | Edit |
|---|---|
| The slide | `static/assets/tissue_004.png` + `tissue_004.flags.json` |
| The ward | `static/assets/ward.json` |
| The assembly graph | `static/assets/graph.json` |
| Timings and ₹/hour | `static/benchmarks.json` (or `python tools/import_runs.py FastBio_50_runs.xlsx`) |

All demo data is real and open (TCGA, MIMIC-III demo, SPAdes). Sources and licences: [`SOURCES.md`](https://github.com/DevManpreet5/FastBio/blob/main/app/static/assets/SOURCES.md).

<details markdown>
<summary><b>Developer tools</b></summary>

| | |
|---|---|
| `node tools/e2e.js` | End-to-end browser test |
| `node tools/shot.js` | Screenshots |
| `node tools/record_video.js` | Record the walkthrough |
| `tools/build_mac_app.sh` | Build `FastBio.app` |
| `python tools/build_real_assets.py` | Rebuild the demo data |

</details>

<details markdown>
<summary><b>Folder layout</b></summary>

```
app/
├── app.py          desktop window
├── server.py       FastAPI + SSH + websockets
├── static/         the UI (HTML, CSS, JS, data)
├── tools/          test, record, import
├── mockups/        the three designs we started from
├── screenshots/
└── media/          walkthrough video + script
```

</details>

