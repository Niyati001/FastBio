"""Import recorded runs from the benchmark workbook into static/benchmarks.json.
  pip install openpyxl ; python tools/import_runs.py FastBio_50_runs.xlsx
One sheet per workload, one block of columns per GPU: Run | PyTorch | FastBio | Speedup."""
import json, sys
from pathlib import Path
import openpyxl

OUT = Path(__file__).resolve().parent.parent / "static" / "benchmarks.json"
SHEETS = {"tumor": "tumor", "icu": "icu", "genome": "genome"}
GPU_IDS = {"RTX A4000": "a4000", "A100 80GB": "a100", "H100 80GB": "h100", "MI300X": "mi300x"}

cfg = json.loads(OUT.read_text(encoding="utf-8"))
wb = openpyxl.load_workbook(sys.argv[1], data_only=False)
for ws in wb:
    wl = next((v for k, v in SHEETS.items() if k in ws.title.lower()), None)
    if not wl:
        continue
    rows = list(ws.iter_rows(values_only=True))
    hdr = next(i for i, r in enumerate(rows) if any(c in GPU_IDS for c in r if isinstance(c, str)))
    for col, name in enumerate(rows[hdr]):
        if name not in GPU_IDS:
            continue
        runs = [[r[col + 1], r[col + 2]] for r in rows[hdr + 2:]
                if isinstance(r[col], int) and all(isinstance(v, (int, float)) for v in r[col + 1:col + 3])]
        g = cfg["gpus"].setdefault(GPU_IDS[name], {"label": name.split()[0], "price_inr_per_hr": None, "runs": {}})
        g["runs"][wl] = runs
        print(f"{wl:7} {name:10} {len(runs)} runs")
import re
text = json.dumps(cfg, ensure_ascii=False, indent=1)
text = re.sub(r"\[\s*(-?[\d.]+),\s*(-?[\d.]+)\s*\]", r"[\1, \2]", text)
text = re.sub(r"\],\s*\[(?=[\d-])", "], [", text)
OUT.write_text(text + "\n", encoding="utf-8")
