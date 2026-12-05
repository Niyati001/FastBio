"""Builds the three run visuals from real open data. Sources and licences: static/assets/SOURCES.md
  python tools/build_real_assets.py <dir with the downloaded source files>
Needs: pillow numpy networkx scipy. Source files expected in <dir>:
  medium-nuclei-score-level2.png   histolab test fixture, TCGA H&E tile
  ICUSTAYS.csv ADMISSIONS.csv CHARTEVENTS.csv   MIMIC-III Clinical Database Demo v1.4
  test.fastg                       Bandage test data, SPAdes assembly graph"""
import csv, json, math, random, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image

SRC = Path(sys.argv[1]); OUT = Path(__file__).resolve().parent.parent / "static" / "assets"

# ---- tumor: real H&E field; flag the 144 patches with the most hematoxylin (nuclear density) ----
im = Image.open(SRC / "medium-nuclei-score-level2.png").convert("RGB").resize((576, 576), Image.LANCZOS)
im.save(OUT / "tissue_004.png", optimize=True)
od = -np.log((np.asarray(im, np.float64) + 1) / 256)
stains = np.array([[.65, .70, .29], [.07, .99, .11], [.27, .57, .78]])        # Ruifrok H, E, residual
H = np.clip(od.reshape(-1, 3) @ np.linalg.inv(stains / np.linalg.norm(stains, axis=1, keepdims=True)), 0, None)[:, 0].reshape(576, 576)
score = H.reshape(24, 24, 24, 24).transpose(0, 2, 1, 3).reshape(24, 24, -1).mean(-1)
flags = sorted(int(i) for i in np.argsort(score.ravel())[-144:])
(OUT / "tissue_004.flags.json").write_text(json.dumps({"grid": 24, "patch": 24, "flagged": flags,
    "method": "144 patches with highest hematoxylin density (colour deconvolution). A heuristic stand-in, not a model output."}))
print("tissue: 576x576,", len(flags), "flags")

# ---- ICU: heart rate, first 24 h of 64 real ICU stays; marked beds are stays that ended in in-hospital death ----
T = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
died = {r["hadm_id"]: r["hospital_expire_flag"] == "1" for r in csv.DictReader(open(SRC / "ADMISSIONS.csv"))}
stays = {r["icustay_id"]: (T(r["intime"]), r["hadm_id"]) for r in csv.DictReader(open(SRC / "ICUSTAYS.csv"))}
bins = {k: [[] for _ in range(48)] for k in stays}
for r in csv.DictReader(open(SRC / "CHARTEVENTS.csv")):
    if r["itemid"] in ("211", "220045") and r["icustay_id"] in stays and r["valuenum"]:
        b = int((T(r["charttime"]) - stays[r["icustay_id"]][0]).total_seconds() // 1800)
        v = float(r["valuenum"])
        if 0 <= b < 48 and 20 < v < 250: bins[r["icustay_id"]][b].append(v)
series = {}
for k, bs in bins.items():
    m = [sum(b) / len(b) if b else None for b in bs]
    if sum(v is not None for v in m) < 16: continue
    last = next(v for v in m if v is not None)
    series[k] = [round(last := (v if v is not None else last)) for v in m]
ids = sorted(series, key=int)
dead = [k for k in ids if died[stays[k][1]]][:7]; alive = [k for k in ids if not died[stays[k][1]]][:57]
ward = dead + alive; random.Random(64).shuffle(ward)
(OUT / "ward.json").write_text(json.dumps({"signal": "heart rate, bpm, 30 min bins, first 24 h of the ICU stay",
    "beds": [series[k] for k in ward], "alerts": [i for i, k in enumerate(ward) if k in dead]}))
print("ward:", len(ward), "beds,", len(dead), "marked; eligible stays", len(ids))

# ---- genome: a real SPAdes assembly graph, laid out once ----
import networkx as nx
g = nx.Graph(); name = lambda s: re.match(r"NODE_(\d+)_length_(\d+)", s.strip().rstrip(";'"))
for line in open(SRC / "test.fastg"):
    if not line.startswith(">"): continue
    head, _, nb = line[1:].strip().rstrip(";").partition(":")
    a = name(head); g.add_node(int(a[1]), length=int(a[2]))
    for n in filter(None, nb.split(",")):
        b = name(n)
        if b[1] != a[1]: g.add_edge(int(a[1]), int(b[1]))
pos = nx.kamada_kawai_layout(g) if nx.is_connected(g) else nx.spring_layout(g, seed=7, k=1.4 / math.sqrt(len(g)), iterations=400)
xy = np.array([pos[n] for n in g]); xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * .86 + .07
order = list(g)
(OUT / "graph.json").write_text(json.dumps({"nodes": [[round(float(x), 4), round(float(y), 4), g.nodes[n]["length"]] for n, (x, y) in zip(order, xy)],
    "edges": [[order.index(a), order.index(b)] for a, b in g.edges]}))
print("graph:", len(g), "contigs,", g.number_of_edges(), "links,", nx.number_connected_components(g), "components")
