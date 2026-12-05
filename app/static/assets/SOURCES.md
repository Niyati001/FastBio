# Where the run visuals come from

These are real open datasets used to illustrate each workload. They are not the inputs the benchmark timings were recorded on. Rebuild with `python tools/build_real_assets.py <dir>`.

| Visual | File | Source | Licence |
|---|---|---|---|
| Tumor tissue | `tissue_004.png` | TCGA H&E tile `medium-nuclei-score-level2.png` from the histolab test fixtures (github.com/histolab/histolab, `tests/fixtures/tiles/`), resized 512 to 576 px | TCGA images are open access (NIH GDC); histolab is Apache-2.0 |
| Flagged patches | `tissue_004.flags.json` | Computed here: the 144 of 576 patches with the highest hematoxylin density (Ruifrok colour deconvolution). A heuristic, not a model output and not a pathologist annotation | n/a |
| ICU ward | `ward.json` | MIMIC-III Clinical Database Demo v1.4 (Johnson et al., PhysioNet). Heart rate (itemid 211, 220045), first 24 h of 64 ICU stays, 30 min bins. The 7 marked beds are stays that ended in in-hospital death. No identifiers are kept | Open Database License v1.0 |
| Assembly graph | `graph.json` | SPAdes assembly graph `tests/test.fastg` from Bandage (github.com/rrwick/Bandage): 44 contigs, 57 links, laid out with Kamada-Kawai | Bandage is GPL-3.0 |

The MIMIC demo tables were fetched from a GitHub mirror (github.com/dalwari/mimic-iii-clinical-database-demo-1.4). For a citable copy, download them from physionet.org/content/mimiciii-demo/1.4/.
