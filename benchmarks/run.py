import argparse
import json
import statistics
import sys

import torch

from fastbio.backend import device_info
from benchmarks.cases import CASES


def timeit(fn, iters: int, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


@torch.no_grad()
def run(names, iters):
    rows = []
    for name in names:
        ref, fast = CASES[name]()
        t_fast = timeit(fast, iters)
        t_ref = timeit(ref, iters) if ref is not None else float("nan")
        rows.append({
            "kernel": name,
            "pytorch_ms": round(t_ref, 3),
            "fastbio_ms": round(t_fast, 3),
            "speedup": round(t_ref / t_fast, 2) if ref is not None else None,
        })
        torch.cuda.empty_cache()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", default="all")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    names = list(CASES) if a.kernel == "all" else a.kernel.split(",")
    rows = run(names, a.iters)
    d = device_info()
    if a.json:
        print(json.dumps({"device": d.name, "arch": d.arch, "results": rows}, indent=2))
        return
    print(f"{d.name} ({d.arch})")
    print(f"{'kernel':<24}{'pytorch ms':>12}{'fastbio ms':>12}{'speedup':>10}")
    for r in rows:
        sp = f"{r['speedup']:.2f}x" if r["speedup"] else "-"
        print(f"{r['kernel']:<24}{r['pytorch_ms']:>12}{r['fastbio_ms']:>12}{sp:>10}")


if __name__ == "__main__":
    sys.exit(main())
