import argparse
import json
import sys

from fastbio import __version__
from fastbio.backend import device_info, has_ext
from fastbio.registry import registry


def cmd_info(_):
    d = device_info()
    print(f"fastbio {__version__}")
    print(f"device   {d.name} ({d.backend.value}, {d.arch}, {d.sm_count} CUs)")
    print(f"memory   {d.total_memory / 2**30:.1f} GB")
    print(f"native   {'yes' if has_ext() else 'no'}")
    print(f"kernels  {len(registry)} registered")


def cmd_kernels(args):
    rows = registry.table()
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    w = max(len(r["title"]) for r in rows)
    for r in rows:
        mark = "+" if r["available"] == "True" else "-"
        print(f" {mark} {r['area']:<10} {r['name']:<22} {r['title']:<{w}}")


def cmd_models(args):
    from fastbio.models import supported
    for m in supported(args.area):
        print(f" {m.area:<10} {m.id:<34} {', '.join(m.kernels)}")


def cmd_bench(args):
    from benchmarks.run import main as bench_main
    bench_main(["--kernel", args.kernel, "--iters", str(args.iters)] + (["--json"] if args.json else []))


def main(argv=None):
    p = argparse.ArgumentParser(prog="fastbio")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info").set_defaults(fn=cmd_info)
    k = sub.add_parser("kernels")
    k.add_argument("--json", action="store_true")
    k.set_defaults(fn=cmd_kernels)
    m = sub.add_parser("models")
    m.add_argument("--area", choices=["pathology", "clinical", "genomics", "protein"])
    m.set_defaults(fn=cmd_models)
    b = sub.add_parser("bench")
    b.add_argument("kernel", nargs="?", default="all")
    b.add_argument("--iters", type=int, default=50)
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=cmd_bench)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
