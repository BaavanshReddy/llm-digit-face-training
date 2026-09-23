"""Command line: `nnbench run --profile full|smoke`, `nnbench env`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nnbench.data import REPO


def main() -> None:
    ap = argparse.ArgumentParser(prog="nnbench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the benchmark suite")
    r.add_argument("--profile", choices=["full", "smoke"], default="smoke")
    r.add_argument("--out", default=None, help="default: benchmark/results/<profile>")
    sub.add_parser("env", help="print the detected environment and hardware")
    args = ap.parse_args()
    if args.cmd == "env":
        from nnbench.env import capture

        print(json.dumps(capture(), indent=2))
        return
    from nnbench.bench import run

    out = Path(args.out) if args.out else REPO / "benchmark" / "results" / args.profile
    run(args.profile, out)


if __name__ == "__main__":
    main()
