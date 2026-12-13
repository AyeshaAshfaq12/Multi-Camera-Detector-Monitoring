"""CLI: python -m mcdm {download,geometry,detect,evaluate,figures,all}."""

from __future__ import annotations

import argparse
import json

from . import data, experiments, figures


def main() -> None:
    ap = argparse.ArgumentParser(prog="mcdm", description=__doc__)
    ap.add_argument("stage", choices=["download", "geometry", "detect", "evaluate", "figures", "all"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--detectors", nargs="+", help="detect only these (default: all in the config)")
    args = ap.parse_args()

    ctx = experiments.Ctx(experiments.load_config(args.config))
    stages = ["download", "geometry", "detect", "evaluate", "figures"] if args.stage == "all" else [args.stage]
    for s in stages:
        if s == "download":
            d = ctx.cfg["dataset"]
            print(f"[download] {data.download(d['url'], d['size_bytes'], ctx.path('data'))}")
        elif s == "geometry":
            res = experiments.geometry_check(ctx)
            print(json.dumps(res, indent=2))
            if not res["passed"]:
                raise SystemExit("Geometry gate failed")
        elif s == "detect":
            experiments.detect(ctx, args.detectors)
        elif s == "evaluate":
            experiments.evaluate(ctx)
        elif s == "figures":
            figures.make_all(ctx)


if __name__ == "__main__":
    main()
