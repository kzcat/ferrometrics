# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "statsmodels==0.14.6",
#     "numpy==2.4.6",
#     "scipy==1.17.1",
#     "pandas==3.1.2",
#     "patsy==1.0.3",
# ]
# ///
"""Randomized differential-testing input generator (see README.md).

    uv run tools/differential/gen.py --seed 1 --cases 200 --out /tmp/diff
    uv run tools/differential/gen.py --seed 1 --models ols,wls --only-index 17 --out /tmp/repro

Writes `<out>/<model>.jsonl` (one case per line; format in common.py). A case is
a pure function of (seed, model, index), so `--only-index` reproduces it.
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "models"))
sys.path.insert(0, str(HERE.parent))

import pinned_env  # noqa: E402

from common import Skip, case_rng, enc, nonfinite_fields  # noqa: E402

AREAS = ["regression", "genmod", "discrete", "stats", "tsa", "formula", "nonparametric"]
MAX_REDRAWS = 20
ENV = pinned_env.check()


def load_models():
    models = {}
    for area in AREAS:
        if not (HERE / "models" / f"{area}.py").exists():
            continue
        mod = importlib.import_module(f"models.{area}")
        for name, fn in mod.MODELS.items():
            models[name] = fn
    return models


def make_case(fn, seed, model, index):
    for attempt in range(MAX_REDRAWS):
        rng = case_rng(seed, model, index + 1_000_003 * attempt)
        try:
            case = fn(rng, index)
        except Skip:
            continue
        case.setdefault("meta", {})["attempt"] = attempt
        return case
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cases", type=int, default=100, help="cases per model")
    ap.add_argument("--out", default=None, help="output directory (not committed)")
    ap.add_argument("--models", default="", help="comma-separated model names (default: all)")
    ap.add_argument("--only-index", type=int, default=None, help="generate just this case index")
    ap.add_argument("--list", action="store_true", help="list model names and exit")
    args = ap.parse_args(argv)

    models = load_models()
    if args.list:
        print("\n".join(sorted(models)))
        return
    if args.seed is None or args.out is None:
        ap.error("--seed and --out are required")
    names = [m for m in args.models.split(",") if m] or sorted(models)
    unknown = [m for m in names if m not in models]
    if unknown:
        sys.exit(f"unknown model(s) {unknown}; known: {sorted(models)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.time()
        idxs = [args.only_index] if args.only_index is not None else range(args.cases)
        n_err = n_nonfinite = n_written = 0
        with open(out / f"{name}.jsonl", "w") as fh:
            for i in idxs:
                case = make_case(models[name], args.seed, name, i)
                if case is None:
                    continue
                if case.get("sm_error"):
                    n_err += 1
                elif case.get("expected") and nonfinite_fields(case["expected"]):
                    n_nonfinite += 1
                line = {
                    "model": name, "seed": args.seed, "index": i,
                    "statsmodels": ENV["statsmodels"],
                    "environment": ENV,
                    "kind": case.get("kind", ""), "input": case["input"],
                    "expected": case.get("expected"), "sm_error": case.get("sm_error"),
                    "divergence": case.get("divergence"), "meta": case.get("meta", {}),
                }
                fh.write(json.dumps(enc(line), separators=(",", ":")) + "\n")
                n_written += 1
        print(f"{name}: {n_written} cases, {n_err} statsmodels errors, {n_nonfinite} non-finite "
              f"({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
