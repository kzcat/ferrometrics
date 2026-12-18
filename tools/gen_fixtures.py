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
"""Generate reference values from Python statsmodels for the Rust tests.

Each module in tools/fixtures/ defines `cases()`, yielding (name, dict) pairs.
Every dict is written to tests/fixtures/<name>.json.

Run all:        uv run tools/gen_fixtures.py
Run one module: uv run tools/gen_fixtures.py regression_ols
"""
import importlib
import json
import sys
from pathlib import Path

import pinned_env

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))


def main(argv):
    env = pinned_env.check()
    OUT.mkdir(parents=True, exist_ok=True)
    names = argv or sorted(p.stem for p in (ROOT / "fixtures").glob("*.py") if p.stem != "__init__")
    for mod_name in names:
        mod = importlib.import_module(f"fixtures.{mod_name}")
        for name, data in mod.cases():
            data = {"statsmodels_version": env["statsmodels"], "environment": env, **data}
            (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
            print("wrote", name)


if __name__ == "__main__":
    main(sys.argv[1:])
