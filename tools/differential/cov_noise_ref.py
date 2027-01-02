# /// script
# requires-python = ">=3.10"
# dependencies = ["mpmath", "numpy"]
# ///
"""Measure the rounding noise of the `cov_params` entries of statsmodels and ferrometrics
against the 60-digit reference of `mpref.py` (triage and threshold measurement only; findings (aa)).

    [COV_NOISE_MAX_N=40] uv run tools/differential/cov_noise_ref.py <dir> <probe-output-prefix> [model ...]

`<dir>/<model>.jsonl` holds the generator's cases; `<prefix><model>.txt` is the output of the
`cov_params_probe` test (`tests/differential/regression.rs`) run on the same directory. For every
full-rank case with a robust covariance and every entry of `cov_params` it prints one line

    model seed index kind n p cond hmax amp_max i j ref sm_err rust_err diff

where `sm_err` and `rust_err` are `|entry - ref| / sqrt(ref_ii * ref_jj)`, the error of the entry
in units of the geometric mean of the two diagonal entries of the reference, and `diff` is
`|rust - sm|` in the same unit (what the harness compares); `amp_max` is
`max_i |y_i| / |e_i|` of the weighted problem (the largest relative rounding error of a residual,
in units of eps).

`COV_NOISE_MAX_N` (default: no limit) skips the cases with a larger `n`: the 60-digit solve of a
GLS case (a Cholesky factor and its inverse of an n x n matrix) takes minutes at n = 140. The
measurement of findings (aa) used `COV_NOISE_MAX_N=40` for `gls` and no limit for `ols` and `wls`.
"""
import json
import os
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpref  # noqa: E402

EPS = 2.0 ** -52


def main(d, prefix, models):
    for model in models:
        rust = {}
        for line in open(f"{prefix}{model}.txt"):
            f = line.split()
            rust[int(f[0])] = [float(v) for v in f[1:]]
        for line in open(Path(d) / f"{model}.jsonl"):
            c = json.loads(line)
            ex = c.get("expected")
            m = c["meta"]
            if ex is None or c.get("sm_error") or m.get("gray") or m.get("rank") != m.get("p"):
                continue
            inp = c["input"]
            if m["n"] > int(os.environ.get("COV_NOISE_MAX_N", "100000")):
                continue  # the 60-digit solve of a large GLS case takes minutes
            if inp["cov_type"] == "nonrobust" or c["index"] not in rust:
                continue
            try:
                r = mpref.reference(c)
            except Exception:  # singular in 60 digits: not a full-rank case
                continue
            k, n, e, y, cov = r["k"], r["n"], r["e"], r["y"], r["cov"]
            if any(not mp.isfinite(cov[i, j]) for i in range(k) for j in range(k)):
                continue
            amp = max((abs(y[i]) / abs(e[i]) if e[i] != 0 else mp.inf) for i in range(n))
            hmax = max(r["H"]) if r["H"] is not None else mp.mpf(0)
            sm = ex["cov_params"]
            sm = [v for row in sm for v in row] if isinstance(sm[0], list) else sm
            for i in range(k):
                for j in range(k):
                    ref = cov[i, j]
                    scale = mp.sqrt(cov[i, i] * cov[j, j])
                    if scale == 0:
                        continue
                    es = abs(mp.mpf(sm[i * k + j]) - ref) / scale
                    er = abs(mp.mpf(rust[c["index"]][i * k + j]) - ref) / scale
                    df = abs(mp.mpf(rust[c["index"]][i * k + j]) - mp.mpf(sm[i * k + j])) / scale
                    print(model, c["seed"], c["index"], c["kind"], n, k, m["cond"],
                          mp.nstr(hmax, 17), mp.nstr(amp, 6), i, j, mp.nstr(ref, 6),
                          mp.nstr(es, 6), mp.nstr(er, 6), mp.nstr(df, 6))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["ols", "wls", "gls"])
