# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "statsmodels==0.14.6",
#     "numpy==2.4.6",
#     "scipy==1.17.1",
#     "pandas==3.1.2",
#     "patsy==1.0.3",
#     "mpmath==1.4.1",
# ]
# ///
"""Rounding error of statsmodels' GLM HC covariance, against `robust_ref_spread`.

For every non-gray HC0-HC3 case of the given `glm.jsonl` files, refits statsmodels, takes its own
per-observation factors at its own parameters (`hessian_factor`, `score_factor / sqrt(freq_weights)`)
and computes the sandwich `H^-1 (X' diag(s^2) X) H^-1`, `H = -X' diag(h) X`, with 40-digit mpmath:
a high-precision evaluation, on statsmodels' own rounded factors, of what `cov_white_simple`
computes in floating point. The error of each `bse` and `cov_params` entry of statsmodels against
it (relative; for `cov_params` with the floor of `meta.robust_ref_spread_cov`) is set against
that entry's own spread (`meta.robust_ref_spread`, `meta.robust_ref_spread_cov`,
models/genmod.py). Rounding the factors themselves moves this reference by about 4e-16 (seed 302,
index 423: random relative perturbations of 2.2e-16), so the reference measures the linear algebra
only. Evidence for `REF_SPREAD_FACTOR` in tests/differential/genmod.rs; see findings/README.md
(h). Not part of the nightly run:

    uv run tools/differential/glm_sandwich_ref.py <dir>/glm.jsonl [...]
"""
import json
import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "models"))

import statsmodels.api as sm  # noqa: E402

from models.genmod import make_family  # noqa: E402

mp.mp.dps = 40


def arr(v):
    return np.array([[float(x) for x in r] for r in v]) if isinstance(v[0], list) else np.array([float(x) for x in v])


def spec(d):
    if d is None:
        return None
    return {k: (v if k == "name" or isinstance(v, bool) else float(v)) for k, v in d.items()}


def case_error(c):
    inp = c["input"]
    X = arr(inp["x"])
    endog = np.column_stack([arr(inp["successes"]), arr(inp["failures"])]) if "successes" in inp else arr(inp["y"])
    kw = {k: arr(inp[k]) for k in ("offset", "exposure", "freq_weights", "var_weights") if k in inp}
    fit_kw = {"cov_type": inp["cov_type"]}
    if inp["scale"] is not None:
        fit_kw["scale"] = inp["scale"] if inp["scale"] in ("X2", "dev") else float(inp["scale"])
    res = sm.GLM(endog, X, family=make_family(spec(inp["family"]), spec(inp["link"])), **kw).fit(**fit_kw)
    model, p = res.model, res.params
    h = model.hessian_factor(p)
    s = model.score_factor(p) / np.sqrt(model.freq_weights)
    n, k = X.shape
    Xm = [[mp.mpf(v) for v in r] for r in X]
    hm = [mp.mpf(v) for v in h]
    s2 = [mp.mpf(v) ** 2 for v in s]
    H, S = mp.matrix(k, k), mp.matrix(k, k)
    for a in range(k):
        for b in range(a, k):
            H[a, b] = H[b, a] = -mp.fsum(hm[i] * Xm[i][a] * Xm[i][b] for i in range(n))
            S[a, b] = S[b, a] = mp.fsum(s2[i] * Xm[i][a] * Xm[i][b] for i in range(n))
    Hi = H**-1
    C = Hi * S * Hi.T
    ref = np.array([float(mp.sqrt(C[j, j])) if C[j, j] > 0 else np.nan for j in range(k)])
    bse = np.asarray(res.bse, float)
    err = np.abs(bse - ref) / np.abs(ref)
    # every cov_params entry, relative to itself with the floor of `robust_ref_spread_cov`
    cov = np.asarray(res.cov_params(), float)
    cref = np.array([[float(C[a, b]) for b in range(k)] for a in range(k)])
    err_cov = np.abs(cov - cref) / np.maximum(np.abs(cref), 1e-12 * np.abs(cref).max())
    return err, err_cov.ravel(), float(np.linalg.cond(model.hessian(p)))


def summarize(name, pairs):
    """pairs: (error, spread) of every entry of one field over all cases."""
    big = [(e, s) for e, s in pairs if e > 1e-12]
    ratios = sorted(e / s for e, s in big if s > 0)
    print(f"{name}: {len(pairs)} entries, error above 1e-12: {len(big)}, above 1e-7: "
          f"{sum(e > 1e-7 for e, _ in pairs)}; of those above 1e-12, spread 0: {sum(s == 0 for _, s in big)}")
    if ratios:
        print(f"  error / own spread: max {ratios[-1]:.3g}, median {ratios[len(ratios) // 2]:.3g}, "
              f"99th percentile {ratios[int(0.99 * (len(ratios) - 1))]:.3g}")
    print(f"  entries above max(10 * spread, 1e-6), the loosest the harness can allow: "
          f"{sum(e > max(10 * s, 1e-6) for e, s in pairs)}")


def main(paths):
    rows, bse_pairs, cov_pairs = [], [], []
    for path in paths:
        for line in open(path):
            c = json.loads(line)
            if c["expected"] is None or c["input"]["cov_type"] not in ("HC0", "HC1", "HC2", "HC3") or c["meta"].get("gray"):
                continue
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                try:
                    err, err_cov, cond_h = case_error(c)
                except Exception as e:  # noqa: BLE001
                    print(f"seed {c['seed']} index {c['index']}: {type(e).__name__}: {e}", file=sys.stderr)
                    continue
            meta = c["meta"]
            k = len(err)
            s = arr(meta["robust_ref_spread"]) if "robust_ref_spread" in meta else np.full(k, np.nan)
            sc = arr(meta["robust_ref_spread_cov"]).ravel() if "robust_ref_spread_cov" in meta else np.full(k * k, np.nan)
            bse_pairs += [(float(e), float(v)) for e, v in zip(err, s) if np.isfinite(e)]
            cov_pairs += [(float(e), float(v)) for e, v in zip(err_cov, sc) if np.isfinite(e)]
            j = int(np.nanargmax(err))
            rows.append((c["seed"], c["index"], c["kind"], float(err[j]), float(s[j]), cond_h))
    print(f"{len(rows)} cases")
    summarize("bse", bse_pairs)
    summarize("cov_params", cov_pairs)
    for seed, index, kind, err, spread, cond_h in sorted(rows, key=lambda r: -r[3])[:10]:
        print(f"seed {seed} index {index} {kind}: largest bse error {err:.3g}, its spread {spread:.3g}, "
              f"Hessian condition {cond_h:.3g}")


if __name__ == "__main__":
    main(sys.argv[1:])
