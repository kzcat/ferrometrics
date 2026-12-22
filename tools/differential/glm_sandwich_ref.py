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
"""Rounding error of statsmodels' GLM robust covariance, against `robust_ref_spread`.

For every non-gray HC0-HC3 or HAC case of the given `glm.jsonl` files, refits statsmodels, takes
its own per-observation factors at its own parameters (`hessian_factor`,
`score_factor / sqrt(freq_weights)`) and computes the sandwich `H^-1 S H^-1`,
`H = -X' diag(h) X`, with 40-digit mpmath: a high-precision evaluation, on statsmodels' own rounded
factors, of what `cov_white_simple` (`S = X' diag(s^2) X`) or `cov_hac_simple` (`S` the kernel-
weighted sum of the lagged products of the score rows `u_t = s_t x_t`, times `n / (n - k)` with
`use_correction`) computes in floating point. The error of each `bse` and `cov_params` entry of statsmodels against
it (relative; for `cov_params` with the floor of `meta.robust_ref_spread_cov`) is set against
that entry's own spread (`meta.robust_ref_spread`, `meta.robust_ref_spread_cov`,
models/genmod.py). Rounding the factors themselves moves this reference by about 4e-16 (seed 302,
index 423: random relative perturbations of 2.2e-16), so the reference measures the linear algebra
only. Evidence for `REF_SPREAD_FACTOR` in tests/differential/genmod.rs; see findings/README.md
(h). Not part of the nightly run:

    uv run tools/differential/glm_sandwich_ref.py [--hac] <dir>/glm.jsonl [...]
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
    hac = inp["cov_type"] == "HAC"
    kw_hac = inp.get("cov_kwds") or {}
    if hac:
        if kw_hac.get("kernel", "bartlett") not in ("bartlett", "uniform"):
            raise ValueError(f"kernel {kw_hac['kernel']!r}: only bartlett and uniform (statsmodels' kernel_dict)")
        fit_kw["cov_kwds"] = {"maxlags": kw_hac["maxlags"], "use_correction": kw_hac["use_correction"]}
        if kw_hac.get("kernel") == "uniform":
            fit_kw["cov_kwds"]["kernel"] = "uniform"
    if inp["scale"] is not None:
        fit_kw["scale"] = inp["scale"] if inp["scale"] in ("X2", "dev") else float(inp["scale"])
    res = sm.GLM(endog, X, family=make_family(spec(inp["family"]), spec(inp["link"])), **kw).fit(**fit_kw)
    model, p = res.model, res.params
    h = model.hessian_factor(p)
    s = model.score_factor(p) / np.sqrt(model.freq_weights)
    n, k = X.shape
    Xm = [[mp.mpf(v) for v in r] for r in X]
    hm = [mp.mpf(v) for v in h]
    sm_ = [mp.mpf(v) for v in s]
    u = [[sm_[i] * Xm[i][a] for a in range(k)] for i in range(n)]
    H, S = mp.matrix(k, k), mp.matrix(k, k)
    nlags = kw_hac["maxlags"] if hac else 0
    # Bartlett 1 - l / (nlags + 1) or uniform 1 (`weights_bartlett`, `weights_uniform`)
    wl = [mp.mpf(1) if kw_hac.get("kernel") == "uniform" else 1 - mp.mpf(lag) / (nlags + 1) for lag in range(nlags + 1)]
    for a in range(k):
        for b in range(a, k):
            H[a, b] = H[b, a] = -mp.fsum(hm[i] * Xm[i][a] * Xm[i][b] for i in range(n))
    for a in range(k):
        for b in range(k):
            S[a, b] = mp.fsum(u[i][a] * u[i][b] for i in range(n)) + mp.fsum(
                wl[lag] * mp.fsum(u[i][a] * u[i - lag][b] + u[i - lag][a] * u[i][b] for i in range(lag, n))
                for lag in range(1, nlags + 1))
    Hi = H**-1
    C = Hi * S * Hi.T
    if hac and kw_hac["use_correction"]:
        C *= mp.mpf(n) / (n - k)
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
    # a spread of 1 is a variance that came out negative in a presentation (`robust_ref_spread`)
    below = sorted(e / s for e, s in big if 0 < s < 1)
    if below and len(below) < len(ratios):
        print(f"  without the {len(ratios) - len(below)} entries of spread 1: max {below[-1]:.3g}")
    print(f"  entries above max(10 * spread, 1e-6), the loosest the harness can allow: "
          f"{sum(e > max(10 * s, 1e-6) for e, s in pairs)}, of them compared (10 * spread <= 5%, "
          f"else skipped): {sum(e > max(10 * s, 1e-6) and not 10 * s > 0.05 for e, s in pairs)}")


def main(paths):
    want = ("HAC",) if paths and paths[0] == "--hac" else ("HC0", "HC1", "HC2", "HC3")
    paths = [p for p in paths if p != "--hac"]
    rows, bse_pairs, cov_pairs = [], [], []
    for path in paths:
        for line in open(path):
            c = json.loads(line)
            if c["expected"] is None or c["input"]["cov_type"] not in want or c["meta"].get("gray"):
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
