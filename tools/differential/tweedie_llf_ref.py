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
"""Error of statsmodels' Tweedie log-likelihood series, against `meta.wright_bessel_llf_error`.

For every non-gray Tweedie case with `1 < var_power < 2`, no `eql`, and an expected `llf` in the
given `glm.jsonl` files, evaluates the terms `ln Phi(rho, 0; x)` that statsmodels takes from
`scipy.special.wright_bessel` (`Tweedie.loglike_obs`), for every row with `y > 0` and a nonzero
weight, three ways: scipy's, the float64 log-space series of the generator
(`ln_wright_bessel_series` in models/genmod.py) and a 50-digit mpmath sum of the same series.
Prints, over all rows, the largest error of the generator's series against mpmath, and, per case,
statsmodels' error in `llf` (`sum(freq_weights * ln Phi)` with scipy against mpmath) next to the
generator's measurement of it. Lists the cases in which `WRIGHT_BESSEL_ERR_FACTOR` times the
measurement is above the comparison the harness had before (relative 1e-6, or `cond_tol`, of
`|llf| + |llnull|`). Evidence for `wright_bessel_llf_error` and tests/differential/genmod.rs
`WRIGHT_BESSEL_ERR_FACTOR`; see findings/README.md (q). Not part of the nightly run:

    uv run tools/differential/tweedie_llf_ref.py <dir>/glm.jsonl [...]
"""
import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import special

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "models"))

from models.genmod import ln_wright_bessel_series  # noqa: E402

mp.mp.dps = 50
FACTOR = 2.0  # WRIGHT_BESSEL_ERR_FACTOR in tests/differential/genmod.rs


def ln_phi_mp(rho, x):
    rho, lx = mp.mpf(rho), mp.log(mp.mpf(x))
    terms, best, k = [], None, 1
    while True:
        t = k * lx - mp.loggamma(k + 1) - mp.loggamma(rho * k)
        terms.append(t)
        if best is None or t > best:
            best = t
        elif t < best - 130:
            break
        k += 1
    return best + mp.log(mp.fsum(mp.exp(t - best) for t in terms))


def arr(v):
    return np.array([float(x) for x in v])


def main(paths):
    worst_series, cases, loosened = 0.0, 0, []
    for path in paths:
        for line in open(path):
            c = json.loads(line)
            inp, meta, e = c["input"], c["meta"], c["expected"]
            fam = inp["family"]
            if fam["name"] != "tweedie" or fam.get("eql") or meta.get("gray") or e is None or "llf" not in e:
                continue
            p = float(fam["var_power"])
            if not 1.0 < p < 2.0:
                continue
            y = arr(inp["y"])
            n = len(y)
            vw = arr(inp["var_weights"]) if "var_weights" in inp else np.ones(n)
            fw = arr(inp["freq_weights"]) if "freq_weights" in inp else np.ones(n)
            scale = float(e["scale"] if not isinstance(e["scale"], list) else e["scale"][0])
            alpha = (2.0 - p) / (1.0 - p)
            sp_sum, mp_sum = 0.0, mp.mpf(0)
            for i in np.flatnonzero((y > 0) & (fw * vw != 0)):
                sc = scale / vw[i]
                x = ((p - 1.0) * sc / y[i]) ** alpha / ((2.0 - p) * sc)
                ref = ln_phi_mp(-alpha, x)
                ser = ln_wright_bessel_series(-alpha, x)
                worst_series = max(worst_series, abs(float((mp.mpf(ser) - ref) / ref)))
                sp_sum += fw[i] * float(np.log(special.wright_bessel(-alpha, 0.0, x)))
                mp_sum += fw[i] * ref
            cases += 1
            sm_err = abs(float(mp.mpf(sp_sum) - mp_sum))
            measured = float(meta.get("wright_bessel_llf_error", "nan"))
            llf = float(e["llf"] if not isinstance(e["llf"], list) else e["llf"][0])
            lln = e.get("llnull")
            lln = abs(float(lln if not isinstance(lln, list) else lln[0])) if lln is not None else 0.0
            before = max(1e-6, 5e-14 * float(meta["cond"])) * (abs(llf) + lln)
            if FACTOR * measured > before:
                loosened.append((c["seed"], c["index"], sm_err, measured, before))
            if sm_err > 1e-10 or abs(sm_err - measured) > 1e-9 * max(1.0, sm_err):
                print(f"seed {c['seed']} index {c['index']}: statsmodels llf error {sm_err:.3e}, "
                      f"measured {measured:.3e}")
    print(f"{cases} cases; largest error of the generator's series against 50-digit mpmath: "
          f"{worst_series:.2e} (relative to ln Phi)")
    print(f"the rule loosens llf in {len(loosened)} case(s):")
    for s, i, err, m, b in loosened:
        print(f"  seed {s} index {i}: statsmodels error {err:.4e}, measured {m:.4e}, earlier allowance {b:.3e}")


if __name__ == "__main__":
    main(sys.argv[1:])
