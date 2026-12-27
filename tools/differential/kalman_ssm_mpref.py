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
"""High-precision Kalman filter of statsmodels' own state-space matrices, for ARIMA and SARIMAX
cases of the differential harness with any trend, exog, integration and missing values, started
from statsmodels' default initialization (approximate diffuse states with prior variance 1e6, plus
its stationary block). Triage only (issue #132, findings/README.md (u)); `kalman_mpref.py` is the
exactly initialized reference for models without trend, integration or missing values.

The matrices are statsmodels' float64 ones at the case's parameters (`model.update(params)`);
from there everything runs in mpmath. The filter is statsmodels' conventional one: a missing
observation skips the update (term 0), and a time-invariant model (statsmodels'
`ssm.time_invariant`) freezes the predicted covariance and F once the sum of squared changes of
the predicted covariance is below 1e-19, not at a period whose own or previous observation is
missing, and a missing observation resets it (as `kalman_filter` in src/tsa/statespace.rs
describes). Without the shortcut such a reference differs from both float filters by 1e-3 to 1e-2
from the converged period on (findings (n)).

    uv run tools/differential/kalman_ssm_mpref.py CASES.jsonl [INDEX ...] [--dps 100]

For each case (all, or those with the given `index`) with statsmodels parameters, prints one JSON
line: `burn`, the periods after the burn-in that the generator's `diffuse_init_differences` leaves
out (`late_diffuse`), the generator's measurement `R` of the log-likelihood terms and residuals,
and the true error `T` of statsmodels' approximate filter against this reference over the same
periods (`T_late`: over the periods left out).
"""
import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import tsa  # noqa: E402


def floats(v):
    return np.array([[float(u) for u in r] for r in v]) if isinstance(v[0], list) else np.array([float(u) for u in v])


def maker(inp, x):
    """The model the generator builds for this input (`build_sarimax` in models/tsa.py)."""
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    exog = floats(inp["exog"]) if inp.get("exog") else None
    if inp["cls"] == "ARIMA":
        return lambda: ARIMA(x, exog=exog, order=inp["order"], seasonal_order=inp["seasonal_order"],
                             trend=inp["trend"], concentrate_scale=inp["concentrate_scale"])
    return lambda: SARIMAX(x, exog=exog, order=inp["order"], seasonal_order=inp["seasonal_order"],
                           trend=inp["trend"], concentrate_scale=inp["concentrate_scale"],
                           enforce_stationarity=inp["enforce"], enforce_invertibility=inp["enforce"])


def _mat(a):
    return mp.matrix([[mp.mpf(float(v)) for v in row] for row in np.atleast_2d(a)])


def reference(model, params, x):
    """Log-likelihood terms and residuals (None where missing) of the approximate diffuse model,
    in mpmath at the current precision."""
    model.update(params)
    ssm = model.ssm
    mean, diffuse_cov, stationary_cov = ssm.initialization(model=ssm)

    def at(name, t):
        a = np.asarray(getattr(ssm, name))
        if a.ndim == 2:
            return a[:, t if a.shape[1] > 1 else 0]
        return a[:, :, t if a.shape[2] > 1 else 0]

    time_invariant = bool(ssm.time_invariant)
    a = mp.matrix([mp.mpf(float(v)) for v in mean])
    P = _mat(stationary_cov) + mp.mpf(float(ssm.initial_variance)) * _mat(diffuse_cov)
    m = P.rows
    llf, resid, cache = [], [], {}
    converged, prev_missing = None, False
    for t in range(len(x)):
        key = 0 if time_invariant else t
        if key not in cache:
            R = _mat(at("selection", t))
            cache[key] = (_mat(at("design", t)), _mat(at("transition", t)), R * _mat(at("state_cov", t)) * R.T,
                          mp.mpf(float(at("obs_intercept", t)[0])),
                          mp.matrix([mp.mpf(float(v)) for v in at("state_intercept", t)]),
                          mp.mpf(float(at("obs_cov", t)[0, 0])))
        Z, T, RQR, d, c, H = cache[key]
        missing = bool(np.isnan(x[t]))
        if missing:
            converged = None
        pz = P * Z.T
        f = (Z * pz)[0, 0] + H if converged is None else converged[0]
        if missing:
            llf.append(mp.mpf(0))
            resid.append(None)
        else:
            v = mp.mpf(float(x[t])) - (Z * a)[0, 0] - d
            resid.append(v)
            llf.append(-(mp.log(2 * mp.pi) + mp.log(f) + v * v / f) / 2)
            a = a + pz * (v / f)
        a = T * a + c
        if converged is not None:
            P_next = converged[1]
        else:
            P_next = T * (P if missing else P - pz * pz.T / f) * T.T + RQR
        if time_invariant and converged is None and not missing and not prev_missing and t >= 1:
            ss = mp.fsum((P[i, j] - P_next[i, j]) ** 2 for i in range(m) for j in range(m))
            if ss < mp.mpf("1e-19"):
                converged = (f, P.copy())
        P = P_next
        prev_missing = missing
    return llf, resid


def check(case):
    inp = case["input"]
    x, params = floats(inp["x"]), floats(inp["sm_params"])
    mk = maker(inp, x)
    exog_future = floats(inp["exog_future"]) if inp.get("exog_future") else None
    out = tsa.diffuse_init_differences(mk, params, int(inp["steps"]), exog_future)
    keep = np.ones(len(x), dtype=bool)
    keep[: out["burn"]] = False
    keep[out["late_diffuse"]] = False
    llf, resid = reference(mk(), params, x)
    res = mk().filter(params, cov_type="none")
    sm_llf, sm_resid = np.asarray(res.llf_obs, float), np.ravel(np.asarray(res.resid, float))

    def rel(t):
        return abs(sm_llf[t] - float(llf[t])) / max(abs(float(llf[t])), 1.0)

    observed = [t for t in range(len(x)) if resid[t] is not None]
    return {
        "model": case["model"], "seed": case["seed"], "index": case["index"],
        "burn": out["burn"], "nobs_diffuse": out["nobs_diffuse"], "late_diffuse": out["late_diffuse"],
        "R": out["R"]["loglikeobs"], "T": max((rel(t) for t in observed if keep[t]), default=0.0),
        "R_resid": out["R"]["resid"],
        "T_resid": max((abs(sm_resid[t] - float(resid[t])) for t in observed if keep[t]), default=0.0),
        "T_late": max((rel(t) for t in out["late_diffuse"] if resid[t] is not None), default=0.0),
    }


def main():
    args = sys.argv[1:]
    mp.mp.dps = 100
    if "--dps" in args:
        i = args.index("--dps")
        mp.mp.dps = int(args[i + 1])
        del args[i : i + 2]
    path, wanted = args[0], {int(a) for a in args[1:]}
    for line in open(path):
        case = json.loads(line)
        if wanted and case["index"] not in wanted:
            continue
        if "sm_params" not in case["input"]:
            continue
        print(json.dumps(check(case)), flush=True)


if __name__ == "__main__":
    main()
