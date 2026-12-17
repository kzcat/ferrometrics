"""ACF / PACF reference values. See tools/gen_fixtures.py."""
import math

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, pacf


def clean(obj):
    """Make values JSON-safe: NaN/inf become null, numpy types become Python."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def series():
    """Deterministic test series shared by all tsa fixture modules."""
    sun = np.asarray(sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"], float)
    macro = sm.datasets.macrodata.load_pandas().data
    rng = np.random.default_rng(42)
    e = rng.normal(size=300)
    ar2 = np.zeros(300)
    for t in range(2, 300):
        ar2[t] = 0.6 * ar2[t - 1] - 0.3 * ar2[t - 2] + e[t]
    rw = np.cumsum(np.random.default_rng(7).normal(size=40))
    return {
        "sunspots": sun,
        "macro_logrgdp": np.log(np.asarray(macro["realgdp"], float)),
        "macro_infl": np.asarray(macro["infl"], float),
        "ar2_seed42": ar2[100:],
        "rw_short": rw,
    }


def cases():
    for sname, x in series().items():
        acf_cases = []
        for adjusted, nlags, alpha, bart in [
            (False, None, None, True),
            (True, 20, None, True),
            (False, 20, 0.05, True),
            (False, 12, 0.10, True),
            (True, 15, 0.05, True),
            (False, 12, 0.05, False),
        ]:
            kw = dict(adjusted=adjusted, nlags=nlags, fft=True, bartlett_confint=bart)
            if alpha is not None:
                a, ci = acf(x, alpha=alpha, **kw)
            else:
                a, ci = acf(x, **kw), None
            acf_cases.append(
                {
                    "adjusted": adjusted,
                    "nlags": nlags,
                    "alpha": alpha,
                    "bartlett_confint": bart,
                    "acf": a,
                    "confint": ci,
                }
            )
        yield f"tsa_acf_{sname}", clean({"x": x, "cases": acf_cases})

        pacf_cases = []
        n = len(x)
        for method in ["ywadjusted", "ywm", "ols", "ols-inefficient", "ols-adjusted"]:
            lag_opts = [(None, None), (12, 0.05)]
            if n <= 100:  # the maximum lag n // 2 is slow for the long series
                lag_opts.append((n // 2, None))
            for nlags, alpha in lag_opts:
                kw = dict(nlags=nlags, method=method)
                if alpha is not None:
                    p, ci = pacf(x, alpha=alpha, **kw)
                else:
                    p, ci = pacf(x, **kw), None
                pacf_cases.append(
                    {"method": method, "nlags": nlags, "alpha": alpha, "pacf": p, "confint": ci}
                )
        # statsmodels' own default method (no `method` argument).
        pacf_cases.append(
            {"method": "default", "nlags": None, "alpha": None, "pacf": pacf(x), "confint": None}
        )
        yield f"tsa_pacf_{sname}", clean({"x": x, "cases": pacf_cases})
