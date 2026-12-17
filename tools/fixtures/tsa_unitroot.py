"""ADF / KPSS / MacKinnon reference values. See tools/gen_fixtures.py."""
import warnings

import numpy as np
from statsmodels.tsa import adfvalues
from statsmodels.tsa.stattools import adfuller, kpss

from fixtures.tsa_acf import clean, series


def adf_cases(x):
    out = []
    for reg in ["c", "ct", "ctt", "n"]:
        for autolag, maxlag in [("AIC", None), ("BIC", None), ("t-stat", None), (None, 5), ("AIC", 8)]:
            r = adfuller(x, maxlag=maxlag, regression=reg, autolag=autolag)
            stat, pval, usedlag, nobs, crit = r[:5]
            out.append(
                {
                    "regression": reg,
                    "autolag": autolag,
                    "maxlag": maxlag,
                    "adfstat": stat,
                    "pvalue": pval,
                    "usedlag": usedlag,
                    "nobs": nobs,
                    "crit": [crit["1%"], crit["5%"], crit["10%"]],
                    "icbest": r[5] if autolag else None,
                }
            )
    return out


def kpss_cases(x):
    out = []
    for reg in ["c", "ct"]:
        for nlags in ["auto", "legacy", 0, 4, 12]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, pval, lags, crit = kpss(x, regression=reg, nlags=nlags)
            out.append(
                {
                    "regression": reg,
                    "nlags": nlags,
                    "stat": stat,
                    "pvalue": pval,
                    "lags": lags,
                    "crit": [crit["10%"], crit["5%"], crit["2.5%"], crit["1%"]],
                }
            )
    return out


def cases():
    for sname, x in series().items():
        yield f"tsa_adfuller_{sname}", clean({"x": x, "cases": adf_cases(x)})
        yield f"tsa_kpss_{sname}", clean({"x": x, "cases": kpss_cases(x)})

    # Seeded stationary / unit-root series that push KPSS to both table ends.
    rng = np.random.default_rng(3)
    yield "tsa_kpss_white_noise", clean({"x": (x := rng.normal(size=120)), "cases": kpss_cases(x)})
    yield "tsa_kpss_random_walk", clean(
        {"x": (x := np.cumsum(rng.normal(size=120))), "cases": kpss_cases(x)}
    )

    # MacKinnon p-value surface and critical values on a dense grid.
    mk = []
    for reg in ["n", "c", "ct", "ctt"]:
        stats = list(np.linspace(-30.0, 6.0, 721))
        for arr in (adfvalues._tau_stars, adfvalues._tau_mins, adfvalues._tau_maxs):
            b = float(arr[reg][0])
            if np.isfinite(b):
                stats += [b - 1e-6, b, b + 1e-6]
        stats = sorted(stats)
        crits = []
        for nobs in [10, 25, 50, 100, 250, 1000, 100000, None]:
            c = adfvalues.mackinnoncrit(N=1, regression=reg, nobs=np.inf if nobs is None else nobs)
            crits.append({"nobs": nobs, "crit": list(c)})
        mk.append(
            {
                "regression": reg,
                "stats": stats,
                "pvalues": [adfvalues.mackinnonp(s, regression=reg, N=1) for s in stats],
                "crits": crits,
            }
        )
    yield "tsa_mackinnon", clean({"cases": mk})
