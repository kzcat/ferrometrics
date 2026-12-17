"""Residual statistics reference values (durbin_watson, jarque_bera, omni_normtest)."""
import numpy as np
from statsmodels.stats.stattools import durbin_watson, jarque_bera, omni_normtest


def norm_case(name, x):
    x = np.asarray(x, float)
    jb, jb_p, skew, kurt = jarque_bera(x)
    omni, omni_p = omni_normtest(x)
    return name, {
        "x": x.tolist(),
        "durbin_watson": float(durbin_watson(x)),
        "jb": float(jb),
        "jb_pvalue": float(jb_p),
        "skew": float(skew),
        "kurtosis": float(kurt),
        "omni": float(omni),
        "omni_pvalue": float(omni_p),
    }


def cases():
    rng = np.random.default_rng(3)
    yield norm_case("stats_stattools_normal", rng.normal(size=100))
    yield norm_case("stats_stattools_skewed", rng.exponential(size=200) - 1.0)
    yield norm_case("stats_stattools_heavy_tails", rng.standard_t(df=4, size=150))
    e = rng.normal(size=120)
    ar = np.zeros(120)
    for t in range(1, 120):
        ar[t] = 0.7 * ar[t - 1] + e[t]
    yield norm_case("stats_stattools_autocorr", ar)
    yield norm_case("stats_stattools_small", rng.normal(size=9))
