"""het_arch reference values (statsmodels.stats.diagnostic.het_arch). See tools/gen_fixtures.py.

Each case records the residual series and a list of calls: `nlags` (None is the default
`min(10, nobs // 5)`), `ddof` and the four returned numbers `lm`, `lm_pvalue`, `fvalue`,
`f_pvalue`. Cases where statsmodels returns NaN (nlags 0, constant squares) are not recorded:
the crate returns an error for them (tests/edge_stats.rs).
"""
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_arch


def call(resid, nlags, ddof):
    lm, lm_p, f, f_p = het_arch(resid, nlags=nlags, ddof=ddof)
    return {"nlags": nlags, "ddof": ddof, "lm": float(lm), "lm_pvalue": float(lm_p),
            "fvalue": float(f), "f_pvalue": float(f_p)}


def case(resid, calls):
    return {"resid": np.asarray(resid, float).tolist(), "calls": [call(resid, nl, dd) for nl, dd in calls]}


def arch_series(rng, n, alpha0=0.2, alpha=(0.4, 0.3)):
    """ARCH(len(alpha)) series: sigma_t^2 = alpha0 + sum_j alpha_j e_{t-j}^2."""
    e = np.zeros(n + 50)
    z = rng.normal(size=n + 50)
    for t in range(len(alpha), n + 50):
        s2 = alpha0 + sum(a * e[t - 1 - j] ** 2 for j, a in enumerate(alpha))
        e[t] = np.sqrt(s2) * z[t]
    return e[50:]


GRID = [(None, 0), (1, 0), (2, 0), (5, 0), (None, 3), (3, 2), (4, 10)]


def cases():
    rng = np.random.default_rng(2026)
    # White noise: no ARCH effect.
    yield "stats_het_arch_white_noise", case(rng.normal(size=200), GRID + [(10, 0), (20, 0)])
    # ARCH(2): the test rejects.
    yield "stats_het_arch_arch2", case(arch_series(rng, 400), GRID + [(10, 0), (15, 1)])
    # Heavy tails (t with 3 df).
    yield "stats_het_arch_t3", case(rng.standard_t(3, size=150), GRID)
    # Short series: the default nlags is min(10, n // 5), here 5 and 2.
    yield "stats_het_arch_short", case(rng.normal(size=26), [(None, 0), (3, 0), (8, 0), (None, 4)])
    yield "stats_het_arch_n10", case(rng.normal(size=10), [(None, 0), (2, 1)])
    # Residuals of a regression, ddof as recommended (number of parameters).
    n = 120
    x = rng.normal(size=(n, 3))
    y = 1.0 + x @ np.array([0.5, -1.0, 2.0]) + (0.5 + np.abs(x[:, 0])) * rng.normal(size=n)
    res = sm.OLS(y, sm.add_constant(x)).fit()
    yield "stats_het_arch_ols_resid", case(res.resid, [(None, 0), (None, 4), (6, 4)])
    # Large and small scales: the statistic does not depend on the scale of the series.
    yield "stats_het_arch_scaled", case(1e6 * rng.normal(size=80), [(None, 0), (4, 0)])
    yield "stats_het_arch_tiny", case(1e-6 * rng.normal(size=80), [(None, 0), (4, 0)])
