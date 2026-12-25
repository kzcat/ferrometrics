"""proportion_confint for `beta` and `jeffreys` with a huge `nobs` (issue #70).

For `nobs` from 1e9 to 1e12 and a count of 0 to 5 the limits are of order 1e-12 to 1e-8, and the
upper tail has to be computed without the rounding of `1 - limit`. The values here are
statsmodels' (scipy's `beta.ppf` / `beta.isf`, which are themselves not exact everywhere: see
tools/mp_proportion_large.py, which computes the same limits with mpmath at 100 digits).
"""
import warnings

from statsmodels.stats.proportion import proportion_confint

NOBS = [1e9, 1e10, 1e11, 1e12]
COUNTS = [0, 1, 2, 3, 4, 5]
# 1e-6 puts the upper jeffreys limit at the quantile 1 - 5e-7 of the beta distribution.
ALPHAS = [0.05, 1e-6]
METHODS = ["beta", "jeffreys"]

# (k, n, p) for `binom.cdf(k, n, p)`, a deep upper tail of Beta(k + 1, n - k) at a small p. The
# mpmath values are in the second fixture (tools/mp_proportion_large.py).
CDF_CASES = [
    (0, 1e10, 3e-10), (1, 1e10, 3e-10), (2, 1e10, 1e-9), (5, 1e10, 1e-8), (5, 1e10, 4e-9),
    (3, 1e9, 2e-8), (4, 1e12, 1e-10), (5, 1e12, 3e-11), (20, 1e11, 1e-9), (2, 1e9, 3e-8),
    (7, 3e9, 6e-8), (1, 1e12, 2e-11),
]


def case_list():
    return [(c, n, a, m) for n in NOBS for c in COUNTS for a in ALPHAS for m in METHODS]


def cases():
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for count, nobs, alpha, method in case_list():
            lo, up = proportion_confint(count, nobs, alpha=alpha, method=method)
            out.append({"count": count, "nobs": nobs, "alpha": alpha, "method": method,
                        "low": float(lo), "upp": float(up)})
    yield "stats_proportion_large_nobs", {"confint": out}
