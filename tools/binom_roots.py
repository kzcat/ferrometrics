"""The other results of statsmodels' `proportion_confint(..., method="binom_test")`.

statsmodels finds each limit with `scipy.optimize.brentq` and then, when the p-value at the root
is above alpha (`func(root) > 0`), takes a "conservative" step: it bisects 27 times from a point
below the root and returns the point where `func` is negative and closest to 0, which is up to
`(q - bound) / 2**27` below the root. `brentq` stops about 1e-17 from the root, where the sign of
`func` is rounding noise of the p-value (an ulp of alpha is 1e-19 to 1e-17). So which of the two
results statsmodels returns depends on the last bit of scipy's distribution functions, and both
are results of its algorithm. Where `|func(root)| < NOISE` this module reports the result that
the other sign would have given, next to the one statsmodels returned. It is used by
tools/fixtures/stats_proportion.py and tools/differential/models/stats.py.
"""
import statsmodels.stats.proportion as sm_prop
from scipy import optimize

NOISE = 1e-15


def _push_positive(func, val):
    """The point next to `val` (the smallest step of 2**k ulp) where `func` is positive."""
    d = max(abs(val), 1e-300) * 2.0 ** -52
    for _ in range(80):
        for cand in (val + d, val - d):
            if func(cand) > 0:
                return cand
        d *= 2.0
    return val


class _Optimize:
    """Stands in for `scipy.optimize` inside statsmodels.stats.proportion."""

    def __init__(self, force_positive):
        self.force_positive = force_positive
        self.roots = []  # (root, func(root)) in call order

    def brentq(self, func, a, b, **kwargs):
        val, info = optimize.brentq(func, a, b, **kwargs)
        f = float(func(val))
        self.roots.append((float(val), f))
        if self.force_positive and not f > 0:
            val = _push_positive(func, val)
        return val, info


def _run(count, nobs, alpha, force_positive):
    rec = _Optimize(force_positive)
    saved = sm_prop.optimize
    sm_prop.optimize = rec
    try:
        low, upp = sm_prop.proportion_confint(count, nobs, alpha=alpha, method="binom_test")
    finally:
        sm_prop.optimize = saved
    c = int(nobs) - int(count) if int(count) > int(nobs) // 2 else int(count)
    roots = list(rec.roots)
    raw_low = (0.0, None) if c == 0 else roots.pop(0)
    raw_upp = (1.0, None) if c == int(nobs) else roots.pop(0)
    if int(count) > int(nobs) // 2:  # statsmodels solves for nobs - count and flips
        return (float(low), float(upp)), (1.0 - raw_upp[0], 1.0 - raw_low[0]), (raw_upp[1], raw_low[1])
    return (float(low), float(upp)), (raw_low[0], raw_upp[0]), (raw_low[1], raw_upp[1])


def alternatives(count, nobs, alpha):
    """`(low, upp, low_alt, upp_alt)`: statsmodels' interval, and for each limit whose sign at
    the root is within the noise, the other results (a list, empty when the sign is certain).
    Raises what statsmodels raises."""
    (low, upp), (low_root, upp_root), (f_low, f_upp) = _run(count, nobs, alpha, False)
    try:
        (low_c, upp_c), _, _ = _run(count, nobs, alpha, True)
    except Exception:  # noqa: BLE001 - the forced step itself can fail where statsmodels' own run did not
        low_c, upp_c = low, upp
    low_alt, upp_alt = [], []
    if f_low is not None and abs(f_low) < NOISE:
        low_alt = sorted({v for v in (low_root, low_c) if v != low})
    if f_upp is not None and abs(f_upp) < NOISE:
        upp_alt = sorted({v for v in (upp_root, upp_c) if v != upp})
    return low, upp, low_alt, upp_alt
