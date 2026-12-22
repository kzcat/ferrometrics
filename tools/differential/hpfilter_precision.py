# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "statsmodels==0.14.6",
#     "numpy==2.4.6",
#     "scipy==1.17.1",
#     "pandas==3.1.2",
#     "patsy==1.0.3",
#     "mpmath==1.3.0",
# ]
# ///
"""How far statsmodels' hpfilter is from the exact answer, by lamb.

statsmodels solves (I + lamb K'K) trend = x with scipy's sparse LU. The condition number of
the matrix is about 1 + 16 lamb, so for a large lamb the result loses digits. This script
solves the same system in 60-digit arithmetic (mpmath, banded elimination without pivoting;
the matrix is symmetric positive definite) and prints the relative error of statsmodels'
trend and cycle, in the 2-norm of the whole vector, for the series of the parity fixtures.
It is a triage tool, not part of the tests; `tests/parity_tsa_filters.rs` quotes its output
next to the tolerance for a very large lamb.

    uv run tools/differential/hpfilter_precision.py            # the table
    uv run tools/differential/hpfilter_precision.py --json F   # also write x, lamb, trends to F
"""
import argparse
import json
import sys
from pathlib import Path

import mpmath
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter

mpmath.mp.dps = 60

LAMBS = [6.25, 1600.0, 129600.0, 1e6, 1e8, 1e10, 1e12, 1e14, 1e16]


def exact(x, lamb):
    """Trend of the HP filter in 60 digits: symmetric pentadiagonal Gaussian elimination."""
    n = len(x)
    lam = mpmath.mpf(float(lamb))
    d = [mpmath.mpf(1)] * n
    e = [mpmath.mpf(0)] * n
    f = [mpmath.mpf(0)] * n
    for r in range(n - 2):
        d[r] += lam
        d[r + 1] += 4 * lam
        d[r + 2] += lam
        e[r] -= 2 * lam
        e[r + 1] -= 2 * lam
        f[r] += lam
    t = [mpmath.mpf(float(v)) for v in x]
    for i in range(n - 1):
        m1 = e[i] / d[i]
        d[i + 1] -= m1 * e[i]
        t[i + 1] -= m1 * t[i]
        if i + 2 < n:
            e[i + 1] -= m1 * f[i]
            m2 = f[i] / d[i]
            d[i + 2] -= m2 * f[i]
            t[i + 2] -= m2 * t[i]
    t[n - 1] /= d[n - 1]
    t[n - 2] = (t[n - 2] - e[n - 2] * t[n - 1]) / d[n - 2]
    for i in range(n - 3, -1, -1):
        t[i] = (t[i] - e[i] * t[i + 1] - f[i] * t[i + 2]) / d[i]
    return t


def rel2(approx, ref):
    """2-norm of (approx - ref) over the 2-norm of ref, ref in mpmath."""
    num = mpmath.sqrt(sum((mpmath.mpf(float(a)) - r) ** 2 for a, r in zip(approx, ref)))
    den = mpmath.sqrt(sum(r ** 2 for r in ref))
    return float(num / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    macro = sm.datasets.macrodata.load_pandas().data
    rng = np.random.default_rng(3)
    series = {
        "realgdp": np.asarray(macro["realgdp"], float),
        "rw100": np.cumsum(rng.normal(size=100)),
    }
    out = []
    print(f"{'series':8} {'lamb':>8} {'trend err (statsmodels)':>24} {'cycle err (statsmodels)':>24}")
    for name, x in series.items():
        for lamb in LAMBS:
            cycle, trend = hpfilter(x, lamb)
            ex_t = exact(x, lamb)
            ex_c = [mpmath.mpf(float(v)) - t for v, t in zip(x, ex_t)]
            print(f"{name:8} {lamb:8.2e} {rel2(trend, ex_t):24.3e} {rel2(cycle, ex_c):24.3e}")
            out.append({"series": name, "x": x.tolist(), "lamb": lamb, "sm_trend": trend.tolist(),
                        "mp_trend": [mpmath.nstr(v, 40) for v in ex_t]})
    if args.json:
        Path(args.json).write_text(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
