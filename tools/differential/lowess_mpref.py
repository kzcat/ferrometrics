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
"""50-digit reference for lowess cases (triage only; findings (v)).

    uv run tools/differential/lowess_mpref.py <dir>/lowess.jsonl <line-number>

Runs the steps of the Cython `_lowess` of statsmodels 0.14.6 (`_smoothers_lowess.pyx`: the
neighborhood, the tricube weights, the `1e-12` count of positive weights, the local fit with the
clamp `max(sq, 1e-12)`, the median-based bisquare robustness weights, the passes of the wrapper
with and without `xvals`) in mpmath arithmetic at 50 digits, on the valid data in the stable
order of the ties, and prints it next to statsmodels' result for the same stable order
(`is_sorted=True`, no `argsort`) and for numpy's own `argsort` order. Where the first two agree and
the third does not, the third is the order of the ties or rounding noise of statsmodels
(findings (s) and (v)). `delta` must be 0.
"""
import json
import sys

import mpmath as mp
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

mp.mp.dps = 50
ONE = mp.mpf(1)
TOL = mp.mpf("1e-12")


def mp_lowess(x, y, xvals, frac, it):
    """`lowess(y, x, xvals=xvals, is_sorted=True)` (`xvals` None: at `x`), delta 0, in mpmath."""
    n = len(x)
    k = max(2, min(int(frac * n + 1e-10), n))

    def one_pass(xv, rw, given):
        out_n = len(xv)
        yf = [mp.mpf(0)] * out_n
        i, left, right = 0, 0, k
        while True:
            xval = xv[i]
            while right < n and xval > (x[left] + x[right]) / 2:
                left += 1
                right += 1
            radius = max(xval - x[left], x[right - 1] - xval)
            w = [mp.mpf(0)] * n
            ok = False
            if radius != 0:  # statsmodels: 0 / 0 = NaN weights, no regression
                for j in range(left, right):
                    w[j] = (1 - (abs(x[j] - xval) / radius) ** 3) ** 3 * rw[j]
                total = sum(w[left:right])
                ok = sum(1 for j in range(left, right) if w[j] > TOL) >= 2
            if not ok:
                yf[i] = mp.nan if given else y[i]
            else:
                w = [v / total for v in w]
                swx = sum(w[j] * x[j] for j in range(left, right))
                sq = max(sum(w[j] * (x[j] - swx) ** 2 for j in range(left, right)), TOL)
                yf[i] = sum(
                    w[j] * (1 + (xval - swx) * (x[j] - swx) / sq) * y[j] for j in range(left, right)
                )
            # update_indices with delta 0: copy the fit to tied xvals, then step on
            last = i
            for j in range(i + 1, out_n):
                if xv[j] > xv[i]:
                    break
                yf[j] = yf[i]
                last = j
            if last >= out_n - 1:
                return yf
            i = last + 1

    def robustness(yf):
        res = [abs(y[j] - yf[j]) for j in range(n)]
        s = sorted(res)
        med = (s[(n - 1) // 2] + s[n // 2]) / 2
        if med == 0:
            res = [mp.mpf(1) if r > 0 else mp.mpf(0) for r in res]
        else:
            res = [min(r / (6 * med), ONE) for r in res]
        return [(1 - r * r) ** 2 for r in res]

    given = xvals is not None
    rw = [mp.mpf(1)] * n
    for _ in range(it if given else it + 1):
        yf = one_pass(x, rw, False)
        rw = robustness(yf)
    return one_pass(xvals, rw, True) if given else yf


def main(path, line):
    with open(path) as fh:
        for i, text in enumerate(fh, 1):
            if i == line:
                case = json.loads(text)
                break
    inp = case["input"]
    if float(inp["delta"]) != 0.0:
        sys.exit("delta must be 0")
    x = np.array([float(v) for v in inp["exog"]])
    y = np.array([float(v) for v in inp["endog"]])
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    xv = None
    if inp["xvals"] is not None:
        xv = np.array([float(v) for v in inp["xvals"]])
        xv = np.sort(xv[np.isfinite(xv)])
    frac, it = float(inp["frac"]), int(inp["it"])
    kw = {"frac": frac, "it": it, "delta": 0.0}
    if xv is not None:
        kw["xvals"] = xv
    stable = np.argsort(x, kind="stable")
    ref = lowess(y[stable], x[stable], is_sorted=True, **kw)
    ref = ref if xv is not None else ref[:, 1]
    own = lowess(y, x, **kw)  # numpy's argsort
    own = own if xv is not None else own[:, 1]  # return_sorted: the rows are in sorted order
    exact = mp_lowess([mp.mpf(float(v)) for v in x[stable]], [mp.mpf(float(v)) for v in y[stable]],
                      None if xv is None else [mp.mpf(float(v)) for v in xv], frac, it)
    print("position  exact (50 digits)  statsmodels stable order  statsmodels numpy argsort")
    for p, (e, a, b) in enumerate(zip(exact, ref, own)):
        print(p, mp.nstr(e, 17), repr(float(a)), repr(float(b)))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
