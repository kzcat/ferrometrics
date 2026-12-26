"""LOWESS: statsmodels.nonparametric.smoothers_lowess.lowess (#114).

One fixture per dataset. Each holds a list of `calls`: the exact input of one call
(`endog`, `exog`, and the keyword arguments that are not the default) and statsmodels' result
(`fitted`, and `exog_out` for the 2-column result of `return_sorted=True`). Inputs (`endog`, `exog`, `xvals`, `frac`, `delta`) are `repr` strings of the doubles, parsed
exactly by Rust; `exog_out` too (it is the sorted input); NaN in an output is `null`.

Ties in `exog`: numpy's `argsort` is not stable, and its order of equal values depends on the
CPU (this machine's AVX-512 sort does not keep the input order even for 10 values). The result
depends on that order only when a group of equal `exog` with different `endog` straddles the
edge of a window. So the data with ties are called through the stable order, which does not
involve `argsort`: `lowess(y[order], x[order], is_sorted=True)` with `order = argsort(x,
kind="stable")`, and the result is scattered back for `return_sorted=False`. The key
`order_dependent` says whether the statsmodels result changes when the order of the ties is
reversed; where it does not, the call is also made the plain way and must agree (the generator
asserts it), so those cases do not depend on the CPU.
"""
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess


def nn(a):
    """NaN to None, recursively, for the JSON of an output."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        return None if np.isnan(a) else float(a)
    return [nn(v) for v in a]


def rp(a):
    """An input as the `repr` strings of its doubles, which Rust parses exactly (serde_json does
    not, to the last bit; x of 1e9 spaced by 1e-3 needs it)."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        return repr(float(a))
    return [rp(v) for v in a]


def opt(k, v):
    return rp(v) if k in ("xvals", "frac", "delta") else v


def record(y, x, kw, res, extra=None):
    out = {"endog": rp(y), "exog": rp(x), "opts": {k: opt(k, v) for k, v in kw.items()}}
    res = np.asarray(res)
    if res.ndim == 2:
        out["exog_out"] = rp(res[:, 0])
        out["fitted"] = nn(res[:, 1])
    else:
        out["fitted"] = nn(res)
    out.update(extra or {})
    return out


def plain(y, x, **kw):
    return record(y, x, kw, lowess(y, x, **kw))


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    assert np.allclose(a[m], b[m], rtol=1e-12, atol=1e-12), (a, b)


def tied(y, x, **kw):
    """A call on data with ties, through the stable order (see the module docstring)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(x)
    order = np.argsort(x, kind="stable")
    rev = np.lexsort((-np.arange(n), x))  # the ties in reverse input order
    sorted_call = lowess(y[order], x[order], is_sorted=True, **{k: v for k, v in kw.items() if k != "return_sorted"})
    rev_call = lowess(y[rev], x[rev], is_sorted=True, **{k: v for k, v in kw.items() if k != "return_sorted"})
    dependent = not np.allclose(sorted_call[:, 1], rev_call[:, 1], rtol=1e-12, atol=1e-12)
    if kw.get("return_sorted", True):
        res = sorted_call
    else:
        res = np.empty(n)
        res[order] = sorted_call[:, 1]
    if not dependent:
        # No argsort order can change the result: the plain call must agree.
        same(res, lowess(y, x, **kw))
    return record(y, x, kw, res, {"order_dependent": bool(dependent)})


def smooth_data(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-6, 6, n)  # unsorted, no ties
    y = np.sin(x) + 0.3 * rng.standard_normal(n)
    return y, x


def cases():
    # 1. Smooth plus noise, unsorted x without ties: the default call and every option.
    y, x = smooth_data(120, 114)
    ys, xs = y[np.argsort(x)], np.sort(x)
    rng_span = float(xs[-1] - xs[0])
    calls = [plain(y, x)]
    for frac in [0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 1.0]:
        calls.append(plain(y, x, frac=frac))
    for it in [0, 1, 2, 5]:
        calls.append(plain(y, x, it=it))
    for delta in [0.0, 0.01 * rng_span, 0.05 * rng_span, 0.3 * rng_span, 100.0]:
        calls.append(plain(y, x, delta=delta))
    calls.append(plain(y, x, frac=0.2, it=0, delta=0.02 * rng_span))
    calls.append(plain(y, x, return_sorted=False))
    calls.append(plain(ys, xs, is_sorted=True))
    calls.append(plain(ys, xs, is_sorted=True, return_sorted=False, delta=0.02 * rng_span))
    calls.append(plain(y, x, missing="none"))
    calls.append(plain(y, x, missing="raise"))
    # missing values: dropped, with the sorted result and in the input order
    yn, xn = y.copy(), x.copy()
    yn[3] = np.nan
    xn[10] = np.nan
    xn[11] = np.inf
    yn[40] = -np.inf
    calls.append(plain(yn, xn))
    calls.append(plain(yn, xn, return_sorted=False))
    calls.append(plain(yn, xn, missing="drop", frac=0.3, it=1))
    # is_sorted with missing values dropped
    ysn, xsn = ys.copy(), xs.copy()
    ysn[5] = np.nan
    xsn[50] = np.nan
    calls.append(plain(ysn, xsn, is_sorted=True, return_sorted=False))
    calls.append(plain(ysn, xsn, is_sorted=True))
    yield "nonparametric_lowess_smooth", {"calls": calls}

    # 2. xvals: unsorted, outside the range, repeated, with NaN, for each `it`.
    xv_sorted = np.linspace(-5, 5, 17)
    xv_mixed = np.array([2.5, -3.0, 0.0, 7.0, -9.0, 2.5, 5.9, -5.9])
    calls = []
    for it in [0, 1, 2, 3, 6]:
        calls.append(plain(y, x, xvals=xv_sorted, it=it))
    for frac in [0.05, 0.3, 1.0]:
        calls.append(plain(y, x, xvals=xv_mixed, frac=frac))
    calls.append(plain(y, x, xvals=xv_mixed))
    calls.append(plain(ys, xs, xvals=np.sort(xv_mixed), is_sorted=True, it=1))
    calls.append(plain(y, x, xvals=xv_mixed, missing="none"))
    xv_nan = np.array([1.0, np.nan, -2.0, np.inf, 0.5])
    calls.append(plain(y, x, xvals=xv_nan))  # NaN put back where xvals was not finite
    calls.append(plain(ys, xs, xvals=np.array([-2.0, 0.5, np.nan]), is_sorted=True))  # dropped, shorter
    calls.append(plain(yn, xn, xvals=xv_mixed))
    calls.append(plain(y, x, xvals=np.array([], dtype=float)))
    calls.append(plain(y, x, xvals=np.array([np.nan, np.nan])))
    # xvals outside a small sample: fewer than two positive weights gives NaN
    calls.append(plain([1.0, 3.0, 2.0], [1.0, 2.0, 3.0], xvals=[0.0, 1.5, 10.0], it=0))
    yield "nonparametric_lowess_xvals", {"calls": calls}

    # 3. Outliers and heavy tails: the robustifying iterations matter.
    rng = np.random.default_rng(1140)
    n = 150
    xo = np.sort(rng.uniform(0, 10, n))
    yo = 0.5 * xo + np.cos(xo) + 0.2 * rng.standard_normal(n)
    yo[[5, 30, 31, 90, 140]] += [15, -12, 20, 30, -25]
    yc = np.cos(xo) + rng.standard_cauchy(n)
    calls = []
    for frac in [0.2, 2.0 / 3.0]:
        for it in [0, 1, 3, 8]:
            calls.append(plain(yo, xo, frac=frac, it=it))
    for it in [0, 3]:
        calls.append(plain(yc, xo, frac=1.0 / 3.0, it=it))
    calls.append(plain(yo, xo, frac=0.2, delta=0.1, return_sorted=False))
    calls.append(plain(yo, xo, frac=0.2, xvals=np.linspace(-1, 11, 25)))
    # exact fit: a median residual of 0 (a line, then a line with a few outliers)
    calls.append(plain(2.0 * xo + 1.0, xo))
    ylin = 2.0 * xo + 1.0
    ylin[[3, 50]] += 5.0
    calls.append(plain(ylin, xo, frac=0.5))
    yield "nonparametric_lowess_outliers", {"calls": calls}

    # 4. Larger n with delta, a smooth curve (the use case of delta).
    rng = np.random.default_rng(1141)
    n = 1000
    xl = rng.uniform(0, 100, n)
    yl = np.sin(xl / 10) * 5 + rng.standard_normal(n)
    calls = [plain(yl, xl, frac=0.1), plain(yl, xl, frac=0.1, delta=1.0), plain(yl, xl, frac=0.05, delta=0.5, it=1)]
    yield "nonparametric_lowess_large", {"calls": calls}

    # 5. Ties in x.
    rng = np.random.default_rng(1142)
    n = 60
    xt = rng.integers(0, 15, n).astype(float)
    yt = 0.3 * xt + np.sin(xt) + 0.5 * rng.standard_normal(n)
    calls = []
    for frac in [0.2, 0.3, 0.5, 2.0 / 3.0, 1.0]:
        for it in [0, 3]:
            calls.append(tied(yt, xt, frac=frac, it=it))
    calls.append(tied(yt, xt, frac=0.3, delta=2.0))
    calls.append(tied(yt, xt, frac=0.3, return_sorted=False))
    # each x value twice with equal y: no order can matter
    xe = np.repeat(np.arange(10, dtype=float), 3)
    ye = np.repeat(np.cos(np.arange(10)), 3)
    calls.append(tied(ye, xe, frac=0.4))
    # a window edge that cuts a tie group of different y (order dependent): the stable order
    xg = np.repeat(np.arange(8, dtype=float), 4)
    yg = np.arange(32, dtype=float) % 5 + 0.1 * np.arange(32)
    calls.append(tied(yg, xg, frac=0.3))
    calls.append(tied(yg[::-1].copy(), xg[::-1].copy(), frac=0.3, it=0))
    # Search (seeded) for samples whose result depends on the order of the ties: the stable
    # order is what the Rust code uses; keep four of them, of different size.
    srch = np.random.default_rng(1143)
    found = 0
    while found < 4:
        m = int(srch.integers(8, 60))
        xs_ = srch.integers(0, int(srch.integers(3, 15)), m).astype(float)
        ys_ = srch.standard_normal(m)
        kw = {"frac": float(srch.uniform(0.1, 1.0)), "it": int(srch.integers(0, 3))}
        call = tied(ys_, xs_, **kw)
        if call["order_dependent"]:
            calls.append(call)
            found += 1
    # xvals with tied xvals: the fit is copied
    kwx = {"xvals": np.array([3.0, 3.0, 7.0, 7.0, 7.0, 20.0]), "frac": 0.5}
    order = np.argsort(xt, kind="stable")
    calls.append(record(yt, xt, kwx, lowess(yt[order], xt[order], is_sorted=True, **kwx)))
    yield "nonparametric_lowess_ties", {"calls": calls}

    # 6. Small samples and degenerate x.
    calls = [
        plain([2.0], [1.0]),
        plain([2.0], [1.0], it=0),
        plain([2.0], [1.0], xvals=[1.0, 2.0]),
        plain([1.0, 3.0], [1.0, 2.0]),
        plain([1.0, 3.0], [1.0, 2.0], xvals=[1.5, 5.0]),
        plain([1.0, 3.0, 2.0], [1.0, 2.0, 3.0]),
        plain([1.0, 3.0, 2.0], [3.0, 1.0, 2.0], return_sorted=False),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], frac=0.0),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], frac=0.34),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], frac=1.0, it=0),
        # integer-valued x, a frac that makes frac * n an integer (the 1e-10 rounding)
        plain(list(np.arange(10.0) ** 2), list(np.arange(10.0)), frac=0.3),
        plain(list(np.arange(10.0) ** 2), list(np.arange(10.0)), frac=0.7),
        # all x equal: no regression is possible, the fit is y itself; with xvals it is NaN
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0] * 6),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0] * 6, it=0),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0] * 6, xvals=[1.0, 2.0]),
        # two distinct x values, several points each
        plain([1.0, 2.0, 3.0, 10.0, 11.0, 12.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], frac=1.0),
        # y constant (zero residuals: the median is 0)
        plain([4.0] * 8, list(np.arange(8.0))),
        # a point at the end with a tiny weight
        plain([1.0, 2.0, 3.0, 4.0, 5.0, 100.0], [0.0, 1.0, 2.0, 3.0, 4.0, 1e6], frac=0.8),
        # delta larger than the range, a delta that skips the last points
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], delta=1.0),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], delta=2.5),
        plain([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], delta=100.0),
        # a huge x scale and an offset
        plain(list(np.sin(np.arange(20.0))), list(1e9 + 1e-3 * np.arange(20.0))),
        plain(list(np.sin(np.arange(20.0))), list(1e-9 * np.arange(20.0)), frac=0.4),
    ]
    yield "nonparametric_lowess_small", {"calls": calls}
