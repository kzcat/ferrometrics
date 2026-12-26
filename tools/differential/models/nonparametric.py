"""Nonparametric smoothers: LOWESS (statsmodels.nonparametric.smoothers_lowess.lowess)."""
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

from common import draw_n, run_sm


def draw_x(rng, n):
    kind = str(rng.choice(["uniform", "normal", "grid", "ties_int", "ties_round", "cluster", "constant"],
                          p=[0.3, 0.15, 0.1, 0.15, 0.15, 0.1, 0.05]))
    if kind == "uniform":
        x = rng.uniform(-5, 5, n)
    elif kind == "normal":
        x = rng.normal(size=n)
    elif kind == "grid":
        x = np.linspace(0, 10, n)
    elif kind == "ties_int":
        x = rng.integers(0, int(rng.integers(2, max(3, n // 2 + 2))), n).astype(float)
    elif kind == "ties_round":
        x = np.round(rng.normal(size=n) * 3, 1)
    elif kind == "cluster":
        x = np.concatenate([rng.normal(0, 0.1, n - n // 2), rng.normal(5, 1.0, n // 2)])
    else:
        x = np.full(n, float(rng.normal()))
    r = rng.random()
    if r < 0.2:
        x = x * 10.0 ** rng.uniform(-6, 6)
    elif r < 0.3:
        x = x + 10.0 ** rng.uniform(2, 6)  # offset: cancellation in the local fit
    return x, kind


def draw_y(rng, x, n):
    kind = str(rng.choice(["smooth", "outliers", "cauchy", "constant", "line", "steps"],
                          p=[0.45, 0.2, 0.1, 0.05, 0.05, 0.15]))
    span = (float(np.ptp(x)) if n else 0.0) or 1.0
    t = (x - x.min()) / span if n else x
    if kind == "constant":
        return np.full(n, float(rng.normal())), kind
    if kind == "line":
        return 2.0 * x + 1.0, kind
    base = np.sin(6 * t) + t
    if kind == "steps":
        return np.floor(4 * t) + 0.01 * rng.normal(size=n), kind
    noise = rng.standard_cauchy(n) * 0.3 if kind == "cauchy" else 0.3 * rng.normal(size=n)
    y = base + noise
    if kind == "outliers" and n:
        idx = rng.choice(n, size=max(1, n // 20), replace=False)
        y[idx] += rng.choice([-1, 1], size=len(idx)) * rng.uniform(5, 50, size=len(idx))
    return y, kind


def order_dependent(rng, y, x, kw, xvals):
    """Whether the statsmodels result depends on the order of equal `x`.

    numpy's argsort is not stable and its order of ties depends on the CPU; the Rust port uses
    the stable order. The result changes with the order only where a group of ties with different
    y straddles a window edge. Compared: the stable order, the reverse one and two random
    orders within the groups (all through `is_sorted=True`, which does not sort).
    """
    n = len(x)
    if n < 2 or len(np.unique(x)) == n:
        return False
    keep = {k: v for k, v in kw.items() if k not in ("return_sorted", "missing", "is_sorted", "xvals")}
    if xvals is not None:
        xv = np.sort(np.asarray(xvals, float)[np.isfinite(xvals)])
        keep["xvals"] = xv
        keep["is_sorted"] = True
    orders = [np.lexsort((np.arange(n), x)), np.lexsort((-np.arange(n), x)),
              np.lexsort((rng.random(n), x)), np.lexsort((rng.random(n), x))]
    outs = []
    for o in orders:
        res = lowess(y[o], x[o], **({"is_sorted": True} | keep))
        outs.append(res if xvals is not None else res[:, 1])
    ref = np.asarray(outs[0], float)
    for other in outs[1:]:
        other = np.asarray(other, float)
        if not np.array_equal(np.isnan(ref), np.isnan(other)):
            return True
        m = ~np.isnan(ref)
        if not np.allclose(ref[m], other[m], rtol=1e-9, atol=1e-9 * (np.abs(ref[m]).max() if m.any() else 1.0)):
            return True
    return False


def build_lowess(rng, index):
    n = 0 if rng.random() < 0.01 else draw_n(rng, 0, lo_extra=1, hi=400)
    x, xkind = draw_x(rng, n)
    y, ykind = draw_y(rng, x, n)
    span = float(np.ptp(x)) if n else 0.0

    # frac: the default, the ends, random, and frac * n an integer (the 1e-10 rounding)
    r = rng.random()
    if r < 0.35:
        frac = 2.0 / 3.0
    elif r < 0.42:
        frac = float(rng.choice([0.0, 1.0]))
    elif r < 0.55 and n:
        frac = float(rng.integers(1, n + 1)) / n
    elif r < 0.75:
        frac = float(rng.uniform(0.02, 0.3))
    elif r < 0.98:
        frac = float(rng.uniform(0.0, 1.0))
    else:
        frac = float(rng.choice([-0.1, 1.2, np.nan]))  # statsmodels raises
    it = int(rng.choice([3, 3, 3, 0, 1, 2, 5]))
    delta = 0.0
    if rng.random() < 0.3:
        delta = float(rng.choice([0.0, 0.01, 0.05, 0.3, 10.0])) * (span or 1.0)
    divergence = []
    if rng.random() < 0.02:
        delta = float(rng.choice([-1.0, np.nan]))
        divergence.append("lowess rejects a negative or NaN delta (documented)")
    if rng.random() < 0.02:
        it = -int(rng.integers(1, 3))
        divergence.append("lowess rejects a negative it (documented)")

    # xvals
    xvals = None
    if n and rng.random() < 0.3:
        m = int(rng.integers(1, 40))
        lo, hi = float(x.min()) - 0.1 * span, float(x.max()) + 0.1 * span
        xvals = rng.uniform(lo, hi, m)
        if rng.random() < 0.2:
            xvals[:: int(rng.integers(2, 4))] = xvals[0]  # repeats
        if rng.random() < 0.5:
            xvals = np.sort(xvals)
        if rng.random() < 0.15:
            xvals[int(rng.integers(0, m))] = float(rng.choice([np.nan, np.inf, -np.inf]))
        if delta != 0.0 and not divergence and rng.random() < 0.9:
            delta = 0.0  # statsmodels raises for xvals with delta != 0; keep some of those
    # missing values in the data
    missing = str(rng.choice(["drop", "raise", "none"], p=[0.8, 0.08, 0.12]))
    valid = np.ones(n, bool)
    if n and rng.random() < 0.15:
        k = int(rng.integers(1, max(2, n // 6)))
        idx = rng.choice(n, size=min(k, n), replace=False)
        for i in idx:
            which = rng.random()
            bad = float(rng.choice([np.nan, np.inf, -np.inf]))
            if which < 0.5:
                y[i] = bad
            else:
                x[i] = bad
            valid[i] = False
    if n and rng.random() < 0.02:  # everything non-finite
        x[:] = np.nan
        valid[:] = False

    # is_sorted: sort the valid observations, the invalid ones stay where they are
    is_sorted = bool(rng.random() < 0.25)
    if is_sorted and n:
        vi = np.flatnonzero(valid)
        o = vi[np.argsort(x[vi], kind="stable")]
        xs, ys = x.copy(), y.copy()
        xs[vi], ys[vi] = x[o], y[o]
        x, y = xs, ys
        if xvals is not None:
            fin = np.isfinite(xvals)
            xv = xvals.copy()
            xv[fin] = np.sort(xvals[fin])
            xvals = xv
        if rng.random() < 0.08 and valid.sum() > 2 and np.ptp(x[valid]) > 0:
            vi = np.flatnonzero(valid)
            x[vi] = x[vi][::-1]  # descending: not sorted
            y[vi] = y[vi][::-1]
    return_sorted = bool(rng.random() < 0.5)

    kw = {"frac": frac, "it": it, "delta": delta, "is_sorted": is_sorted, "missing": missing,
          "return_sorted": return_sorted}
    inp = {**kw, "endog": y, "exog": x, "xvals": xvals}

    # Input that statsmodels accepts and ferrometrics rejects (documented): decided here from the
    # input alone, independently of the Rust code.
    xin, yin = x[valid], y[valid]
    nonfinite_data = not valid.all()
    if valid.sum() == 0:
        divergence.append("lowess rejects data without a valid observation (documented)")
    if missing == "none" and (nonfinite_data or (xvals is not None and not np.isfinite(xvals).all())):
        divergence.append("lowess rejects non-finite values with missing='none' (documented)")
    if is_sorted:
        if len(xin) > 1 and np.any(np.diff(xin) < 0):
            divergence.append("lowess rejects is_sorted=True for unsorted data (documented)")
        if xvals is not None:
            xv = xvals[np.isfinite(xvals)]
            if len(xv) > 1 and np.any(np.diff(xv) < 0):
                divergence.append("lowess rejects is_sorted=True for unsorted xvals (documented)")
    sm_kw = {**kw, "xvals": xvals}

    def go():
        res = lowess(y, x, **sm_kw)
        res = np.asarray(res, float)
        if res.ndim == 2:
            return {"fitted": res[:, 1], "exog": res[:, 0]}
        return {"fitted": res}

    expected, err = run_sm(go)
    meta = {"n": n, "x": xkind, "y": ykind, "ties": bool(n and len(np.unique(x[valid])) < valid.sum())}
    # The result of a case with ties may depend on numpy's unspecified order of equal x.
    if expected is not None and not is_sorted and valid.sum() > 1:
        dep = run_sm(lambda: {"d": np.asarray(float(order_dependent(rng, yin, xin, sm_kw, xvals)))})[0]
        if dep is not None and float(dep["d"]) == 1.0:
            meta["gray"] = True
            meta["gray_reason"] = "depends on the order of equal exog (numpy's argsort is not stable)"
    return {"kind": f"lowess-{ykind}", "input": inp, "expected": expected, "sm_error": err,
            "meta": meta, "divergence": "; ".join(divergence) or None}


MODELS = {"lowess": build_lowess}
