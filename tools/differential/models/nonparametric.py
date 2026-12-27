"""Nonparametric smoothers: LOWESS (statsmodels.nonparametric.smoothers_lowess.lowess)."""
import numpy as np
from statsmodels.nonparametric import _smoothers_lowess as _sl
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


# A local fit whose positive-weight points all have (nearly) the same x has a weighted variance of x
# that is rounding noise, below the clamp `max(., 1e-12)` of `calculate_y_fit`. The projection weights
# p_j = w_j * (1 + (xval - swx) * (x_j - swx) / sq) then multiply one unit in the last place of the
# weighted mean `swx` by |xval - swx| / 1e-12, and whether `swx` is off by that unit depends on the
# rounding of the robustness weights, that is on the order of the ties (findings (v): seed 20261229
# index 47 gave -1.7e4 for 2.996). `noise_gain` estimates that amplification for a case.
# NOISE_GAIN_MIN: in 1,027 cases with ties (seeds 101 to 106) the smallest gain with a measured spread
# above 1e-9 over 100 orders of the ties was 2.8e-10, and the spread of the cases between 1e-11 and
# 2.8e-10 was at most 4 times the gain; the 116 order-dependent cases with a gain below 1e-11 and
# n <= 40 are order-dependent in 50-digit arithmetic too (findings (s)), so none of them is noise.
NOISE_GAIN_MIN = 1e-11
# Random orders of the ties tried by the order check, in addition to the stable and the reversed one.
# How many orders expose the noise varies from case to case: the share of random orders with a
# spread above 1e-9 was 0.03 to 0.99 in the 32 cases above NOISE_GAIN_MIN where it appeared at all.
# The reversed order and 2 random ones missed a share of 0.28 (index 47) with probability 0.37; 300
# random orders miss a share of 0.03 with probability 1e-4.
N_ORDERS = 2
N_ORDERS_NOISY = 300
# The harness compares the fits no tighter than `meta.lowess_noise` times the largest |fit| (an
# absolute floor, so that a fit near 0 is not held to 1e-7 relative: seed 20261231 index 8 has fits
# of 2.5e-3 and 7.6e-4 among values up to 4, off by 3.6e-10 and 5e-11, relative 1.45e-7). Where the gain
# is at most NOISE_GAIN_MIN it is NOISE_FLOOR_GAIN times the gain, otherwise NOISE_FLOOR_SPREAD times
# the spread of the fits over the orders of the ties tried (both measured, findings (v)).
NOISE_FLOOR_GAIN = 10.0
NOISE_FLOOR_SPREAD = 3.0


def noise_gain(y, x, frac, it, delta, xvals):
    """Largest amplification of one ulp of `swx` over all local fits of `lowess(y, x, ...)`.

    `x` is sorted, `xvals` (sorted, finite) is None unless given. Replays every pass of the Cython
    `_lowess` with its own `update_neighborhood` and `update_indices`; for each local fit it computes
    |xval - swx| * eps * max|x_j| / max(sq, 1e-12) over the points with positive weight, the factor
    by which a rounding error of `swx` changes the projection weights relative to `w_j`.
    """
    y = np.ascontiguousarray(y, float)
    x = np.ascontiguousarray(x, float)
    n = len(x)
    k = max(2, min(int(frac * n + 1e-10), n))
    eps = np.finfo(float).eps
    ones = np.ones(n)
    given = xvals is not None
    if given and len(xvals) == 0:
        return 0.0  # no local fit
    worst = 0.0

    def one_pass(xv, rw):
        nonlocal worst
        out_n = len(xv)
        scratch = np.zeros(out_n)
        i, last, left, right = 0, -1, 0, k
        while True:
            xval = xv[i]
            left, right, radius = _sl.update_neighborhood(x, xval, n, left, right)
            xj = x[left:right]
            w = np.abs(xj - xval) / radius
            w = 1.0 - w * w * w
            w = w * w * w * rw[left:right]
            if np.count_nonzero(w > 1e-12) >= 2:
                w = w / np.sum(w)
                swx = float(np.dot(w, xj))
                sq = float(np.dot(w, (xj - swx) ** 2))
                gain = abs(xval - swx) * eps * np.max(np.abs(xj[w > 0])) / max(sq, 1e-12)
                if not gain <= worst:  # also true for NaN
                    worst = gain
            i, last = _sl.update_indices(xv, scratch, delta, i, out_n, last)
            if last >= out_n - 1:
                break

    rw = ones
    for p in range(it if given else it + 1):
        one_pass(x, rw)
        rw = _sl.lowess(y, x, x, ones, frac=frac, it=p, delta=delta, given_xvals=False)[1]
    if given:
        one_pass(np.ascontiguousarray(xvals, float), rw)
    return worst


def order_dependent(rng, y, x, kw, xvals):
    """Whether the statsmodels result depends on the order of equal `x`, and how far it moves.

    numpy's argsort is not stable and its order of ties depends on the CPU; the Rust port uses
    the stable order. The result changes with the order only where a group of ties with different
    y straddles a window edge (findings (s)), or where a local fit has a weighted variance of x
    that is rounding noise (findings (v)). Compared: the stable order, the reverse one and random
    orders within the groups (all through `is_sorted=True`, which does not sort); N_ORDERS_NOISY
    random orders instead of N_ORDERS when `noise_gain` of the stable order is above NOISE_GAIN_MIN.

    Returns `(dependent, gain, spread)`: `dependent` is True at the first order whose result
    differs from the stable one by more than 1e-9 (`rtol` and `atol` of the largest |fit|);
    `spread` is the largest difference to the stable order over the orders tried, relative to the
    largest |fit| (NaN where the NaN pattern changes).
    """
    n = len(x)
    if n < 2 or len(np.unique(x)) == n:
        return False, 0.0, 0.0
    keep = {k: v for k, v in kw.items() if k not in ("return_sorted", "missing", "is_sorted", "xvals")}
    if xvals is not None:
        xv = np.sort(np.asarray(xvals, float)[np.isfinite(xvals)])
        keep["xvals"] = xv
        keep["is_sorted"] = True
    stable = np.lexsort((np.arange(n), x))
    with np.errstate(all="ignore"):
        gain = noise_gain(y[stable], x[stable], keep["frac"], keep["it"], keep["delta"], keep.get("xvals"))
    n_random = N_ORDERS_NOISY if not gain <= NOISE_GAIN_MIN else N_ORDERS
    orders = [stable, np.lexsort((-np.arange(n), x))]
    orders += [np.lexsort((rng.random(n), x)) for _ in range(n_random)]
    ref = None
    spread = 0.0
    for o in orders:
        res = lowess(y[o], x[o], **({"is_sorted": True} | keep))
        cur = np.asarray(res if xvals is not None else res[:, 1], float)
        if ref is None:
            ref = cur
            continue
        if not np.array_equal(np.isnan(ref), np.isnan(cur)):
            return True, gain, np.nan
        m = ~np.isnan(ref)
        scale = np.abs(ref[m]).max() if m.any() else 1.0
        if not np.allclose(ref[m], cur[m], rtol=1e-9, atol=1e-9 * scale):
            return True, gain, np.nan
        if m.any() and scale > 0:
            spread = max(spread, float(np.abs(cur[m] - ref[m]).max() / scale))
    return False, gain, spread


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
        def check():
            dep, gain, spread = order_dependent(rng, yin, xin, sm_kw, xvals)
            return {"d": np.asarray(float(dep)), "g": np.asarray(gain), "s": np.asarray(spread)}
        out = run_sm(check)[0]
        if out is not None and float(out["d"]) == 1.0:
            meta["gray"] = True
            meta["gray_reason"] = "depends on the order of equal exog (numpy's argsort is not stable; findings (s), (v))"
        elif out is not None and float(out["g"]) > 0.0:
            # The precision of statsmodels' fits relative to their largest |fit|: the harness compares
            # no tighter than this (an absolute floor of `lowess_noise * max|fitted|`, findings (v)).
            gain, spread = float(out["g"]), float(out["s"])
            meta["lowess_noise"] = (NOISE_FLOOR_GAIN * gain if gain <= NOISE_GAIN_MIN
                                    else NOISE_FLOOR_SPREAD * spread)
    return {"kind": f"lowess-{ykind}", "input": inp, "expected": expected, "sm_error": err,
            "meta": meta, "divergence": "; ".join(divergence) or None}


MODELS = {"lowess": build_lowess}
