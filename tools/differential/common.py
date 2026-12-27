"""Shared helpers for the differential-testing generator (see README.md).

Case line format (one JSON object per line, one file per model):

    {"model": "ols", "seed": 1, "index": 17, "kind": "hc3",
     "input": {...}, "expected": {...} | null, "sm_error": "..." | null,
     "divergence": "..." | null, "meta": {...}}

* Every float anywhere in `input`, `expected` and `meta` is written as a STRING
  produced by `repr(float)` ("0.1", "nan", "inf", "-inf", "1e-06"). serde_json
  does not parse decimal floats exactly (it can be 1 ulp off), which would break
  exactly collinear designs, and JSON has no NaN/inf. Rust parses the strings
  with `str::parse::<f64>`, which is exact. Integers and booleans stay JSON.
* `expected` is a flat dict `field -> float | [float] | [[float]]` of statsmodels
  results. `null` means statsmodels raised (see `sm_error`).
* `divergence` is set by the generator when ferrometrics is documented to behave
  differently on this input (for example it rejects zero WLS weights). Rust must
  then return `Err`; it is counted as a documented divergence, not a mismatch.
* `meta.err_ok` (a reason string) marks inputs where statsmodels returns arbitrary
  numbers (for example `inv` of a singular Hessian) and ferrometrics may return
  `Err`; an `Err` is then counted as documented, and an `Ok` is compared as gray.
* `meta.gray` marks inputs whose answer depends on a rank cut-off (singular
  value ratio close to the pinv/matrix_rank tolerance). Mismatches there are
  reported but do not fail the run.
"""
import json
import math
import warnings
import zlib

import numpy as np


# ---------------------------------------------------------------- encoding
def enc(x):
    """Recursively encode floats as repr strings (see module docstring)."""
    if isinstance(x, (np.ndarray,)):
        return enc(x.tolist())
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [enc(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    return x


def case_rng(seed, model, index):
    """Deterministic generator for one case: reproducible from (seed, model, index)."""
    return np.random.default_rng([int(seed), zlib.crc32(model.encode()), int(index)])


# ---------------------------------------------------------------- statsmodels runner
class Skip(Exception):
    """Raised by a case builder to discard the draw and let the driver redraw."""


def run_sm(fn):
    """Run `fn()` (returns a dict of fields). Returns (fields, error_string).

    Warnings are silenced: statsmodels warns about everything we deliberately feed it.
    Any exception is recorded as `sm_error` so the Rust side can be checked to
    return `Err` (or a defined result) on the same input.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            try:
                out = fn()
            except Skip:
                raise
            except Exception as e:  # noqa: BLE001 - recording any statsmodels failure is the point
                return None, f"{type(e).__name__}: {str(e)[:300]}"
    return out, None


def collect_fields(getters):
    """Evaluate `{name: callable}` one by one.

    A statsmodels property that raises (for example `fvalue` of a robust fit whose
    covariance is NaN) is recorded as NaN, and the message goes to the returned
    `errors` dict (stored in `meta.sm_field_errors`).
    """
    out, errors = {}, {}
    for name, fn in getters.items():
        try:
            out[name] = np.asarray(fn(), dtype=float)
        except Exception as e:  # noqa: BLE001
            out[name] = np.asarray(float("nan"))
            errors[name] = f"{type(e).__name__}: {str(e)[:160]}"
    return out, errors


def nonfinite_fields(fields):
    """Names of expected fields containing NaN/inf."""
    bad = []
    for k, v in fields.items():
        a = np.asarray(v, dtype=float)
        if not np.all(np.isfinite(a)):
            bad.append(k)
    return bad


# ---------------------------------------------------------------- random sizes
def log_uniform_int(rng, lo, hi):
    return int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))


def draw_n(rng, k, lo_extra=2, hi=2000):
    """Sample size from tiny (k + 2) to `hi`, log-uniform with extra mass at the small end."""
    lo = k + lo_extra
    if rng.random() < 0.15:
        return int(rng.integers(lo, lo + 4))
    return max(lo, log_uniform_int(rng, lo, max(lo + 1, hi)))


# ---------------------------------------------------------------- random columns
HEAVY = ("t1.5", "t3", "lognormal", "cauchy")


def draw_column(rng, n, dist):
    if dist == "normal":
        return rng.normal(size=n)
    if dist == "uniform":
        return rng.uniform(-1, 1, size=n)
    if dist == "t3":
        return rng.standard_t(3, size=n)
    if dist == "t1.5":
        return rng.standard_t(1.5, size=n)
    if dist == "cauchy":
        return rng.standard_cauchy(size=n)
    if dist == "lognormal":
        return rng.lognormal(0.0, 1.0, size=n)
    if dist == "int":
        return rng.poisson(5.0, size=n).astype(float)
    if dist == "binary":
        return (rng.random(n) < rng.uniform(0.1, 0.9)).astype(float)
    if dist == "skew":
        return rng.exponential(1.0, size=n)
    raise ValueError(dist)


ALL_DISTS = ("normal", "uniform", "t3", "t1.5", "cauchy", "lognormal", "int", "binary", "skew")
LIGHT_DISTS = ("normal", "normal", "uniform", "int", "binary", "skew", "t3", "lognormal")


def make_design(rng, n, p, *, const=None, collinear=None, scales=None, dists=None, outliers=None):
    """Random design matrix `X` (n x p) plus a dict of tags describing what was done.

    const:     'explicit' | 'none' | 'implicit' (full dummy set, p >= 2, n >= 2)
    collinear: 'none' | 'dup' | 'int' (exact integer combination) | 'near' (relative
               perturbation 1e-9..1e-3) | 'fp' (floating-point combination, exact
               up to rounding noise)
    scales:    'unit' | 'mixed' (column scales 2**k or 10**k with |k| up to 6 decades) | 'extreme'
    """
    tags = {}
    if const is None:
        const = rng.choice(["explicit", "explicit", "none", "implicit"], p=[0.45, 0.2, 0.2, 0.15])
    if collinear is None:
        collinear = rng.choice(["none", "dup", "int", "near", "fp"], p=[0.5, 0.1, 0.1, 0.2, 0.1])
    if scales is None:
        scales = rng.choice(["unit", "mixed", "extreme"], p=[0.5, 0.3, 0.2])
    if outliers is None:
        outliers = rng.random() < 0.15
    if const == "implicit" and (p < 2 or n < 2):
        const = "explicit"
    if p == 1 and collinear != "none":
        collinear = "none"
    heavy_tails = rng.random() < 0.25
    pool = ALL_DISTS if heavy_tails else LIGHT_DISTS
    cols = []
    if const == "explicit":
        cols.append(np.ones(n))
        free = p - 1
    elif const == "implicit":
        m = int(rng.integers(2, min(p, 5, n) + 1))
        labels = np.concatenate([np.arange(m), rng.integers(0, m, size=max(0, n - m))])
        rng.shuffle(labels)
        for j in range(m):
            cols.append((labels == j).astype(float))
        free = p - m
    else:
        free = p
    for _ in range(max(free, 0)):
        cols.append(draw_column(rng, n, str(rng.choice(pool))))
    # protected columns (constant, dummies) are never overwritten or rescaled
    protected = set()
    if const == "explicit":
        protected = {0}
    elif const == "implicit":
        protected = set(range(len(cols) - max(free, 0)))
    free_idx = [j for j in range(len(cols)) if j not in protected]
    if collinear != "none" and len(cols) >= 2 and free_idx:
        tgt = free_idx[-1]
        srcs = [j for j in range(len(cols)) if j != tgt]
        a = int(rng.choice(srcs))
        b = int(rng.choice(srcs))
        if collinear == "dup":
            cols[tgt] = cols[a] * float(2.0 ** int(rng.integers(-3, 4)))
        elif collinear == "int":
            # integer-valued columns and integer coefficients: exact in floating point
            ca, cb = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
            for j in {a, b}:
                if j not in protected:
                    cols[j] = np.round(cols[j] * 4)
            cols[tgt] = ca * cols[a] + cb * cols[b] + int(rng.integers(-2, 3))
        elif collinear == "near":
            lin = float(rng.normal()) * cols[a] + float(rng.normal()) * cols[b]
            delta = 10.0 ** rng.uniform(-9, -3)
            cols[tgt] = lin + delta * (float(np.std(lin)) or 1.0) * rng.normal(size=n)
            tags["near_delta"] = delta
        else:  # fp: collinear up to rounding noise
            cols[tgt] = float(rng.normal()) * cols[a] + float(rng.normal()) * cols[b]
    else:
        collinear = "none"
    X = np.column_stack(cols) if cols else np.zeros((n, 0))
    X = X[:, :p] if X.shape[1] >= p else X
    if outliers and X.shape[1] > 0:
        j = int(rng.integers(0, X.shape[1]))
        if j not in protected:
            idx = rng.choice(n, size=max(1, n // 50 + 1), replace=False)
            X[idx, j] *= float(rng.choice([10.0, 100.0, 1e3]))
        tags["x_outliers"] = True
    # column scaling
    exact_rel = collinear in ("dup", "int", "fp")
    if scales != "unit":
        span = 3 if scales == "mixed" else 6
        for j in range(X.shape[1]):
            if j in protected and (const == "implicit" or rng.random() < 0.7):
                continue  # dummies stay unscaled so the implicit constant stays exact
            k = int(rng.integers(-span, span + 1))
            # powers of two keep exact collinearity exact; decades otherwise
            X[:, j] *= 2.0 ** int(round(k * 3.32)) if exact_rel else 10.0 ** k
    tags.update(const=str(const), collinear=str(collinear), scales=str(scales))
    return X, tags


def design_info(Xw):
    """Conditioning of a (whitened) design as seen by pinv-based least squares.

    Returns dict(rank, cond, gray). `cond` is the ratio of the largest to the
    smallest singular value above the pinv cut-off (1e-15 * max, what both
    statsmodels and ferrometrics use); `gray` is True if some singular value sits
    in the band where statsmodels' `matrix_rank` and `pinv` cut-offs and rounding
    noise decide the rank (see module docstring).
    """
    Xw = np.asarray(Xw, float)
    if Xw.size == 0 or not np.all(np.isfinite(Xw)):
        return {"rank": 0, "cond": float("inf"), "gray": True}
    s = np.linalg.svd(Xw, compute_uv=False)
    smax = s.max()
    if smax == 0:
        return {"rank": 0, "cond": float("inf"), "gray": False}
    r = s / smax
    rank_pinv = int(np.sum(r > 1e-15))
    kept = r[r > 1e-15]
    cond = float(1.0 / kept.min()) if kept.size else float("inf")
    # Rank cut-off of np.linalg.matrix_rank on the singular values: max(M, N) * eps.
    cut = max(Xw.shape) * np.finfo(float).eps
    # values clearly zero (LAPACK noise, < 4e-16 relative) or clearly nonzero (>= 1e-11) are safe
    gray = bool(np.any((r > 4e-16) & (r < 1e-11)))
    return {"rank": rank_pinv, "cond": cond, "gray": gray, "rank_cut": float(cut)}


def leverage_one(hmax, cond):
    """True when the largest leverage of a design is 1 within rounding.

    ferrometrics divides by `1 - h` in HC2/HC3 and treats `1 - h <= 2 * eps * cond` as 0
    (LEVERAGE_ROUNDING in src/regression/linear_model.rs); statsmodels' own `h` carries the
    same error, about eps * cond (findings (w)). The cut-off here is twice that, so that a
    leverage the two QR/SVD computations place on different sides of it is still gray, and is
    never below the 1e-6 the harness used before.
    """
    eps = float(np.finfo(float).eps)
    cut = max(1e-6, 4.0 * eps * min(float(cond), 1e300))
    return bool(hmax > 1.0 - cut)


# ---------------------------------------------------------------- driver helpers
def finite_or_none(x):
    return x if x is not None and np.all(np.isfinite(np.asarray(x, float))) else None
