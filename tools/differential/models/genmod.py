"""GLM: every family and link, offset, exposure, freq/var weights, scale options, HC/HAC."""
import warnings

import numpy as np
import statsmodels.api as sm

from common import Skip, collect_fields, design_info, draw_n, make_design, run_sm
from models.regression import draw_p

F = sm.families
L = F.links

LINK_CLASSES = {
    "identity": L.Identity, "log": L.Log, "logit": L.Logit, "probit": L.Probit,
    "inverse_power": L.InversePower, "sqrt": L.Sqrt, "inverse_squared": L.InverseSquared,
    "logc": L.LogC, "cauchy": L.Cauchy, "cloglog": L.CLogLog, "loglog": L.LogLog,
}

# When a cloglog fit of a non-binomial family has a fitted mean this close to 1, the generator
# measures how well statsmodels determines its parameters (`params_ref_spread`). At 1 - mu = d the
# working response of IRLS holds the term g'(mu) (y - mu) with g'(mu) = 1 / (d |ln d|), 4e8 at
# d = 1e-10 and, at statsmodels' clip d = eps, 1.2e14; whether its rounding reaches the parameters
# depends on the weights of those rows, which the measurement sees and a cut-off does not.
# findings/README.md (j)
CLOGLOG_NEAR_ONE = 1e-10

# A fitted value is `g^-1(eta)` with `eta = sum_j x_ij b_j + offset`, and the sum is only exact to
# `eps * sum_j |x_ij b_j|`, whichever order it is summed in. When it cancels (`eta` far below the
# terms of the sum, which an inverse link turns into a huge or sign-flipped mean) the fitted value is
# determined by that rounding, and the two sides need not agree on it. A first screen,
# `eps * sum_j |x_ij b_j| * |d g^-1 / d eta| / |mu_i|` above `FV_NOISE_MIN` for some row, decides
# which cases get the measurement `fv_ref_spread`. findings/README.md (p)
FV_NOISE_MIN = 1e-9

# statsmodels' IRLS rejects a non-finite weight or working response in its weighted least-squares
# step (`_MinimalWLS(check_endog=True, check_weights=True)`, statsmodels/regression/_tools.py), with
# these two messages, whichever row it comes from. A row with a zero weight takes no part in the fit,
# yet its mean can run to the boundary of the family (seed 305 index 77: mu = 2e-109, the Tweedie
# variance mu**3 underflows, the weight is inf, and 0 * inf is NaN). When some row has a zero total
# weight (freq_weights * var_weights, the `iweights` that statsmodels multiplies into the weights;
# `n_trials` of a binomial count is at least 1), the generator refits without those rows.
# findings/README.md (l)
ZERO_WEIGHT_REFIT_ERRORS = (
    "ValueError: NaN, inf or invalid value detected in weights",
    "ValueError: NaN, inf or invalid value detected in endog",
)

# links allowed per family, as in statsmodels (`family.links`)
POWER_CLASS = ["log", "identity", "sqrt", "inverse_power", "inverse_squared", "power"]
ALLOWED = {
    "gaussian": ["identity", "log", "inverse_power"],
    "gamma": ["inverse_power", "log", "identity"],
    "binomial": ["logit", "probit", "cauchy", "log", "logc", "cloglog", "loglog", "identity"],
    "poisson": ["log", "identity", "sqrt"],
    "inversegaussian": ["inverse_squared", "inverse_power", "identity", "log"],
    "negativebinomial": ["log", "cloglog", "nbinom"] + POWER_CLASS,
    "tweedie": POWER_CLASS,
}
DEFAULT_LINK = {"gaussian": "identity", "gamma": "inverse_power", "binomial": "logit", "poisson": "log",
                "inversegaussian": "inverse_squared", "negativebinomial": "log", "tweedie": "log"}


def make_link(spec):
    if spec["name"] == "power":
        return L.Power(spec["power"])
    if spec["name"] == "nbinom":
        return L.NegativeBinomial(spec["alpha"])
    return LINK_CLASSES[spec["name"]]()


def make_family(spec, link):
    lk = make_link(link) if link else None
    n = spec["name"]
    if n == "gaussian":
        return F.Gaussian(lk)
    if n == "binomial":
        return F.Binomial(lk)
    if n == "poisson":
        return F.Poisson(lk)
    if n == "gamma":
        return F.Gamma(lk)
    if n == "inversegaussian":
        return F.InverseGaussian(lk)
    if n == "negativebinomial":
        return F.NegativeBinomial(lk, alpha=spec["alpha"])
    return F.Tweedie(lk, var_power=spec["var_power"], eql=spec.get("eql", False))


def draw_spec(rng):
    name = str(rng.choice(list(ALLOWED), p=[0.12, 0.14, 0.2, 0.18, 0.08, 0.14, 0.14]))
    fam = {"name": name}
    if name == "negativebinomial":
        fam["alpha"] = float(rng.choice([0.1, 0.5, 1.0, 1.7, 10 ** rng.uniform(-2, 1)]))
    if name == "tweedie":
        fam["var_power"] = float(rng.choice([1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, rng.uniform(1.05, 1.95), 0.0]))
        fam["eql"] = bool(rng.random() < 0.25 and 1.0 <= fam["var_power"] <= 2.0)
    link = None
    if rng.random() < 0.6:
        lname = str(rng.choice(ALLOWED[name]))
        link = {"name": lname}
        if lname == "power":
            link["power"] = float(rng.choice([0.3, 0.5, 2.0, -0.5, -1.0, rng.uniform(0.1, 1.5)]))
        if lname == "nbinom":
            link["alpha"] = float(fam.get("alpha", 1.0) if rng.random() < 0.7 else rng.uniform(0.1, 2))
    return fam, link


def eta_center(link_name, link, rng):
    """(eta0, relative) for a target mean mu0 > 0 under the link; relative=True scales the spread."""
    mu0 = float(10 ** rng.uniform(-0.5, 1.5))
    obj = make_link(link)
    if link["name"] in ("logit", "probit", "cauchy", "cloglog", "loglog", "logc"):
        mu0 = float(rng.uniform(0.15, 0.85))
    eta0 = float(obj(mu0))
    rel = link["name"] in ("identity", "inverse_power", "inverse_squared", "sqrt", "power")
    return mu0, eta0, rel


def draw_response(rng, fam, mu, n):
    name = fam["name"]
    if name == "gaussian":
        return mu + float(10 ** rng.uniform(-1, 0.5)) * np.maximum(np.abs(mu), 1e-3).mean() * rng.normal(size=n)
    if name == "binomial":
        return (rng.random(n) < np.clip(mu, 0, 1)).astype(float)
    if name == "poisson":
        return rng.poisson(np.clip(mu, 0, 1e6)).astype(float)
    if name == "gamma":
        shape = float(10 ** rng.uniform(-0.3, 1.3))
        return rng.gamma(shape, mu / shape)
    if name == "inversegaussian":
        return rng.wald(mu, float(10 ** rng.uniform(0, 1.2)))
    if name == "negativebinomial":
        a = fam["alpha"]
        return rng.negative_binomial(1 / a, 1 / (1 + a * mu)).astype(float)
    p, phi = fam["var_power"], float(10 ** rng.uniform(-0.5, 0.5))
    if p == 1.0:
        return rng.poisson(mu).astype(float)
    if 1.0 < p < 2.0:
        lam = mu ** (2 - p) / (phi * (2 - p))
        alpha = (2 - p) / (p - 1)
        gam = phi * (p - 1) * mu ** (p - 1)
        k = rng.poisson(lam)
        y = np.zeros(n)
        pos = k > 0
        y[pos] = rng.gamma(k[pos] * alpha, gam[pos])
        return y
    if p >= 2.0:
        return rng.gamma(3.0, mu / 3.0)
    return mu + 0.3 * np.abs(mu) * rng.normal(size=n)


def robust_ref_spread(fit, n, k, bse, cov, hac=False):
    """How far statsmodels' own robust covariance moves when the same input is presented
    differently. HC0-HC3: rows reversed, six fixed random row permutations, columns reversed (the
    same nine presentations as `het_white_ref_spread` in models/stats.py). HAC: rows reversed,
    columns reversed, both, and the design multiplied by 3 and by 0.7 (`bse` and `cov_params`
    scaled back), presentations under which the HAC estimator is the same number in exact
    arithmetic (its lag sums `sum_t x_t x_{t-l}' + x_{t-l} x_t'` are symmetric in time; any other
    row permutation changes the estimator). The scaled designs are there because the three
    reorderings can round identically (an intercept-only model); 3 and 0.7 are not powers of two,
    so the scaled products round differently.

    Returns `((bse_spread, cov_spread), None)`, one number per entry: `bse_spread[i]` is the
    relative range of `bse[i]` (max - min over the runs, divided by its largest magnitude), and
    `cov_spread[i][j]` that of `cov_params[i][j]`, divided by the larger of its largest magnitude
    and 1e-12 times the largest entry (the harness's `ABS_FLOOR`). Per entry, because one unstable
    coefficient or an off-diagonal entry near zero moves far more, relative to itself, than the
    others, and must not loosen the comparison of the stable ones. A presentation in which a
    variance comes out negative (a negative diagonal of `cov_params`, so its `bse` is NaN) while
    the case's own is positive shows that statsmodels' rounding error of that variance is at least
    half its size: that `bse` gets the spread 1
    (seed 311 index 617, a variance that is exactly 0; findings/README.md (k)).

    statsmodels' GLM sandwich (`cov_white_simple`, which is also what HC1-HC3 give for GLM, and
    `cov_hac_simple`) inverts the observed Hessian `X' diag(w) X` with `numpy.linalg.inv`. Its
    rounding error grows with the condition number of that Hessian, which the IRLS weights can make
    far worse than the design's `cond` (seed 302, index 423: `cond` 71, Hessian condition 6e13,
    statsmodels' `bse` 4.6e-3 off an 80-digit reference); findings/README.md (h). A fixed
    generator keeps the case a pure function of (seed, index). Returns `(None, reason)` when a run
    raises, gives a non-finite `cov_params` or the case's own `bse` is not finite; the keys are
    then left out of `meta` and the harness compares as strictly as before."""
    try:
        rng = np.random.default_rng(12345)
        rows = [np.arange(n)[::-1]] if hac else [np.arange(n)[::-1]] + [rng.permutation(n) for _ in range(6)]
        rev = np.arange(k)[::-1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                runs = [(fit(rows=p), False, 1.0) for p in rows] + [(fit(cols=rev), True, 1.0)]
                if hac:
                    runs.append((fit(rows=np.arange(n)[::-1], cols=rev), True, 1.0))
                    runs += [(fit(mult=m), False, m) for m in (3.0, 0.7)]
        b = np.array([bse] + [m * (np.asarray(r.bse, float)[rev] if flip else np.asarray(r.bse, float))
                              for r, flip, m in runs])
        c = np.array([cov] + [m * m * (np.asarray(r.cov_params(), float)[rev][:, rev] if flip
                                       else np.asarray(r.cov_params(), float)) for r, flip, m in runs])
        if not np.all(np.isfinite(c)):
            return None, "non-finite cov_params in a presentation"
        if not np.all(np.isfinite(b[0])):
            return None, "non-finite bse"
        # a variance below 0 in a presentation: the presentations are equal in exact arithmetic, so
        # one with the opposite sign of the case's own (positive) variance puts that variance's
        # rounding error at half its size or more
        negative = np.any(np.diagonal(c, axis1=1, axis2=2) < 0, axis=0)
        if np.any(~np.isfinite(b) & ~negative):
            return None, "non-finite bse with a non-negative variance in a presentation"
        # those entries get the spread 1 below; the fill only keeps NaN out of the others' arithmetic
        b = np.where(np.isfinite(b), b, b[0])

        def spread(v, floor):
            top = np.maximum(np.abs(v).max(axis=0), floor)
            positive = top > 0
            return np.where(positive, (v.max(axis=0) - v.min(axis=0)) / np.where(positive, top, 1.0), 0.0)

        return (np.where(negative, 1.0, spread(b, 0.0)), spread(c, 1e-12 * float(np.abs(c).max()))), None
    except Exception as e:  # noqa: BLE001 - a failed measurement leaves the comparison strict
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def params_ref_spread(fit, n, params):
    """How far statsmodels' own parameters move when the rows are presented in another order (the
    reversed order and the six fixed random permutations of `robust_ref_spread`; the exact fit
    does not depend on the row order, statsmodels' floating-point IRLS can). Returns `(spread, None)` with the absolute range
    `max - min` of each parameter over the eight runs, or `(None, reason)` when a run raises or
    gives a non-finite parameter (the key is then left out of `meta`, and the harness compares as
    strictly as before).

    Measured for cloglog fits with a fitted mean at 1 (`CLOGLOG_NEAR_ONE`): statsmodels clips the
    mean to 1 - eps in the link derivative, so the working response holds terms of 1.2e14 whose
    rounding can be the parameter (seed 304 index 448: an intercept and three rows all at the clip,
    no finite MLE, statsmodels' parameter between 4.2896 and 4.3056 over the row orders) or can
    vanish under the weights of the other rows (seed 312 index 210: two columns, 47 rows, the
    parameters the same to 1e-15). findings/README.md (j)."""
    try:
        rng = np.random.default_rng(12345)
        perms = [np.arange(n)[::-1]] + [rng.permutation(n) for _ in range(6)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                v = np.array([params] + [np.asarray(fit(rows=p).params, float) for p in perms])
        if not np.all(np.isfinite(v)):
            return None, "non-finite params in a presentation"
        return v.max(axis=0) - v.min(axis=0), None
    except Exception as e:  # noqa: BLE001 - a failed measurement leaves the comparison strict
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def fitted_value_screen(X, inp, link, params, fitted):
    """The largest `eps * sum_j |x_ij b_j| * |d g^-1 / d eta| / |mu_i|` over the rows (`FV_NOISE_MIN`):
    the relative rounding noise of the most exposed fitted value. 0.0 when it is not finite."""
    off = np.asarray(inp.get("offset", 0.0), float) + (np.log(inp["exposure"]) if "exposure" in inp else 0.0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eta = X @ params + off
        terms = np.abs(X) @ np.abs(params) + np.abs(off)
        noise = np.finfo(float).eps * terms * np.abs(link.inverse_deriv(eta)) / np.maximum(np.abs(fitted), 1e-300)
    return float(np.max(noise)) if np.all(np.isfinite(noise)) else 0.0


def fitted_ref_spread(fit, n, k, fitted):
    """How far statsmodels' own fitted values move when the same input is presented differently:
    the rows reversed and in six fixed random orders (the presentations of `params_ref_spread`), the
    columns reversed (the linear predictor is summed in the other order), and the design multiplied
    by 3 and by 0.7 (the scaled products round differently); the fit is the same in exact
    arithmetic. A presentation that raises or gives a non-finite value (statsmodels' IRLS rejects a
    non-finite weight, and a fitted mean at the boundary of the family makes one) is left out and
    counted. Returns `(spread, failed)` with the absolute range `max - min` of each fitted value over
    the remaining runs and the case's own, and the number of presentations left out of the ten; or
    `(None, reason)` when fewer than two runs remain (the key is then left out of `meta`, and the
    harness compares as strictly as before)."""
    rng = np.random.default_rng(12345)
    perms = [np.arange(n)[::-1]] + [rng.permutation(n) for _ in range(6)]
    rev = np.arange(k)[::-1]
    presentations = [(dict(rows=p), p) for p in perms] + [(dict(cols=rev), None)]
    presentations += [(dict(mult=m), None) for m in (3.0, 0.7)]
    runs, failed = [np.asarray(fitted, float)], 0
    for kw, p in presentations:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with np.errstate(all="ignore"):
                    f = np.asarray(fit(**kw).fittedvalues, float)
        except Exception:  # noqa: BLE001 - this presentation is left out
            f = None
        if f is None or f.shape != (n,) or not np.all(np.isfinite(f)):
            failed += 1
            continue
        if p is not None:
            f, g = np.empty(n), f
            f[p] = g
        runs.append(f)
    if len(runs) < 2:
        return None, "fewer than two usable presentations"
    v = np.array(runs)
    return v.max(axis=0) - v.min(axis=0), failed


def ln_wright_bessel_series(rho, x):
    """`ln Phi(rho, 0; x) = ln sum_{k >= 1} x^k / (k! Gamma(rho k))` for `rho > 0`, `x > 0`, summed
    in log space in float64 with `gammaln`, from `k = 1` until the terms are past their maximum and
    below `exp(-60)` of it (the same series and stopping rule as `ln_wright_bessel` in
    src/genmod/families.rs, written independently). NaN if that takes more than 2e6 terms. Against
    50-digit mpmath its error was at most 4.6e-13 relative to `ln Phi` over the 251 Tweedie cases
    of glm seeds 401-416 (tools/differential/tweedie_llf_ref.py; findings/README.md (q))."""
    from scipy.special import gammaln
    lx = np.log(x)
    best, terms, start = -np.inf, [], 1
    while start <= 2_000_000:
        k = np.arange(start, start + 4096, dtype=float)
        t = k * lx - gammaln(k + 1.0) - gammaln(rho * k)
        if not np.all(np.isfinite(t)):
            return float("nan")
        terms.append(t)
        best = max(best, float(t.max()))
        tail = t[-1]
        if tail < best - 60.0 and t[-1] < t[-2]:
            v = np.concatenate(terms)
            return best + float(np.log(np.sum(np.exp(v - best))))
        start += 4096
    return float("nan")


def wright_bessel_llf_error(y, scale, var_weights, freq_weights, var_power):
    """The error of statsmodels' Tweedie log-likelihood for `1 < var_power < 2` without `eql`, which
    adds `log(wright_bessel(-alpha, 0, x) / y)` for every row with `y > 0`
    (`Tweedie.loglike_obs`, `scipy.special.wright_bessel`): the absolute difference between
    `sum(freq_weights * log(wright_bessel(...)))` and the same sum with
    `ln_wright_bessel_series`. The terms depend on `y`, `scale / var_weights` and `var_power` only,
    not on the fitted mean, so `llnull` (which statsmodels evaluates with the fit's scale) carries
    the same error as `llf`. scipy's `wright_bessel(4, 0, x)` was 4.7e-6 (relative) below a 50-digit
    mpmath value at x = 1.8e5 (seed 406 index 879). Rows of weight 0 are left out. Returns `(error, None)`, or `(None, reason)` when
    a term is not finite. findings/README.md (q)."""
    try:
        from scipy import special
        p = float(var_power)
        alpha = (2.0 - p) / (1.0 - p)
        n = len(y)
        sc = scale / (np.ones(n) * np.asarray(var_weights if var_weights is not None else 1.0, float))
        fw = np.ones(n) * np.asarray(freq_weights if freq_weights is not None else 1.0, float)
        diff = 0.0
        with np.errstate(all="ignore"):
            vw = np.ones(n) * np.asarray(var_weights if var_weights is not None else 1.0, float)
            # a row of weight 0 takes no part (and is left out of a refit, ZERO_WEIGHT_REFIT_ERRORS)
            for i in np.flatnonzero((y > 0) & (fw * vw != 0)):
                x = ((p - 1.0) * sc[i] / y[i]) ** alpha / ((2.0 - p) * sc[i])
                a = float(np.log(special.wright_bessel(-alpha, 0.0, x)))
                b = ln_wright_bessel_series(-alpha, x)
                if not (np.isfinite(a) and np.isfinite(b)):
                    return None, f"non-finite term at row {i} (x = {x!r})"
                diff += fw[i] * (a - b)
        return abs(diff), None
    except Exception as e:  # noqa: BLE001 - a failed measurement leaves the comparison strict
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def build_glm(rng, index):
    fam, link = draw_spec(rng)
    p = min(draw_p(rng), 8)
    n = draw_n(rng, p, hi=1500)
    scales = str(rng.choice(["unit", "mixed", "extreme"], p=[0.6, 0.3, 0.1]))
    X, tags = make_design(rng, n, p, scales=scales)
    lname = (link or {"name": DEFAULT_LINK[fam["name"]]})["name"]
    lspec = link or {"name": DEFAULT_LINK[fam["name"]]}
    mu0, eta0, rel = eta_center(lname, lspec, rng)
    beta = rng.normal(size=X.shape[1])
    z = X @ beta
    z = (z - z.mean()) / (z.std() or 1.0)
    z = np.clip(z, -3, 3)
    spread = float(rng.uniform(0.05, 0.8))
    eta = eta0 * (1 + 0.5 * spread * z) if rel and eta0 != 0 else eta0 + spread * z
    offset = None
    if rng.random() < 0.25:
        offset = rng.normal(scale=0.3, size=n)
        eta = eta + offset * (abs(eta0) if rel else 1.0)
        offset = offset * (abs(eta0) if rel else 1.0)
    exposure = None
    if lname == "log" and offset is None and rng.random() < 0.3:
        exposure = 10 ** rng.uniform(-1, 1, size=n)
        eta = eta + np.log(exposure)
    with np.errstate(all="ignore"):
        mu = make_link(lspec).inverse(eta)
    if not np.all(np.isfinite(mu)):
        raise Skip
    name = fam["name"]
    if name in ("poisson", "gamma", "inversegaussian", "negativebinomial", "tweedie") and np.any(mu <= 0):
        raise Skip
    if name == "binomial" and (np.any(mu < 0) or np.any(mu > 1)):
        raise Skip
    y = draw_response(rng, fam, mu, n)
    counts = None
    if name == "binomial" and rng.random() < 0.4:
        m = rng.integers(1, 40, size=n)
        succ = rng.binomial(m, np.clip(mu, 0, 1)).astype(float)
        counts = (succ, m - succ)
    bad_y = False
    if rng.random() < 0.04:
        bad_y = True
        y = y.copy()
        y[int(rng.integers(0, n))] = float(rng.choice([-1.0, 2.0, 0.0]))
    freq = var = None
    if rng.random() < 0.25:
        freq = np.round(rng.uniform(0, 5, size=n)) + (rng.random(n) < 0.5) if rng.random() < 0.5 else 10 ** rng.uniform(-1, 1, size=n)
        freq = np.maximum(freq, 0.0)
    if rng.random() < 0.25 and counts is None:
        var = 10 ** rng.uniform(-1.5, 1.5, size=n)
    scale = [None, None, "X2", "dev", float(10 ** rng.uniform(-1, 1))][int(rng.integers(0, 5))]
    cov = str(rng.choice(["nonrobust", "HC0", "HC1", "HC2", "HC3", "HAC"], p=[0.4, 0.12, 0.08, 0.08, 0.08, 0.24]))
    cov_kwds = {}
    if cov == "HAC":
        cov_kwds = {"maxlags": int(rng.integers(0, min(n, 8) + 1)), "use_correction": bool(rng.random() < 0.5)}
        if rng.random() < 0.3:
            cov_kwds["kernel"] = "uniform"
    inp = {"x": X, "family": fam, "link": link, "scale": scale, "cov_type": cov, "cov_kwds": cov_kwds, "alpha": 0.05}
    if counts is not None:
        inp["successes"], inp["failures"] = counts
    else:
        inp["y"] = y
    for k, v in (("offset", offset), ("exposure", exposure), ("freq_weights", freq), ("var_weights", var)):
        if v is not None:
            inp[k] = v

    def fit(rows=None, cols=None, mult=1.0, keep=None):
        """The statsmodels fit of this case; `rows` / `cols` present the same input in another
        order, `mult` multiplies the design (`robust_ref_spread`); `keep` (row indices) fits only
        those rows (`ZERO_WEIGHT_REFIT_ERRORS`)."""
        if keep is None:
            r = slice(None) if rows is None else rows
        else:
            r = keep if rows is None else keep[rows]
        c = slice(None) if cols is None else cols
        endog = np.column_stack(counts)[r] if counts is not None else y[r]
        kw = {k: np.asarray(inp[k])[r] for k in ("offset", "exposure", "freq_weights", "var_weights") if k in inp}
        xs = X[r][:, c] if mult == 1.0 else X[r][:, c] * mult
        m = sm.GLM(endog, xs, family=make_family(fam, link), **kw)
        fit_kw = {"cov_type": cov}
        if cov == "HAC":
            hk = {"maxlags": cov_kwds["maxlags"], "use_correction": cov_kwds["use_correction"]}
            if cov_kwds.get("kernel") == "uniform":
                hk["kernel"] = "uniform"
            fit_kw["cov_kwds"] = hk
        if scale is not None:
            fit_kw["scale"] = scale
        return m.fit(**fit_kw)

    def go(keep=None):
        res = fit(keep=keep)
        ci = lambda: np.asarray(res.conf_int(0.05))  # noqa: E731
        fields, errs = collect_fields({
            "params": lambda: res.params, "bse": lambda: res.bse, "tvalues": lambda: res.tvalues,
            "pvalues": lambda: res.pvalues, "conf_int_lower": lambda: ci()[:, 0],
            "conf_int_upper": lambda: ci()[:, 1], "cov_params": lambda: res.cov_params(),
            "fittedvalues": lambda: res.fittedvalues, "llf": lambda: res.llf, "llnull": lambda: res.llnull,
            "aic": lambda: res.aic, "bic": lambda: res.bic, "bic_llf": lambda: res.bic_llf,
            "bic_deviance": lambda: res.bic_deviance, "deviance": lambda: res.deviance,
            "null_deviance": lambda: res.null_deviance, "pearson_chi2": lambda: res.pearson_chi2,
            "scale": lambda: res.scale, "df_model": lambda: res.df_model, "df_resid": lambda: res.df_resid,
            "nobs": lambda: res.nobs, "converged": lambda: float(res.converged),
            "iterations": lambda: float(res.fit_history["iteration"]),
        })
        if keep is not None:
            # the rows left out are predicted by the fit of the others, with their own offset and
            # exposure (`predict` ignores the model's when it is given `exog`); `nobs` counts rows
            # of the input, as the result of statsmodels' fit of the whole input would
            fields["fittedvalues"] = np.asarray(res.predict(X, offset=inp.get("offset"),
                                                           exposure=inp.get("exposure")), dtype=float)
            fields["nobs"] = np.asarray(float(n))
        hist = [np.asarray(h, float) for h in res.fit_history["params"][2:]]
        dev_hist = [float(d) for d in res.fit_history["deviance"][2:]]
        holder["dev_increases"] = sum(1 for a, b in zip(dev_hist, dev_hist[1:]) if b > 1.5 * a + 1e-9)
        holder["n_iter"] = len(dev_hist)
        holder["path_max"] = max((float(np.max(np.abs(h))) for h in hist if h.size), default=0.0)
        errors.update(errs)
        return fields

    errors, holder = {}, {}
    expected, err = run_sm(go)
    refit_rows = None
    if err is not None and err.startswith(ZERO_WEIGHT_REFIT_ERRORS):
        # statsmodels' weighted least-squares step rejects a non-finite weight, or working
        # response, of a row that takes no part in the fit (findings/README.md (l))
        total = np.ones(n) * np.asarray(inp.get("freq_weights", 1.0)) * np.asarray(inp.get("var_weights", 1.0))
        keep = np.flatnonzero(total != 0)
        if len(keep) < n:
            refit, _ = run_sm(lambda: go(keep))
            if refit is not None:
                expected, refit_rows, refit_error, err = refit, keep, err, None
    fit_used, n_used = fit, n
    if refit_rows is not None:
        fit_used, n_used = (lambda **kw: fit(keep=refit_rows, **kw)), len(refit_rows)
    # the design of the rows that take part in the fit: `cond` and `rank` decide the tolerance and
    # the rank cut-off, and rows of weight 0 do not enter the weighted least-squares step
    info = design_info(X if refit_rows is None else X[refit_rows])
    meta = {"n": n, "p": X.shape[1], "cond": info["cond"], "rank": info["rank"], "gray": info["gray"],
            "link": lname, "family": name, "bad_y": bad_y, "scales": scales, **tags}
    if refit_rows is not None:
        meta["sm_refit_without_zero_weight_rows"] = n - len(refit_rows)
        meta["sm_refit_error"] = refit_error
    if expected is not None and not float(expected["converged"]):
        meta["not_converged"] = True
    if expected is not None and fam["name"] == "tweedie":
        # statsmodels' Tweedie log-likelihood is an infinite series that overflows to +-inf
        # for some data; ferrometrics returns the converged value. Not comparable: drop the fields.
        if any(not np.isfinite(float(expected[k])) for k in ("llf", "llnull")):
            for k in ("llf", "llnull", "aic", "bic_llf"):
                expected.pop(k, None)
            meta["tweedie_llf_dropped"] = True
        elif 1.0 < float(fam["var_power"]) < 2.0 and not fam.get("eql") and counts is None:
            # scipy's `wright_bessel` in statsmodels' log-likelihood series (findings/README.md (q))
            err_wb, why = wright_bessel_llf_error(y, float(expected["scale"]), inp.get("var_weights"),
                                                  inp.get("freq_weights"), fam["var_power"])
            if err_wb is not None:
                meta["wright_bessel_llf_error"] = err_wb
            else:
                meta["wright_bessel_llf_error_failed"] = why
    if errors:
        meta["sm_field_errors"] = errors
    if expected is not None and float(np.max(np.abs(expected["params"]))) > 1e8:
        meta["gray"] = True  # diverging coefficients (separation / degenerate fit): nothing to compare
        meta["diverged"] = True
    if expected is not None and holder.get("path_max", 0.0) > 1e6 * (1.0 + float(np.max(np.abs(expected["params"])))):
        # the IRLS path left the neighbourhood of the solution (a weight went to zero at the
        # boundary): after that the iterates are chaotic and differ in the last bits
        meta["gray"] = True
        meta["chaotic_path"] = True
    if holder.get("dev_increases", 0) >= 3 and holder.get("n_iter", 0) >= 12:
        # an oscillating IRLS path (non-canonical link far from the solution) amplifies rounding
        # differences exponentially; whether and when it settles is not comparable
        meta["gray"] = True
        meta["oscillating_path"] = True
    if expected is not None and np.any(np.abs(np.asarray(expected["tvalues"])) > 1e12):
        meta["gray"] = True  # a coefficient with rounding-noise standard error (perfect fit)
    if expected is not None and ("offset" in inp or "exposure" in inp) and np.isfinite(float(expected["null_deviance"])):
        # the null model with an offset is fitted by IRLS too; keep its deviance only if it is the optimum
        from scipy.optimize import minimize_scalar
        off = inp.get("offset", 0.0) + (np.log(inp["exposure"]) if "exposure" in inp else 0.0)
        vw_ = inp.get("var_weights", np.ones(n))
        fw_ = inp.get("freq_weights", np.ones(n))
        fam_obj = make_family(fam, link)

        def dev_at(b):
            with np.errstate(all="ignore"):
                mu0 = fam_obj.link.inverse(b + off)
                return fam_obj.deviance(y if counts is None else counts[0] / (counts[0] + counts[1]), mu0,
                                        var_weights=vw_, freq_weights=fw_, scale=1.0)
        try:
            c0 = float(fam_obj.link(np.mean(y)))
            best = minimize_scalar(dev_at, bracket=(c0 - 1.0, c0 + 1.0), tol=1e-13).fun
        except Exception:  # noqa: BLE001
            best = float("nan")
        if not np.isfinite(best) or abs(float(expected["null_deviance"]) - best) > 1e-6 * (1 + abs(best)):
            for k in ("null_deviance", "llnull", "aic", "bic_llf"):
                expected.pop(k, None)
            meta["null_model_unconverged"] = True
    if bad_y and expected is not None:
        meta["err_ok"] = ("Rust validates the response against the support of the family "
                          "(documented on Glm::new); statsmodels accepts it for this family")
    if meta.get("not_converged"):
        meta["gray"] = True  # the answer depends on where the iteration was stopped
    if cov != "nonrobust" and any(k in inp and np.any(inp[k] == 0) for k in ("freq_weights", "var_weights")):
        # documented: Rust leaves zero-weight rows out of the robust sums, statsmodels returns NaN
        meta["gray"] = True
        meta["zero_weight_robust"] = True
    if expected is not None:
        mu_hat = np.asarray(expected["fittedvalues"])
        if refit_rows is not None:
            mu_hat = mu_hat[refit_rows]  # a row left out is an extrapolation, not a boundary of the fit
        ref = float(np.mean(np.abs(y))) if counts is None else 1.0
        lo = mu_hat.min() / (ref or 1.0) if fam["name"] != "gaussian" else 1.0
        if name == "binomial":
            lo = min(mu_hat.min(), 1 - mu_hat.max())
        if lo < 1e-5:
            meta["gray"] = True  # fit on the boundary of the mean's domain (separation / mu -> 0)
            meta["boundary"] = True
        if name != "binomial" and lname == "cloglog" and 1 - mu_hat.max() < CLOGLOG_NEAR_ONE:
            # a link whose mean is below 1 for a family whose mean is not, fitted at mu -> 1
            # (`1 - mu` is 0 when mu rounds to 1; the binomial is gray there by the rule above).
            # Seven extra fits for the 58 of 12,000 cases of seeds 301-312 that get here.
            # findings/README.md (j)
            spread, why = params_ref_spread(fit_used, n_used, np.asarray(expected["params"], float))
            if spread is not None:
                meta["params_ref_spread"] = spread
            else:
                meta["params_ref_spread_failed"] = why
    if expected is not None and refit_rows is None:
        mu_sm = np.asarray(expected["fittedvalues"], float)
        if fitted_value_screen(X, inp, make_link(lspec), np.asarray(expected["params"], float), mu_sm) > FV_NOISE_MIN:
            spread, failed = fitted_ref_spread(fit_used, n_used, X.shape[1], mu_sm)
            if spread is not None:
                meta["fv_ref_spread"] = spread
                meta["fv_ref_spread_runs_failed"] = failed
            else:
                meta["fv_ref_spread_failed"] = failed
    if info["rank"] < X.shape[1]:
        # IRLS on a rank-deficient design: the pinv / lstsq cut-offs (statsmodels uses
        # lstsq(rcond=-1) for the step and pinv(X'X) for the covariance) decide on rounding noise
        meta["gray"] = True
        meta["rank_deficient"] = True
    if cov == "HAC" and cov_kwds.get("kernel") == "uniform" and cov_kwds["maxlags"] > 2:
        # the uniform kernel is not positive semi-definite: a wide window gives variances that are
        # differences of large terms (negative ones are an error in ferrometrics, NaN in statsmodels)
        meta["gray"] = True
        meta["uniform_wide_window"] = True
    if info["cond"] > 3e4:
        meta["gray"] = True  # IRLS on a design this ill-conditioned: both sides are rounding noise
    if expected is not None and cov != "nonrobust" and not np.all(np.isfinite(np.asarray(expected["bse"], float))):
        meta["gray"] = True  # statsmodels' robust covariance is NaN (negative variance): degenerate sample
        meta["sm_nan_bse"] = True
    if tags.get("collinear") == "fp":
        meta["gray"] = True  # rank of a design that is collinear up to rounding noise is arbitrary
    if cov != "nonrobust" and info["rank"] < X.shape[1]:
        meta["err_ok"] = ("robust covariance of a rank-deficient design: statsmodels inverts the singular "
                          "Hessian with numpy.linalg.inv and returns arbitrary values")
    if expected is not None and cov != "nonrobust":
        spreads, why = robust_ref_spread(fit_used, n_used, X.shape[1], np.asarray(expected["bse"], float),
                                         np.asarray(expected["cov_params"], float), hac=cov == "HAC")
        if spreads is not None:
            meta["robust_ref_spread"], meta["robust_ref_spread_cov"] = spreads
        else:
            meta["robust_ref_spread_failed"] = why
    return {"kind": f"{name}-{lname}-{cov}", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


MODELS = {"glm": build_glm}
