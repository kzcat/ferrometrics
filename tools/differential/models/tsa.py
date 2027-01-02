"""Time series: acf, pacf, adfuller, kpss, Ljung-Box, AutoReg, hpfilter, seasonal_decompose
(ARIMA/SARIMAX below)."""
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, grangercausalitytests, kpss, pacf

from common import collect_fields, design_info, draw_n, log_uniform_int, run_sm


def draw_series(rng, n, kind=None):
    """AR / MA / random walk / trend+seasonal / constant / heavy-tailed series with random scale."""
    kind = kind or str(rng.choice(["ar", "ar_near_unit", "ma", "rw", "trend", "seasonal", "white", "const", "heavy", "outlier"],
                                  p=[0.22, 0.1, 0.1, 0.12, 0.08, 0.08, 0.1, 0.03, 0.09, 0.08]))
    e = rng.normal(size=n + 50)
    if kind in ("ar", "ar_near_unit"):
        phi = float(rng.uniform(-0.9, 0.9)) if kind == "ar" else float(rng.uniform(0.95, 0.999))
        x = np.zeros(n + 50)
        for t in range(1, n + 50):
            x[t] = phi * x[t - 1] + e[t]
        x = x[50:]
    elif kind == "ma":
        th = float(rng.uniform(-0.9, 0.9))
        x = (e[1:] + th * e[:-1])[-n:]
    elif kind == "rw":
        x = np.cumsum(e[-n:])
    elif kind == "trend":
        x = float(rng.normal()) * np.arange(n) / max(n, 1) * 10 + e[-n:]
    elif kind == "seasonal":
        per = int(rng.integers(2, 13))
        x = 2 * np.sin(2 * np.pi * np.arange(n) / per) + e[-n:]
    elif kind == "white":
        x = e[-n:]
    elif kind == "const":
        x = np.full(n, float(rng.normal()))
    elif kind == "heavy":
        x = rng.standard_t(2.5, size=n)
    else:
        x = e[-n:].copy()
        x[rng.integers(0, n, size=max(1, n // 30))] += 20.0
    if rng.random() < 0.3:
        x = x * 10.0 ** rng.uniform(-4, 4)
    if rng.random() < 0.2:
        x = x + 10.0 ** rng.uniform(0, 5) * (1 if rng.random() < 0.5 else -1)
    return np.asarray(x, float), kind


CONST_DIVERGENCE = "the function rejects a constant series (zero variance), documented; statsmodels returns rounding noise"


def const_div(x):
    return CONST_DIVERGENCE if np.ptp(x) == 0 else None


def tsa_n(rng, lo=1, hi=1200):
    return draw_n(rng, 0, lo_extra=lo, hi=hi)


def build_acf(rng, index):
    n = tsa_n(rng, 2)
    x, kind = draw_series(rng, n)
    adjusted = bool(rng.random() < 0.4)
    nlags = int(rng.integers(0, max(1, min(n - 1, 40)) + 1)) if rng.random() < 0.8 else None
    alpha = [None, 0.05, 0.1][int(rng.integers(0, 3))]
    bartlett = bool(rng.random() < 0.7)
    inp = {"x": x, "adjusted": adjusted, "nlags": nlags, "alpha": alpha, "bartlett_confint": bartlett}

    def go():
        kw = {"adjusted": adjusted, "fft": False}
        if nlags is not None:
            kw["nlags"] = nlags
        if alpha is not None:
            r, ci = acf(x, alpha=alpha, bartlett_confint=bartlett, **kw)
            return {"acf": r, "ci_lower": ci[:, 0], "ci_upper": ci[:, 1]}
        return {"acf": acf(x, **kw)}

    expected, err = run_sm(go)
    return {"kind": f"acf-{kind}", "input": inp, "expected": expected, "sm_error": err, "meta": {"n": n, "series": kind},
            "divergence": const_div(x)}


PACF_METHODS = ["ywadjusted", "ywmle", "ols", "ols-inefficient", "ols-adjusted", "yw", "ywm", "ld", "ldadjusted", "ldb"]
RUST_PACF = ["ywadjusted", "ywm", "ols", "ols-inefficient", "ols-adjusted"]


def build_pacf(rng, index):
    n = tsa_n(rng, 4)
    x, kind = draw_series(rng, n)
    method = str(rng.choice(RUST_PACF))
    nlags = int(rng.integers(1, max(2, min(n // 2 - 1, 30)) + 1)) if rng.random() < 0.85 else None
    alpha = [None, 0.05][int(rng.integers(0, 2))]
    inp = {"x": x, "nlags": nlags, "method": method, "alpha": alpha}

    def go():
        kw = {"method": method}
        if nlags is not None:
            kw["nlags"] = nlags
        if alpha is not None:
            r, ci = pacf(x, alpha=alpha, **kw)
            return {"pacf": r, "ci_lower": ci[:, 0], "ci_upper": ci[:, 1]}
        return {"pacf": pacf(x, **kw)}

    expected, err = run_sm(go)
    return {"kind": f"pacf-{method}", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "series": kind, "nlags": nlags}, "divergence": const_div(x)}


def build_adf(rng, index):
    n = tsa_n(rng, 8, 900)
    x, kind = draw_series(rng, n)
    reg = str(rng.choice(["c", "ct", "ctt", "n"]))
    autolag = [None, "AIC", "BIC", "t-stat"][int(rng.integers(0, 4))]
    maxlag = int(rng.integers(0, 13)) if rng.random() < 0.6 else None
    if autolag is None and maxlag is None and rng.random() < 0.7:
        maxlag = int(rng.integers(0, 8))
    inp = {"x": x, "regression": reg, "autolag": autolag, "maxlag": maxlag}

    def go():
        r = adfuller(x, maxlag=maxlag, regression=reg, autolag=autolag)
        out = {"adfstat": np.asarray(r[0]), "pvalue": np.asarray(r[1]), "usedlag": np.asarray(float(r[2])),
               "nobs": np.asarray(float(r[3])), "crit": np.array([r[4]["1%"], r[4]["5%"], r[4]["10%"]])}
        if autolag:
            out["icbest"] = np.asarray(r[5])
        return out

    expected, err = run_sm(go)
    meta = {"n": n, "series": kind, "autolag": autolag}
    if expected is not None:
        ntrend = {"n": 0, "c": 1, "ct": 2, "ctt": 3}[reg]
        if float(expected["nobs"]) - (float(expected["usedlag"]) + 1 + ntrend) <= 0:
            meta["err_ok"] = "the regression fits the data exactly (no residual degrees of freedom): ferrometrics reports an error, documented"
    return {"kind": f"adf-{reg}-{autolag}", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


def build_kpss(rng, index):
    n = tsa_n(rng, 4, 900)
    x, kind = draw_series(rng, n)
    reg = str(rng.choice(["c", "ct"]))
    nl = ["auto", "legacy", int(rng.integers(0, min(n, 20)))][int(rng.integers(0, 3))]
    inp = {"x": x, "regression": reg, "nlags": nl}

    def go():
        stat, p, lags, crit = kpss(x, regression=reg, nlags=nl)
        return {"stat": np.asarray(stat), "pvalue": np.asarray(p), "lags": np.asarray(float(lags)),
                "crit": np.array([crit["10%"], crit["5%"], crit["2.5%"], crit["1%"]])}

    expected, err = run_sm(go)
    return {"kind": f"kpss-{reg}", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "series": kind}, "divergence": const_div(x)}


def build_ljungbox(rng, index):
    n = tsa_n(rng, 3, 1000)
    x, kind = draw_series(rng, n)
    mode = str(rng.choice(["default", "int", "list", "period", "auto"]))
    boxpierce = bool(rng.random() < 0.5)
    model_df = int(rng.integers(0, 4)) if rng.random() < 0.3 else 0
    lags = period = None
    auto = False
    if mode == "int":
        lags = int(rng.integers(1, max(2, min(n - 1, 30)) + 1))
    elif mode == "list":
        lags = sorted({int(v) for v in rng.integers(1, max(2, min(n - 1, 30)) + 1, size=int(rng.integers(1, 5)))})
    elif mode == "period":
        period = int(rng.integers(1, 13))
    elif mode == "auto":
        auto = True
    inp = {"x": x, "mode": mode, "lags": lags, "period": period, "boxpierce": boxpierce, "model_df": model_df}

    def go():
        df = acorr_ljungbox(x, lags=lags, boxpierce=boxpierce, model_df=model_df, period=period, auto_lag=auto)
        out = {"lags": np.asarray(df.index, float), "lb_stat": df["lb_stat"].to_numpy(), "lb_pvalue": df["lb_pvalue"].to_numpy()}
        if boxpierce:
            out["bp_stat"], out["bp_pvalue"] = df["bp_stat"].to_numpy(), df["bp_pvalue"].to_numpy()
        return out

    expected, err = run_sm(go)
    return {"kind": f"ljungbox-{mode}", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "series": kind}, "divergence": const_div(x)}


def build_autoreg(rng, index):
    n = tsa_n(rng, 3, 800)
    x, kind = draw_series(rng, n)
    trend = str(rng.choice(["n", "c", "t", "ct"]))
    if rng.random() < 0.65:
        lags = int(rng.integers(0, 7))
    else:
        lags = sorted({int(v) for v in rng.integers(1, 9, size=int(rng.integers(1, 4)))})
    hold_back = int(rng.integers(0, 10)) if rng.random() < 0.2 else None
    steps = int(rng.integers(1, 12))
    inp = {"x": x, "lags": lags, "trend": trend, "hold_back": hold_back, "steps": steps}

    def go():
        m = AutoReg(x, lags, trend=trend, hold_back=hold_back)
        res = m.fit()
        ci = np.asarray(res.conf_int(0.05))
        fields, errs = collect_fields({
            "params": lambda: res.params, "bse": lambda: res.bse, "pvalues": lambda: res.pvalues,
            "conf_int_lower": lambda: ci[:, 0], "conf_int_upper": lambda: ci[:, 1],
            "llf": lambda: res.llf, "aic": lambda: res.aic, "bic": lambda: res.bic, "hqic": lambda: res.hqic,
            "sigma2": lambda: res.sigma2, "nobs": lambda: float(res.nobs), "df_model": lambda: float(res.df_model),
            "df_resid": lambda: float(res.df_resid), "fittedvalues": lambda: res.fittedvalues,
            "forecast": lambda: res.forecast(steps),
            "predict": lambda: m.predict(res.params, start=0, end=len(x) + steps - 1),
        })
        holder["errs"] = errs
        return fields

    holder = {}
    expected, err = run_sm(go)
    meta = {"n": n, "series": kind}
    if np.ptp(x) == 0:
        meta["err_ok"] = "a constant series is fitted exactly: ferrometrics reports an error (documented)"
    if holder.get("errs"):
        meta["sm_field_errors"] = holder["errs"]
    return {"kind": f"autoreg-{trend}", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


def build_hpfilter(rng, index):
    """Hodrick-Prescott filter: any series, lamb from 0 to 1e10 (the matrix I + lamb K'K has a
    condition number of about 1 + 16 lamb, so statsmodels' own sparse solve loses digits with
    lamb; the Rust handler allows for that, see tests/differential/tsa.rs)."""
    n = tsa_n(rng, 1, 1000)
    x, kind = draw_series(rng, n)
    u = rng.random()
    if u < 0.3:
        lamb = float(rng.choice([1600.0, 129600.0, 6.25]))
    elif u < 0.4:
        lamb = 0.0
    elif u < 0.9:
        lamb = float(10.0 ** rng.uniform(-4, 6))
    else:
        lamb = float(10.0 ** rng.uniform(6, 10))
    inp = {"x": x, "lamb": lamb}

    def go():
        cycle, trend = hpfilter(x, lamb)
        return {"cycle": np.asarray(cycle, float), "trend": np.asarray(trend, float)}

    expected, err = run_sm(go)
    divergence = None
    if n == 2:
        divergence = "statsmodels accepts 2 observations (the trend is x); hpfilter requires at least 3, as the issue asks"
    return {"kind": "hpfilter", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "series": kind, "lamb": lamb}, "divergence": divergence}


def build_seasonal_decompose(rng, index):
    """seasonal_decompose: period 2..13, length from two cycles up to about 150 observations
    beyond them, additive and multiplicative models (some series have non-positive values, which
    statsmodels rejects for the multiplicative model), the default filter or a random one of any
    length up to the series (asymmetric, with negative coefficients, even and odd), two_sided
    both ways, and extrapolate_trend as 0, a random integer (also more points than the series
    has) or "freq". The NaN positions are compared exactly: NaN is sent as 0 and the position as
    a separate 0/1 field, so that a Rust `Err` is not taken for "statsmodels returned NaN".

    Documented divergences (the generator sets `divergence`, Rust must return `Err`): period 1
    (drawn rarely), a filter that leaves some phase of the cycle without a trend value
    (statsmodels returns NaN for the whole seasonal and residual), and extrapolation with fewer
    than two trend values (statsmodels fits no point and returns 0)."""
    period = 1 if rng.random() < 0.02 else int(rng.integers(2, 14))
    nmin = max(2 * period, 2)
    n = nmin if rng.random() < 0.1 else int(nmin + log_uniform_int(rng, 1, 150) - 1)
    t = np.arange(n)
    pattern = rng.normal(size=period) * 10.0 ** rng.uniform(-1, 1)
    scale = 10.0 ** rng.uniform(-2, 3)
    x = scale * (10.0 + rng.normal() * t / n * 5 + pattern[t % period]
                 + rng.normal(size=n) * 10.0 ** rng.uniform(-2, 0.5))
    if rng.random() < 0.15:
        x = x + 10.0 ** rng.uniform(2, 6)
    if rng.random() < 0.1:
        x = x - x.min()  # a zero and non-negative values
    model = "multiplicative" if rng.random() < 0.4 else "additive"
    if model == "multiplicative" and rng.random() < 0.9:
        x = np.abs(x) + 10.0 ** rng.uniform(-1, 1) * np.abs(x).max() * 0.1
    filt = None
    if rng.random() < 0.45:
        flen = int(rng.integers(1, n + 1)) if rng.random() < 0.9 else n + int(rng.integers(1, 4))
        kind = rng.choice(["mean", "random", "signed"])
        if kind == "mean":
            filt = np.ones(flen) / flen
        elif kind == "random":
            filt = rng.random(flen)
            filt = filt / filt.sum()
        else:
            filt = rng.normal(size=flen)
    two_sided = bool(rng.random() < 0.6)
    u = rng.random()
    if u < 0.4:
        extra = 0
    elif u < 0.55:
        extra = "freq"
    elif u < 0.9:
        extra = int(rng.integers(1, 3 * period + 2))
    else:
        extra = int(rng.integers(n, 3 * n + 2))
    inp = {"x": x, "period": period, "model": model, "two_sided": two_sided,
           "extrapolate_trend": extra}
    if filt is not None:
        inp["filt"] = filt

    def go():
        kw = {"model": model, "period": period, "two_sided": two_sided, "extrapolate_trend": extra}
        if filt is not None:
            kw["filt"] = filt
        res = seasonal_decompose(x, **kw)
        out = {}
        for name in ("trend", "seasonal", "resid"):
            v = np.asarray(getattr(res, name), float)
            out[name] = np.where(np.isnan(v), 0.0, v)
            out[name + "_nan"] = np.isnan(v).astype(float)
        return out

    expected, err = run_sm(go)
    nfilt = len(filt) if filt is not None else (period + 1 if period % 2 == 0 else period)
    nvalid = n - nfilt + 1
    divergence = None
    if period < 2:
        divergence = "period 1: statsmodels accepts it (the trend is x); seasonal_decompose requires period >= 2, as the issue asks"
    elif expected is not None and expected["seasonal_nan"].any():
        divergence = "the filter leaves a phase of the cycle without a trend value: statsmodels returns NaN for the seasonal component and the residual, seasonal_decompose rejects it"
    elif expected is not None and extra != 0 and nvalid < 2:
        divergence = "extrapolate_trend with fewer than 2 trend values: statsmodels fits no point and returns zeros, seasonal_decompose rejects it"
    return {"kind": "seasonal_decompose", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "period": period, "nfilt": nfilt, "model": model},
            "divergence": divergence}


def build_granger(rng, index):
    """grangercausalitytests: two series (a causal VAR pair, independent draws of `draw_series`
    with random scale and level, or the second series equal to the first), `maxlag` as an integer
    or a list (repeated lags, lags past the sample limit, 0), `addconst` (False raises
    NotImplementedError in 0.14.6). Per lag: the four tests and both fits."""
    n = tsa_n(rng, 5, 400)
    mode = str(rng.choice(["causal", "independent", "draw", "duplicate"], p=[0.35, 0.2, 0.35, 0.1]))
    if mode == "causal":
        e = rng.normal(size=(n + 20, 2))
        a, b, c = (float(v) for v in rng.uniform(-0.7, 0.7, size=3))
        g = float(rng.uniform(0, 1.0))
        z = np.zeros((n + 20, 2))
        for t in range(1, n + 20):
            z[t, 1] = c * z[t - 1, 1] + e[t, 1]
            z[t, 0] = a * z[t - 1, 0] + g * b * z[t - 1, 1] + e[t, 0]
        x = z[20:]
        if rng.random() < 0.3:
            x = x * 10.0 ** rng.uniform(-3, 3, size=2) + 10.0 ** rng.uniform(0, 3, size=2) * rng.choice([-1, 1], size=2)
    elif mode == "independent":
        x = np.column_stack([rng.normal(size=n), rng.normal(size=n)])
    elif mode == "draw":
        x = np.column_stack([draw_series(rng, n)[0], draw_series(rng, n)[0]])
    else:
        y, _ = draw_series(rng, n, "ar")
        x = np.column_stack([y, y])
    limit = max(1, -(-(n - 1) // 3) - 1)  # the largest lag with n > 3 * lag + 1
    kind = str(rng.choice(["int", "list", "over", "zero", "empty"], p=[0.5, 0.4, 0.05, 0.025, 0.025]))
    top = int(min(limit, 12))
    if kind == "int":
        maxlag = int(rng.integers(1, top + 1))
    elif kind == "list":
        maxlag = [int(v) for v in rng.integers(1, top + 1, size=int(rng.integers(1, 5)))]
    elif kind == "over":
        maxlag = limit + int(rng.integers(1, 3))
    elif kind == "zero":
        maxlag = 0 if rng.random() < 0.5 else [0, 1]
    else:
        maxlag = []
    addconst = bool(rng.random() >= 0.05)
    inp = {"x": x, "maxlag": maxlag, "addconst": addconst}

    def go():
        res = grangercausalitytests(x, maxlag, addconst=addconst, verbose=False)
        out = {"lags": np.array([float(k) for k in res])}
        for lag, (t, (down, joint, _)) in res.items():
            for name in ("ssr_ftest", "params_ftest"):
                out[f"l{lag}_{name}_stat"] = np.asarray(t[name][0], float)
                out[f"l{lag}_{name}_pvalue"] = np.asarray(t[name][1], float)
                out[f"l{lag}_{name}_df"] = np.asarray([t[name][2], t[name][3]], float)
            for name in ("ssr_chi2test", "lrtest"):
                out[f"l{lag}_{name}_stat"] = np.asarray(t[name][0], float)
                out[f"l{lag}_{name}_pvalue"] = np.asarray(t[name][1], float)
                out[f"l{lag}_{name}_df"] = np.asarray([t[name][2]], float)
            for tag, r in (("restricted", down), ("unrestricted", joint)):
                out[f"l{lag}_{tag}_params"] = np.asarray(r.params, float)
                out[f"l{lag}_{tag}_ssr"] = np.asarray(r.ssr, float)
                out[f"l{lag}_{tag}_llf"] = np.asarray(r.llf, float)
                out[f"l{lag}_{tag}_df_resid"] = np.asarray(r.df_resid, float)
        return out

    expected, err = run_sm(go)
    meta = {"n": n, "mode": mode, "maxlag_kind": kind}
    if expected is not None:
        # Conditioning of both designs of every lag, as seen by pinv-based least squares.
        cond, gray = 1.0, False
        for lag in (int(v) for v in expected["lags"]):
            m = n - lag
            cols = [x[lag - k: n - k, 0] for k in range(1, lag + 1)]
            oth = [x[lag - k: n - k, 1] for k in range(1, lag + 1)]
            one = np.ones(m)
            for d in (np.column_stack(cols + [one]), np.column_stack(cols + oth + [one])):
                info = design_info(d)
                cond = max(cond, info["cond"])
                gray = gray or info["gray"]
        meta.update(cond=cond, gray=gray)
    return {"kind": f"granger-{mode}", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


MODELS = {
    "acf": build_acf, "pacf": build_pacf, "adfuller": build_adf, "kpss": build_kpss,
    "ljungbox": build_ljungbox, "autoreg": build_autoreg, "hpfilter": build_hpfilter,
    "seasonal_decompose": build_seasonal_decompose, "granger": build_granger,
}


# ------------------------------------------------------------------ ARIMA / SARIMAX
def unit_root_distance(params, names, kind):
    """Smallest |root| - 1 of the full AR (kind "ar") or MA ("ma") lag polynomial,
    nonseasonal times seasonal, at statsmodels' estimates; inf without such terms."""
    sign = -1.0 if kind == "ar" else 1.0
    poly = np.array([1.0])
    for prefix in (f"{kind}.L", f"{kind}.S.L"):
        terms = [(int(n[len(prefix):]), float(params[k])) for k, n in enumerate(names)
                 if n.startswith(prefix) and n[len(prefix):].isdigit()]
        if terms:
            factor = np.zeros(1 + max(lag for lag, _ in terms))
            factor[0] = 1.0
            for lag, v in terms:
                factor[lag] = sign * v
            poly = np.convolve(poly, factor)
    roots = np.roots(poly[::-1]) if len(poly) > 1 else np.array([])
    return float(np.min(np.abs(roots)) - 1.0) if roots.size else float("inf")


def _doubling_lyapunov(a, q, complex_step=False):
    """X = A X A' + Q by the doubling algorithm (what ferrometrics uses); raises when A is not
    stable enough for it to converge."""
    x, ak = np.array(q, copy=True), np.array(a, copy=True)
    for _ in range(200):
        inc = ak @ x @ ak.T
        x = x + inc
        if np.max(np.abs(inc)) <= 1e-20 * np.max(np.abs(x)):
            return x
        ak = ak @ ak
    raise ValueError("the doubling algorithm did not converge")


def _largest_difference(a, b):
    """Largest absolute difference of the entries that are finite in both (0 when none are)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shapes {a.shape} and {b.shape} differ")
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[both] - b[both]), initial=0.0))


def stationary_init_error(make, params, steps, exog_future):
    """How much statsmodels' own stationary initialization costs its results, measured against
    the same model started from a doubling-algorithm solution of the Lyapunov equation
    (statsmodels' Python-level initialization with its solver swapped, entered as a known
    initialization). Returns (errors, None), or (None, reason) when the measurement fails, with
    errors:
    - "loglikeobs": the largest difference of the log-likelihood terms after the burn-in,
      relative to max(|term|, 1). Rounding level (1e-13 or less) for ordinary cases, with or
      without a concentrated scale.
    - "resid": the largest absolute difference of the residuals (one-step forecast errors),
      over all observations, as `resid` is compared.
    - "forecast": the largest absolute difference of the forecast means and the bounds of their
      95% intervals, for the `steps` forecasts that are compared."""
    import statsmodels.tsa.statespace.tools as sstools

    try:
        params = np.asarray(params, dtype=float)
        model = make()
        default = np.asarray(model.loglikeobs(params), dtype=float)
        model.update(params)
        solver = sstools.solve_discrete_lyapunov
        sstools.solve_discrete_lyapunov = _doubling_lyapunov
        try:
            mean, diffuse_cov, stationary_cov = model.ssm.initialization(model=model.ssm)
        finally:
            sstools.solve_discrete_lyapunov = solver
        reference_model = make()
        reference_model.update(params)
        # filter() keeps a known initialization (SARIMAX.update does not reset it)
        reference_model.ssm.initialize_known(
            mean, stationary_cov + reference_model.initial_variance * diffuse_cov)
        default_res = make().filter(params, cov_type="none")
        reference_res = reference_model.filter(params, cov_type="none")
        reference = np.asarray(reference_res.llf_obs, dtype=float)
        burn = int(model.loglikelihood_burn)
        a, b = default[burn:], reference[burn:]
        both = np.isfinite(a) & np.isfinite(b)
        if a.shape != b.shape or not both.any():
            return None, "no comparable log-likelihood terms"
        errors = {"loglikeobs": float(np.max(np.abs(a[both] - b[both]) / np.maximum(np.abs(b[both]), 1.0))),
                  "resid": _largest_difference(default_res.resid, reference_res.resid)}
        fc = [r.get_forecast(steps, exog=exog_future) for r in (default_res, reference_res)]
        errors["forecast"] = max(
            _largest_difference(fc[0].predicted_mean, fc[1].predicted_mean),
            _largest_difference(fc[0].conf_int(alpha=0.05), fc[1].conf_int(alpha=0.05)))
        return errors, None
    except Exception as e:  # noqa: BLE001 - recorded in the case, never fatal
        return None, f"{type(e).__name__}: {e}"[:200]


def exact_diffuse_model(make):
    """The model `make()` builds, started from statsmodels' exact diffuse initialization instead
    of its default approximate one (prior variance `initial_variance`, 1e6). This is what
    SARIMAX's own `use_exact_diffuse=True` does; it is set through the attribute and
    `initialize_default()` because ARIMA's constructor does not take the argument (checked on
    ARIMA and SARIMAX cases: the terms agree with a 60-digit reference, findings (n)). The
    burn-in is 0: the diffuse periods are `nobs_diffuse` of the filter's results."""
    model = make()
    model.use_exact_diffuse = True
    model.initialize_default()
    model.loglikelihood_burn = 0
    return model


# Ratio of the two prior variances of the approximate diffuse models in `diffuse_init_differences`.
KAPPA_RATIO = 10.0


def smaller_prior_model(make):
    """The model `make()` builds with the approximate diffuse prior variance divided by
    `KAPPA_RATIO` (1e5 instead of statsmodels' 1e6), set through `initialize_default`. Its
    burn-in is the default model's (the number of diffuse states does not depend on the
    variance); the caller checks it."""
    model = make()
    model.initialize_default(approximate_diffuse_variance=model.ssm.initial_variance / KAPPA_RATIO)
    return model


def _combination(approx, smaller, exact):
    """The Richardson combination D(kappa) - D(kappa / KAPPA_RATIO) / KAPPA_RATIO of the
    differences D = approximate - exact, entry by entry (see `diffuse_init_differences`)."""
    return (approx - exact) - (smaller - exact) / KAPPA_RATIO


def diffuse_init_differences(make, params, steps, exog_future):
    """The differences between statsmodels' default (approximate diffuse) filter and its exact
    diffuse filter at `params`, with the part that comes from the difference between the two
    models taken out to first order. Whether the exact filter is a reference at these parameters
    is not decided here (that is `diffuse_init_error`). Raises ValueError when the terms cannot
    be paired.

    In exact arithmetic every output of the approximate model with prior variance kappa is
    analytic in 1/kappa around the exact diffuse one: L(kappa) = L_exact + a1 / kappa + a2 / kappa^2
    + ... The rounding of the float filter is r(kappa), of order eps * kappa / sigma2. With
    D(kappa) = float approximate - float exact, the combination

        R = D(kappa) - D(kappa / 10) / 10 = r(kappa) - r(kappa / 10) / 10 - 9 a2 / kappa^2 + ...

    has no a1 term, and keeps r(kappa) (r(kappa / 10) / 10 is about r(kappa) / 100). R is taken
    entry by entry before the maximum. It returns, as the dict "R" and as "plain" for D alone:
    - "loglikeobs": the largest absolute value over the log-likelihood terms after the burn-in,
      relative to max(|exact term|, 1). The terms of the burn-in are not compared: the exact filter
      defines them differently (the diffuse part of the likelihood is dropped), and the default
      model sets them to 0. When a missing value early on delays the end of the diffuse phase
      past the burn-in (`nobs_diffuse > burn`), the periods between the two whose observation the
      exact filter still treats as diffuse (a diffuse forecast error variance above its
      `tolerance_diffuse`, the test statsmodels' exact filter uses to pick the diffuse term) are
      left out as well: there the approximate term holds log(kappa), which the exact filter drops,
      so the two are not paired. The other periods of that stretch are ordinary terms in both
      filters and are compared (findings (u), issue #132);
    - "resid": the largest absolute value over the residuals (one-step forecast errors) from the
      burn-in on, without the diffuse periods left out above. The residuals of the diffuse
      periods are left out: there the two filters differ by the difference between the models
      while the approximate filter's own error is at most 1.3e-12 (findings (n));
    - "forecast": the largest absolute value over the forecast means and the bounds of their 95%
      intervals, for the `steps` forecasts that are compared;
    - "burn", "nobs_diffuse": the burn-in of the default model and the diffuse periods of the
      exact one; "late_diffuse": the periods after the burn-in left out as diffuse."""
    params = np.asarray(params, dtype=float)
    burn = int(make().loglikelihood_burn)
    approx_model, smaller_model = make(), smaller_prior_model(make)
    if int(smaller_model.loglikelihood_burn) != burn:
        raise ValueError("the burn-in depends on the prior variance")
    approx = approx_model.filter(params, cov_type="none")
    smaller = smaller_model.filter(params, cov_type="none")
    exact_model = exact_diffuse_model(make)
    exact = exact_model.filter(params, cov_type="none")
    nobs_diffuse = int(exact.nobs_diffuse)
    nobs = int(exact.nobs)
    keep = np.ones(nobs, dtype=bool)
    keep[:burn] = False
    late = []
    if nobs_diffuse > burn:
        # The diffuse forecast error variances of the exact filter, (nobs, k_endog), and the
        # threshold statsmodels' exact filter compares them with (1e-10 by default).
        finf = np.diagonal(np.asarray(exact.forecasts_error_diffuse_cov)).real
        tol = float(exact_model.ssm._kalman_filter.tolerance_diffuse)
        observed = ~np.isnan(np.asarray(exact.model.endog, dtype=float).reshape(nobs, -1))
        for t in range(burn, nobs_diffuse):
            if np.any(observed[t] & (finf[t] > tol)):
                keep[t] = False
                late.append(t)
    terms = [np.asarray(r.llf_obs, dtype=float) for r in (approx, smaller, exact)]
    if not all(t.shape == (nobs,) for t in terms):
        raise ValueError("the log-likelihood terms have different shapes")
    terms = [t[keep] for t in terms]
    if not np.isfinite(terms[2]).any():
        raise ValueError("no comparable log-likelihood terms")
    scale = np.maximum(np.abs(terms[2]), 1.0)
    resid = [np.asarray(r.resid, dtype=float).reshape(nobs, -1)[keep] for r in (approx, smaller, exact)]
    fc = [r.get_forecast(steps, exog=exog_future) for r in (approx, smaller, exact)]
    fcs = [np.concatenate([np.ravel(f.predicted_mean), np.ravel(np.asarray(f.conf_int(alpha=0.05)))]) for f in fc]
    out = {"burn": burn, "nobs_diffuse": nobs_diffuse, "late_diffuse": late}
    for name, combine in (("R", _combination), ("plain", lambda a, s, e: a - e)):
        out[name] = {
            "loglikeobs": _largest_difference(combine(terms[0], terms[1], terms[2]) / scale, np.zeros_like(scale)),
            "resid": _largest_difference(combine(resid[0], resid[1], resid[2]), np.zeros_like(resid[0])),
            "forecast": _largest_difference(combine(fcs[0], fcs[1], fcs[2]), np.zeros_like(fcs[0]))}
    return out


# statsmodels' approximate diffuse prior has variance `initial_variance` = kappa = 1e6 on the
# diffuse states. Its exact diffuse filter is the limit kappa -> infinity of that model, so the
# two filters differ by two things: the difference between the models, analytic in 1/kappa (and
# of relative order sigma2 / kappa times a conditioning factor of the model), and the rounding
# loss of the approximate filter, of order eps * kappa / sigma2. `diffuse_init_differences` takes
# the first-order part of the model difference out (the combination R), and what is left measures
# the rounding where it dominates, that is for a small sigma2. The estimate of the crossover,
# sigma2 = kappa * sqrt(eps) = 1.5e-2, is too high; the measurement put it at 3e-3. On 712 arima
# and sarimax cases with approximate diffuse states (seeds 20261220 to 20261224, sigma2 from 1e-8
# to 1e2), against a 40-digit Kalman filter that replicates the steady-state shortcut
# (tools/differential/findings/README.md (n)):
# - below 3e-3 R was at least 1/1.1 of the approximate filter's true error in every case where
#   that error exceeded 1e-8 (log-likelihood terms; where it exceeded 1e-9: 1/1.1 for residuals
#   and forecasts), so the harness's ten times R covered that error with a margin of at least 9.
#   The difference D alone, without the combination, was 1/1.8 at worst and left 9 of 175 loosened
#   cases with a measure over ten times the true error; with R it is 3 of 171;
# - above 3e-3 the true error was at most 1.9e-8, below the strict tolerance 1e-7. R is still at
#   least 1/1.02 of it there, but it is mostly second-order model difference (up to 0.29 for
#   log-likelihood terms; 71 of the 75 cases above that R would loosen have a measure over ten
#   times the true error), so the range is not extended.
DIFFUSE_SIGMA2_MAX = 3e-3


def diffuse_init_error(make, params, steps, exog_future):
    """How much statsmodels' approximate diffuse initialization costs its results, measured
    against its own exact diffuse initialization at the same parameters (a model started from
    `use_exact_diffuse`), for the cases where that is a reference: the model has approximate
    diffuse states (`loglikelihood_burn > 0`), a scale that is not concentrated (the filter then
    runs at scale 1, not at `sigma2`) and `sigma2 <= DIFFUSE_SIGMA2_MAX`. Returns (errors, None),
    (None, None) when the measurement does not apply, or (None, reason) when it fails. `errors`
    is as in `diffuse_init_differences`: "loglikeobs", "resid" and "forecast"."""
    try:
        params = np.asarray(params, dtype=float)
        model = make()
        names = list(model.param_names)
        if int(model.loglikelihood_burn) == 0 or "sigma2" not in names:
            return None, None
        if not float(params[names.index("sigma2")]) <= DIFFUSE_SIGMA2_MAX:
            return None, None
        return diffuse_init_differences(make, params, steps, exog_future)["R"], None
    except Exception as e:  # noqa: BLE001 - recorded in the case, never fatal
        return None, f"{type(e).__name__}: {e}"[:200]


def opg_step_spread(model, params):
    """How far statsmodels' own OPG standard errors move when the complex step of its scores
    (sqrt(eps) * max(|x|, 0.1), as in MLEModel.score_obs) is multiplied by 0.1 or 10: the
    largest relative change of any bse, with the covariance inverted as in
    MLEResults._cov_params_opg (pinv_extended). About 1e-11 for ordinary cases. Returns
    (spread, None), or (inf, reason) when a computation fails (the bse are then not compared)."""
    from statsmodels.tools.numdiff import approx_fprime_cs
    from statsmodels.tools.tools import pinv_extended

    try:
        params = np.asarray(params, dtype=float)
        burn = int(model.loglikelihood_burn)

        def bse(scale):
            eps = np.sqrt(np.finfo(float).eps) * np.maximum(np.abs(params), 0.1) * scale
            s = approx_fprime_cs(params, model.loglikeobs, epsilon=eps,
                                 kwargs={"transformed": True, "includes_fixed": True, "complex_step": True})
            s = s[burn:]
            cov, _ = pinv_extended(s.T @ s)
            return np.sqrt(np.diag(cov))

        base = bse(1.0)
        moves = [float(np.max(np.abs(bse(k) - base) / np.abs(base))) for k in (0.1, 10.0)]
        if all(np.isfinite(moves)):
            return max(moves), None
        return float("inf"), "a standard error is zero or not finite"
    except Exception as e:  # noqa: BLE001 - recorded in the case, never fatal
        return float("inf"), f"{type(e).__name__}: {e}"[:200]


def correlation_condition(res):
    """Condition number of the correlation matrix of statsmodels' OPG covariance
    (scale-free, unlike the covariance itself); inf when a variance is not
    positive or the matrix is not finite."""
    try:
        cov = np.asarray(res.cov_params(), dtype=float)
        var = np.diag(cov)
        if cov.size == 0:
            return 1.0
        if not np.all(np.isfinite(cov)) or np.any(var <= 0):
            return float("inf")
        d = 1.0 / np.sqrt(var)
        return float(np.linalg.cond(cov * np.outer(d, d)))
    except Exception:  # noqa: BLE001
        return float("inf")


# An AR root this close to the unit circle makes the stationary initialization
# (a discrete Lyapunov equation) ill-conditioned. Seed 20261219 had 5 strict-layer
# mismatches, all with |root| - 1 between 1.7e-10 and 4.7e-5; for two of them a
# 60-digit solution of the Lyapunov equation showed statsmodels' log-likelihood off
# by 3.9e-5 and 1.2e-5 (relative) and ferrometrics' by 1.8e-7 and 5.8e-10.
STATIONARY_ILL_CONDITIONED = 1e-4
# Estimates this close to the stationarity or invertibility boundary sit on a
# likelihood boundary or ridge, where local optimizers from the same start end at
# different points (seed 20261219, arima index 311: MA root 1.0029, statsmodels
# llf -99.01, ferrometrics -102.36). The end-to-end fit is compared there only against
# the loose E2E_BOUNDARY_LLF of tests/differential/tsa.rs (a fit that ran away, #104);
# tools/differential/findings/README.md (d) tracks it.
E2E_BOUNDARY = 1e-2


def build_sarimax(rng, index, cls):
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    seasonal = rng.random() < 0.3
    d = int(rng.choice([0, 0, 1, 1, 2], p=[0.3, 0.2, 0.25, 0.15, 0.1]))
    order = (int(rng.integers(0, 3)), d, int(rng.integers(0, 3)))
    if order[0] + order[2] == 0 and rng.random() < 0.7:
        order = (1, d, 0)
    sorder = (0, 0, 0, 0)
    if seasonal:
        s = int(rng.choice([2, 3, 4, 6, 12]))
        sorder = (int(rng.integers(0, 2)), int(rng.choice([0, 0, 1])), int(rng.integers(0, 2)), s)
        if sorder[0] + sorder[2] + sorder[1] == 0:
            sorder = (1, 0, 0, s)
    n_lo = 30 + 4 * (order[0] + order[2] + sorder[0] * sorder[3] + sorder[2] * sorder[3] + 5 * sorder[1] * sorder[3] // 2)
    n = int(min(260, max(n_lo, tsa_n(rng, n_lo, 260))))
    x, kind = draw_series(rng, n)
    if kind == "const":
        x = x + rng.normal(size=n) * 1e-3
    integ = d + sorder[1]
    trend = [None, "n", "c", "t", "ct"][int(rng.integers(0, 5))]
    if cls == "ARIMA" and integ > 0 and trend in ("c", "ct") and rng.random() < 0.9:
        trend = [None, "n", "t"][int(rng.integers(0, 3))]  # invalid in statsmodels: keep a few to test the Err
    if cls == "SARIMAX" and trend is None:
        trend = "n"
    k_exog = int(rng.integers(1, 3)) if rng.random() < 0.25 else 0
    exog = rng.normal(size=(n, k_exog)) if k_exog else None
    steps = int(rng.integers(1, 13))
    exog_future = rng.normal(size=(steps, k_exog)) if k_exog else None
    missing = bool(rng.random() < 0.15)
    if missing:
        x = x.copy()
        x[rng.choice(np.arange(5, n), size=max(1, n // 25), replace=False)] = np.nan
    conc = bool(rng.random() < 0.15)
    enforce = bool(rng.random() < 0.85)
    inp = {"x": x, "cls": cls, "order": list(order), "seasonal_order": list(sorder), "trend": trend,
           "exog": exog, "exog_future": exog_future, "steps": steps, "concentrate_scale": conc, "enforce": enforce}

    def mk():
        if cls == "ARIMA":
            return ARIMA(x, exog=exog, order=order, seasonal_order=sorder, trend=trend, concentrate_scale=conc)
        return SARIMAX(x, exog=exog, order=order, seasonal_order=sorder, trend=trend, concentrate_scale=conc,
                       enforce_stationarity=enforce, enforce_invertibility=enforce)

    holder = {}

    def go():
        model = mk()
        res = model.fit(**({} if cls == "ARIMA" else {"disp": 0}))
        kw = dict(maxiter=2000, factr=10, pgtol=1e-10, optim_score="approx", optim_complex_step=True)
        try:
            tight = model.fit(method_kwargs=kw) if cls == "ARIMA" else model.fit(disp=0, **kw)
            llf_tight = float(tight.llf)
        except Exception:  # noqa: BLE001
            llf_tight = float("-inf")
        best = max(float(res.llf), llf_tight)
        fc = res.get_forecast(steps, exog=exog_future)
        ci = np.asarray(fc.conf_int(alpha=0.05))
        fields, errs = collect_fields({
            "llf": lambda: res.llf, "aic": lambda: res.aic, "bic": lambda: res.bic, "hqic": lambda: res.hqic,
            "bse": lambda: res.bse, "loglikeobs": lambda: model.loglikeobs(res.params),
            "nobs_effective": lambda: float(res.nobs_effective), "resid": lambda: res.resid,
            "forecast_mean": lambda: fc.predicted_mean, "forecast_var": lambda: fc.var_pred_mean,
            "forecast_lower": lambda: ci[:, 0], "forecast_upper": lambda: ci[:, 1],
            "llf_gap": lambda: 0.0, "llf_gap_tight": lambda: 0.0,
        })
        holder.update(opg_corr_cond=correlation_condition(res),
                      opg_step_spread=opg_step_spread(model, res.params),
                      init_error=stationary_init_error(mk, res.params, steps, exog_future),
                      diffuse_error=diffuse_init_error(mk, res.params, steps, exog_future),
                      params=np.asarray(res.params), names=list(model.param_names), best=best, default=float(res.llf),
                      converged=bool(res.mle_retvals["converged"]), errs=errs,
                      burn=int(model.loglikelihood_burn))
        return fields

    expected, err = run_sm(go)
    meta = {"n": n, "series": kind, "missing": missing, "integration": integ}
    if expected is not None:
        inp["sm_params"] = holder["params"]
        inp["sm_best_llf"] = holder["best"]
        inp["sm_default_llf"] = holder["default"]
        meta["sm_converged"] = holder["converged"]
        meta["burn"] = holder["burn"]
        inp["param_names"] = holder["names"]
        if holder["errs"]:
            meta["sm_field_errors"] = holder["errs"]
        if not holder["converged"]:
            meta["gray"] = True  # statsmodels' own fit did not converge: its optimum is not a reference
        if holder["burn"] > 1 or missing:
            meta["diffuse_or_missing"] = True
        names = holder["names"]
        sigma2 = float(holder["params"][names.index("sigma2")]) if "sigma2" in names else 1.0
        if integ > 0 and sigma2 < 1e-3:
            # Not gray any more (issue #98): the approximate diffuse prior (variance 1e6) against an
            # innovation variance this small costs eps * 1e6 / sigma2 > 1e-7 of relative accuracy in
            # the first filter steps, in any float64 implementation, but `diffuse_init_error` below
            # measures exactly that per case and the harness compares no tighter than ten times it
            # (findings (n)). The key stays as a note for the report.
            meta["diffuse_ill_conditioned"] = True
        meta["opg_corr_cond"] = holder["opg_corr_cond"]
        spread, why = holder["opg_step_spread"]
        meta["opg_step_spread"] = spread
        if why:
            meta["opg_step_spread_failed"] = why
        init_errors, why = holder["init_error"]
        init_errors = init_errors or {}
        meta["stationary_init_error"] = init_errors.get("loglikeobs")
        meta["stationary_init_resid_error"] = init_errors.get("resid")
        meta["stationary_init_forecast_error"] = init_errors.get("forecast")
        if why:
            meta["stationary_init_error_failed"] = why
        diffuse_errors, why = holder["diffuse_error"]
        diffuse_errors = diffuse_errors or {}
        meta["diffuse_init_error"] = diffuse_errors.get("loglikeobs")
        meta["diffuse_init_resid_error"] = diffuse_errors.get("resid")
        meta["diffuse_init_forecast_error"] = diffuse_errors.get("forecast")
        if why:
            meta["diffuse_init_error_failed"] = why
        ar_dist = unit_root_distance(holder["params"], names, "ar")
        ma_dist = unit_root_distance(holder["params"], names, "ma")
        meta["unit_root_distance"] = {"ar": ar_dist, "ma": ma_dist}
        if ar_dist < STATIONARY_ILL_CONDITIONED and (cls == "ARIMA" or enforce):
            meta["gray"] = True
            meta["stationary_ill_conditioned"] = True
        if min(ar_dist, ma_dist) < E2E_BOUNDARY:
            meta["e2e_boundary"] = True
        if float(holder["best"]) - float(holder["default"]) > 0.01 * abs(float(holder["default"])):
            meta["sm_tight_inconsistent"] = True  # the tight refit left the basin of the default fit
    return {"kind": f"{cls.lower()}-{order}x{sorder}", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


MODELS["arima"] = lambda rng, i: build_sarimax(rng, i, "ARIMA")
MODELS["sarimax"] = lambda rng, i: build_sarimax(rng, i, "SARIMAX")
