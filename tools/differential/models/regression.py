"""OLS / WLS / GLS with nonrobust, HC0-HC3 and HAC covariances."""
import numpy as np
import statsmodels.api as sm
from scipy import linalg as sla

from common import collect_fields, design_info, draw_n, leverage_one, make_design, run_sm


_P_WEIGHTS = np.array([8, 10, 10, 10, 9, 9, 8, 7, 6, 5, 4, 3], dtype=float)


def draw_p(rng):
    return int(rng.choice(np.arange(1, 13), p=_P_WEIGHTS / _P_WEIGHTS.sum()))


def draw_y(rng, X):
    """Response with random signal, noise shape, outliers and overall scale."""
    n, k = X.shape
    beta = rng.normal(size=k) * 10.0 ** rng.uniform(-1, 1)
    beta[rng.random(k) < 0.2] = 0.0
    sig = X @ beta
    mode = rng.choice(["normal", "t3", "cauchy", "hetero", "exact", "constant"], p=[0.45, 0.15, 0.05, 0.2, 0.1, 0.05])
    sd = float(np.std(sig))
    if not sd > 1e-8 * float(np.abs(sig).max()):  # constant signal (rounding-noise std)
        sd = 0.3 * float(np.abs(sig).mean()) or 1.0
    sd *= 10.0 ** rng.uniform(-1.5, 0.5)
    if mode == "normal":
        y = sig + sd * rng.normal(size=n)
    elif mode == "t3":
        y = sig + sd * rng.standard_t(3, size=n)
    elif mode == "cauchy":
        y = sig + sd * rng.standard_cauchy(size=n)
    elif mode == "hetero":
        h = np.abs(X[:, -1]) if k else np.ones(n)
        y = sig + sd * rng.normal(size=n) * (0.2 + h / (np.max(h) or 1.0))
    elif mode == "exact":
        y = sig.copy()
    else:
        y = np.full(n, float(rng.normal()))
    if rng.random() < 0.15:
        idx = rng.choice(n, size=max(1, n // 40), replace=False)
        y[idx] += sd * float(rng.choice([10.0, 50.0, 200.0])) * rng.choice([-1.0, 1.0], size=idx.size)
    if rng.random() < 0.4:
        y = y * 10.0 ** rng.uniform(-6, 6)
    return y, mode


def resid_amp(wy, we):
    """`max_i |wy_i| / |we_i|` of the weighted response and residuals, at most `1 / eps`.

    A residual `e = y - X b` has an absolute rounding error of about `eps * |y|`, so its
    relative error is `eps * |y_i| / |e_i|`: the largest over the observations is what the
    sandwich covariances inherit (findings (x)). A residual that is 0 or below `eps * |y_i|` is
    rounding noise, and counts as a relative error of 1 (the cap).
    """
    eps = float(np.finfo(float).eps)
    ok = np.isfinite(wy) & np.isfinite(we) & (wy != 0)
    if not np.any(ok):
        return 1.0
    ratio = np.abs(wy[ok]) / np.maximum(np.abs(we[ok]), eps * np.abs(wy[ok]))
    return float(max(1.0, ratio.max()))


def result_fields(res, alpha):
    ci = lambda: np.asarray(res.conf_int(alpha))  # noqa: E731
    return collect_fields({
        "params": lambda: res.params, "bse": lambda: res.bse,
        "tvalues": lambda: res.tvalues, "pvalues": lambda: res.pvalues,
        "conf_int_lower": lambda: ci()[:, 0], "conf_int_upper": lambda: ci()[:, 1],
        "rsquared": lambda: res.rsquared, "rsquared_adj": lambda: res.rsquared_adj,
        "fvalue": lambda: res.fvalue, "f_pvalue": lambda: res.f_pvalue, "llf": lambda: res.llf,
        "aic": lambda: res.aic, "bic": lambda: res.bic, "ssr": lambda: res.ssr,
        "scale": lambda: res.scale, "df_model": lambda: res.df_model,
        "df_resid": lambda: res.df_resid, "nobs": lambda: res.nobs,
        "cov_params": lambda: res.cov_params(),
        "fittedvalues": lambda: res.fittedvalues, "resid": lambda: res.resid,
    })


def draw_cov(rng, n):
    kind = str(rng.choice(["nonrobust", "hc0", "hc1", "hc2", "hc3", "hac"], p=[0.3, 0.1, 0.1, 0.1, 0.15, 0.25]))
    cov = {"cov_type": kind}
    if kind == "hac":
        top = max(0, min(n + 1, 12))
        cov["maxlags"] = int(rng.integers(0, top + 1))
        cov["use_correction"] = bool(rng.random() < 0.5)
    if kind != "nonrobust":
        cov["use_t"] = [None, True, False][int(rng.integers(0, 3))]
    return kind, cov


def fit_sm(model, cov):
    kind = cov["cov_type"]
    if kind == "nonrobust":
        return model.fit()
    kw = {}
    if kind == "hac":
        kw["cov_kwds"] = {"maxlags": cov["maxlags"], "use_correction": cov["use_correction"]}
    if cov.get("use_t") is not None:
        kw["use_t"] = cov["use_t"]
    return model.fit(cov_type=kind.upper(), **kw)


def build(rng, index, which):
    p = draw_p(rng)
    n_hi = 140 if which == "gls" else 2000
    # the design builder needs n >= p; draw_n gives n >= p + 2
    n = draw_n(rng, p, hi=n_hi)
    X, tags = make_design(rng, n, p)
    y, ymode = draw_y(rng, X)
    kind, cov = draw_cov(rng, n)
    alpha = float(rng.choice([0.05, 0.01, 0.1, 0.32]))
    inp = {"y": y, "x": X, "alpha": alpha, **cov}
    divergence = None
    meta = {"n": n, "p": X.shape[1], "ymode": ymode, **tags}
    Xw, yw = X, y

    if which == "wls":
        wkind = str(rng.choice(["spread", "lognormal", "mild", "ones", "zero", "negative"], p=[0.3, 0.25, 0.2, 0.15, 0.05, 0.05]))
        if wkind == "spread":
            w = 10.0 ** rng.uniform(-3, 3, size=n)
        elif wkind == "lognormal":
            w = rng.lognormal(0.0, 2.5, size=n)
        elif wkind == "mild":
            w = rng.uniform(0.5, 2.0, size=n)
        elif wkind == "ones":
            w = np.ones(n)
        else:
            w = rng.uniform(0.5, 2.0, size=n)
            w[rng.integers(0, n)] = 0.0 if wkind == "zero" else -1.0
            if wkind == "zero":
                divergence = "Wls::new rejects zero weights (statsmodels accepts them and returns llf = -inf)"
        inp["weights"] = w
        meta["wkind"] = wkind
        model = lambda: sm.WLS(y, X, weights=w)  # noqa: E731
        sw = np.sqrt(np.where(w > 0, w, np.nan))
        Xw = X * sw[:, None]
    elif which == "gls":
        skind = str(rng.choice(["ar1", "diag", "spd", "ar1_hetero"], p=[0.35, 0.2, 0.3, 0.15]))
        if skind == "ar1":
            rho = float(rng.uniform(-0.95, 0.95))
            sigma = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        elif skind == "diag":
            sigma = np.diag(10.0 ** rng.uniform(-2, 2, size=n))
        elif skind == "spd":
            A = rng.normal(size=(n, n)) / np.sqrt(n)
            sigma = A @ A.T + np.diag(rng.uniform(0.05, 1.0, size=n))
        else:
            rho = float(rng.uniform(-0.8, 0.8))
            d = 10.0 ** rng.uniform(-1, 1, size=n)
            sigma = np.outer(d, d) * rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        sigma = (sigma + sigma.T) / 2.0
        inp["sigma"] = sigma
        meta["skind"] = skind
        model = lambda: sm.GLS(y, X, sigma=sigma)  # noqa: E731
        L = np.linalg.cholesky(sigma)
        Xw = sla.solve_triangular(L, X, lower=True)
    else:
        model = lambda: sm.OLS(y, X)  # noqa: E731

    holder = {}

    def go():
        m = model()
        res = fit_sm(m, cov)
        holder["wss"] = float(np.sum(np.asarray(m.wendog) ** 2))
        holder["resid_amp"] = resid_amp(np.asarray(m.wendog, float), np.asarray(res.wresid, float))
        fields, errors = result_fields(res, alpha)
        holder["errors"] = errors
        return fields

    expected, err = run_sm(go)
    if holder.get("errors"):
        meta["sm_field_errors"] = holder["errors"]
    info = design_info(Xw)
    if expected is not None and holder.get("resid_amp") is not None:
        meta["resid_amp"] = holder["resid_amp"]
    if kind != "nonrobust":
        # an observation with leverage 1 has a rounding-noise residual: HC2/HC3 are infinite/NaN
        # in theory and decided by rounding in practice, and every sandwich uses that residual
        Q, R = np.linalg.qr(np.nan_to_num(np.asarray(Xw, float)))
        keep = np.abs(np.diag(R)) > 1e-12 * np.abs(R).max() if R.size else np.array([], bool)
        h = np.sum(Q[:, keep] ** 2, axis=1)
        meta["max_leverage"] = float(h.max()) if h.size else 0.0
        if h.size and leverage_one(h.max(), info["cond"]):
            info["gray"] = True
            meta["leverage1"] = True
    if np.any(np.all(X == 0, axis=0)):
        # an all-zero column: its coefficient and standard error are both rounding noise in
        # statsmodels, so t and p are meaningless (ferrometrics gives the documented NaN)
        info["gray"] = True
        meta["zero_column"] = True
    if expected is not None and np.any(np.abs(np.nan_to_num(np.asarray(expected["tvalues"], float))) > 1e12):
        info["gray"] = True  # a coefficient with a rounding-noise standard error
        meta["noise_se"] = True
    meta.update(cond=info["cond"], rank=info["rank"], gray=bool(info["gray"] or meta.get("gray")))
    if ymode == "exact" or (ymode == "constant" and tags["const"] != "none"):
        meta["gray"] = True  # y lies in the column space: residuals are rounding noise
        meta["exact_fit"] = True
    if expected is not None:
        # (near-)exact fit: ssr is rounding noise, so scale, t, llf, ... are not meaningful
        # relative residual below 1e-7 of |y|: comparable to the rounding error of y itself
        if float(expected["ssr"]) <= 1e-14 * holder["wss"]:
            meta["gray"] = True
            meta["exact_fit"] = True
    return {"kind": f"{which}-{kind}", "input": inp, "expected": expected, "sm_error": err,
            "divergence": divergence, "meta": meta}


MODELS = {
    "ols": lambda rng, i: build(rng, i, "ols"),
    "wls": lambda rng, i: build(rng, i, "wls"),
    "gls": lambda rng, i: build(rng, i, "gls"),
}
