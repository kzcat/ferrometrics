"""Robust covariance reference values (HC0-HC3, HAC). See tools/gen_fixtures.py."""
import numpy as np
import statsmodels.api as sm

from fixtures.regression_ols import result_fields


def robust_case(name, model, y, X, cov_type, extra=None, **fit_kwargs):
    """Fit `model` with `cov_type` and record inputs plus every result field."""
    cov_kwds = fit_kwargs.pop("cov_kwds", None)
    res = model.fit(cov_type=cov_type, cov_kwds=cov_kwds, **fit_kwargs)
    data = {
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "cov_type": cov_type,
        "maxlags": (cov_kwds or {}).get("maxlags"),
        "use_correction": (cov_kwds or {}).get("use_correction"),
        "use_t": bool(res.use_t),
        **(extra or {}),
        **result_fields(res),
        "cov_params": np.asarray(res.cov_params()).tolist(),
    }
    return name, data


def cases():
    d = sm.datasets.longley.load_pandas()
    Xl = sm.add_constant(d.exog)
    yl = d.endog

    # Heteroscedastic errors: noise grows with |x0|.
    rng = np.random.default_rng(10)
    n = 200
    X = rng.normal(size=(n, 3))
    y = 1.0 + X @ np.array([0.5, -2.0, 0.0]) + rng.normal(size=n) * (0.3 + np.abs(X[:, 0]))
    Xs = sm.add_constant(X)

    # AR(1) errors for HAC.
    rng = np.random.default_rng(11)
    e = np.zeros(n)
    u = rng.normal(size=n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + u[t]
    ya = 1.0 + X @ np.array([0.5, -2.0, 0.0]) + e

    for hc in ("HC0", "HC1", "HC2", "HC3"):
        low = hc.lower()
        yield robust_case(f"longley_ols_{low}", sm.OLS(yl, Xl), yl, Xl, hc)
        yield robust_case(f"synthetic_ols_{low}", sm.OLS(y, Xs), y, Xs, hc)
    yield robust_case("synthetic_ols_hc3_noconst", sm.OLS(y, X), y, X, "HC3")
    yield robust_case("synthetic_ols_hc1_use_t", sm.OLS(y, Xs), y, Xs, "HC1", use_t=True)

    for lags in (0, 2, 5):
        for corr in (False, True):
            tag = f"lags{lags}_{'corr' if corr else 'nocorr'}"
            kw = {"maxlags": lags, "use_correction": corr}
            yield robust_case(f"synthetic_ols_hac_{tag}", sm.OLS(ya, Xs), ya, Xs, "HAC", cov_kwds=kw)
    kw = {"maxlags": 2, "use_correction": False}
    yield robust_case("longley_ols_hac_lags2_nocorr", sm.OLS(yl, Xl), yl, Xl, "HAC", cov_kwds=kw)
    kw = {"maxlags": 3, "use_correction": True}
    yield robust_case("synthetic_ols_hac_noconst", sm.OLS(ya, X), ya, X, "HAC", cov_kwds=kw)
    # statsmodels leaves use_correction at False when it is not given.
    yield robust_case("synthetic_ols_hac_default_correction", sm.OLS(ya, Xs), ya, Xs, "HAC",
                      cov_kwds={"maxlags": 4})

    # Robust covariance on WLS and GLS fits.
    w = 1.0 / (0.3 + np.abs(X[:, 0])) ** 2
    yield robust_case("synthetic_wls_hc1", sm.WLS(y, Xs, weights=w), y, Xs, "HC1",
                      extra={"weights": w.tolist()})
    yield robust_case("synthetic_wls_hc3", sm.WLS(y, Xs, weights=w), y, Xs, "HC3",
                      extra={"weights": w.tolist()})
    yield robust_case("synthetic_wls_hac", sm.WLS(ya, Xs, weights=w), ya, Xs, "HAC",
                      extra={"weights": w.tolist()}, cov_kwds={"maxlags": 3, "use_correction": True})
    m = 40
    idx = np.arange(m)
    sigma = 0.5 ** np.abs(np.subtract.outer(idx, idx))
    yg, Xg = ya[:m], Xs[:m]
    yield robust_case("synthetic_gls_hc0", sm.GLS(yg, Xg, sigma=sigma), yg, Xg, "HC0",
                      extra={"sigma": sigma.tolist()})
    yield robust_case("synthetic_gls_hc2", sm.GLS(yg, Xg, sigma=sigma), yg, Xg, "HC2",
                      extra={"sigma": sigma.tolist()})
    yield robust_case("synthetic_gls_hac", sm.GLS(yg, Xg, sigma=sigma), yg, Xg, "HAC",
                      extra={"sigma": sigma.tolist()}, cov_kwds={"maxlags": 2, "use_correction": False})
