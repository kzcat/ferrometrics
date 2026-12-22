"""use_t of robust covariance results, by entry point. See tools/gen_fixtures.py.

`res.get_robustcov_results(cov_type)` inherits `use_t` from the fitted results (True for
a plain fit), while `model.fit(cov_type=...)` uses the normal distribution (use_t=False).
Each case records both entry points, the explicit `use_t` overrides, and a chain that
applies `get_robustcov_results` to a result that came from `fit(cov_type=...)`.
Every record holds `use_t`, `params`, `bse`, `pvalues`, the 95% `conf_int` and the F test.
"""
import numpy as np
import statsmodels.api as sm


def record(res):
    lo, hi = np.asarray(res.conf_int(0.05)).T
    return {
        "use_t": bool(res.use_t),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "pvalues": np.asarray(res.pvalues).tolist(),
        "conf_int_lower": lo.tolist(),
        "conf_int_upper": hi.tolist(),
        "fvalue": res.fvalue,
        "f_pvalue": res.f_pvalue,
    }


def case(make, y, X, cov_type, chain_cov_type, extra=None, kwds=None):
    """`make()` builds a fresh model; `kwds` are the cov_kwds of `cov_type`."""
    kwds = kwds or {}
    plain = make().fit()
    return {
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "cov_type": cov_type,
        "maxlags": kwds.get("maxlags"),
        "use_correction": kwds.get("use_correction"),
        "chain_cov_type": chain_cov_type,
        **(extra or {}),
        # get_robustcov_results on a plain fit: use_t is inherited (True).
        "robustcov_default": record(plain.get_robustcov_results(cov_type, **kwds)),
        "robustcov_use_t_false": record(plain.get_robustcov_results(cov_type, use_t=False, **kwds)),
        "robustcov_use_t_true": record(plain.get_robustcov_results(cov_type, use_t=True, **kwds)),
        # fit(cov_type=...): the normal distribution unless use_t is given.
        "fit_default": record(make().fit(cov_type=cov_type, cov_kwds=kwds or None)),
        "fit_use_t_true": record(make().fit(cov_type=cov_type, cov_kwds=kwds or None, use_t=True)),
        # get_robustcov_results on a fit(cov_type=...) result inherits that use_t.
        "chain_from_fit_default": record(
            make().fit(cov_type=cov_type, cov_kwds=kwds or None).get_robustcov_results(chain_cov_type)),
        "chain_from_fit_use_t_true": record(
            make().fit(cov_type=cov_type, cov_kwds=kwds or None, use_t=True)
            .get_robustcov_results(chain_cov_type)),
    }


def cases():
    # The data of the issue: HC1 turns the slope from n.s. (t) to significant (z).
    x6 = sm.add_constant(np.arange(6.0))
    y6 = np.array([1.0, 3.0, 1.0, 3.0, 4.0, 3.0])
    yield "robust_use_t_issue_ols_hc1", {
        "model": "ols",
        **case(lambda: sm.OLS(y6, x6), y6, x6, "HC1", "HC3"),
    }

    # Heteroscedastic errors on a second design.
    rng = np.random.default_rng(50)
    n = 30
    X = sm.add_constant(rng.normal(size=(n, 2)))
    y = X @ np.array([1.0, 0.8, -0.5]) + rng.normal(size=n) * (0.3 + np.abs(X[:, 1]))
    yield "robust_use_t_ols_hc3", {
        "model": "ols",
        **case(lambda: sm.OLS(y, X), y, X, "HC3", "HC0"),
    }

    # AR(1) errors for HAC.
    e = np.zeros(n)
    u = rng.normal(size=n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + u[t]
    ya = X @ np.array([1.0, 0.8, -0.5]) + e
    kw = {"maxlags": 2, "use_correction": True}
    yield "robust_use_t_ols_hac", {
        "model": "ols",
        **case(lambda: sm.OLS(ya, X), ya, X, "HAC", "HC1", kwds=kw),
    }

    w = 1.0 / (0.3 + np.abs(X[:, 1])) ** 2
    yield "robust_use_t_wls_hc2", {
        "model": "wls",
        **case(lambda: sm.WLS(y, X, weights=w), y, X, "HC2", "HC3", extra={"weights": w.tolist()}),
    }

    idx = np.arange(n)
    sigma = 0.5 ** np.abs(np.subtract.outer(idx, idx))
    yield "robust_use_t_gls_hc1", {
        "model": "gls",
        **case(lambda: sm.GLS(ya, X, sigma=sigma), ya, X, "HC1", "HC0",
               extra={"sigma": sigma.tolist()}),
    }
