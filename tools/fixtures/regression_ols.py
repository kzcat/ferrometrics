"""OLS reference values. See tools/gen_fixtures.py."""
import numpy as np
import statsmodels.api as sm


def result_fields(res):
    """Fields shared by every linear-regression fixture (OLS, WLS, GLS, robust)."""
    lo, hi = np.asarray(res.conf_int(0.05)).T
    return {
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "tvalues": np.asarray(res.tvalues).tolist(),
        "pvalues": np.asarray(res.pvalues).tolist(),
        "conf_int_lower": lo.tolist(),
        "conf_int_upper": hi.tolist(),
        "rsquared": res.rsquared,
        "rsquared_adj": res.rsquared_adj,
        "fvalue": res.fvalue,
        "f_pvalue": res.f_pvalue,
        "llf": res.llf,
        "aic": res.aic,
        "bic": res.bic,
        "ssr": res.ssr,
        "scale": res.scale,
        "df_model": res.df_model,
        "df_resid": res.df_resid,
        "nobs": res.nobs,
    }


def ols_case(name, y, X):
    res = sm.OLS(y, X).fit()
    return name, {
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        **result_fields(res),
    }


def cases():
    d = sm.datasets.longley.load_pandas()
    yield ols_case("longley_ols", d.endog, sm.add_constant(d.exog))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 1.5 + X @ np.array([0.5, -2.0, 0.0]) + rng.normal(size=200)
    yield ols_case("synthetic_ols", y, sm.add_constant(X))
    yield ols_case("synthetic_ols_noconst", y, X)
