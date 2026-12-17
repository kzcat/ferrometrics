"""Designs with an implicit constant (no constant column, but a linear combination
of columns equals one, e.g. a full dummy set from `C(g) - 1`).

statsmodels then sets k_constant=1, so R2, adjusted R2 and F are centered.
"""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf


def nan_to_none(v):
    v = float(v)
    return None if np.isnan(v) else v


def nan_list(a):
    return [nan_to_none(v) for v in np.asarray(a, float)]


def fields(res):
    lo, hi = np.asarray(res.conf_int(0.05)).T
    out = {
        "params": nan_list(res.params),
        "bse": nan_list(res.bse),
        "pvalues": nan_list(res.pvalues),
        "conf_int_lower": nan_list(lo),
        "conf_int_upper": nan_list(hi),
    }
    for k in ("rsquared", "rsquared_adj", "fvalue", "f_pvalue", "llf", "aic", "bic", "ssr", "scale", "df_model", "df_resid", "nobs"):
        out[k] = nan_to_none(getattr(res, k))
    out["k_constant"] = int(res.model.k_constant)
    return out


def case(name, model, y, X, kind="OLS", extra=None, **fit_kwargs):
    res = model.fit(**fit_kwargs)
    return name, {
        "kind": kind,
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "cov_type": fit_kwargs.get("cov_type", "nonrobust"),
        **(extra or {}),
        **fields(res),
    }


def cases():
    rng = np.random.default_rng(41)
    n = 90
    df = pd.DataFrame(
        {
            "g": rng.choice(["g1", "g2", "g3", "g4"], size=n),
            "h": rng.choice(["h1", "h2", "h3"], size=n),
            "x": rng.normal(size=n),
        }
    )
    df["y"] = df["g"].map({"g1": 1.0, "g2": 2.0, "g3": 0.5, "g4": 3.0}) + 0.8 * df["x"] + rng.normal(size=n)
    w = rng.uniform(0.5, 2.0, size=n)

    def design(formula):
        y, X = patsy.dmatrices(formula, df, return_type="dataframe")
        return y.iloc[:, 0].to_numpy(), X.to_numpy()

    # full dummy set only
    y, X = design("y ~ C(g) - 1")
    yield case("implicit_const_ols_dummies", sm.OLS(y, X), y, X)
    # full dummies plus a covariate
    y, X = design("y ~ C(g) + x - 1")
    yield case("implicit_const_ols_dummies_x", sm.OLS(y, X), y, X)
    # full dummies for g plus treatment-coded h: constant is the sum of the g dummies
    y, X = design("y ~ C(g) + C(h) - 1")
    yield case("implicit_const_ols_two_factors", sm.OLS(y, X), y, X)
    # WLS
    y, X = design("y ~ C(g) + x - 1")
    yield case("implicit_const_wls", sm.WLS(y, X, weights=w), y, X, kind="WLS", extra={"weights": w.tolist()})
    # GLS with a diagonal sigma
    sig = np.diag(1.0 / w)
    yield case("implicit_const_gls", sm.GLS(y, X, sigma=sig), y, X, kind="GLS", extra={"sigma": sig.tolist()})
    # robust covariance: statsmodels returns NaN for the F test when the constant is implicit
    yield case("implicit_const_ols_hc1", sm.OLS(y, X), y, X, cov_type="HC1")
    # redundant constant plus full dummies: explicit constant wins (k_constant stays 1)
    y, X = design("y ~ C(g) + x")
    yield case("explicit_const_full_dummies", sm.OLS(y, X), y, X)
    # two constant columns (ones and 2s): k_constant is 1, ones column is the constant
    X2 = np.column_stack([2.0 * np.ones(n), X[:, [0]] * 0 + 1.0, df["x"].to_numpy()])
    yield case("two_constant_columns", sm.OLS(y, X2), y, X2)
    # an all-zero column and full dummies: zero column is not a constant, implicit one is found
    y, X = design("y ~ C(g) + x - 1")
    X3 = np.column_stack([X, np.zeros(n)])
    yield case("zero_column_and_dummies", sm.OLS(y, X3), y, X3)
    # no constant of any kind: k_constant stays 0 (uncentered R2)
    y, X = design("y ~ x + C(h):x - 1")
    yield case("no_constant_interactions", sm.OLS(y, X), y, X)
    # subset of the data with only three levels left: still a full dummy set
    sub = df[df["g"] != "g4"]
    y, X = patsy.dmatrices("y ~ C(g) - 1", sub, return_type="dataframe")
    y, X = y.iloc[:, 0].to_numpy(), X.to_numpy()
    yield case("implicit_const_three_levels", sm.OLS(y, X), y, X)
