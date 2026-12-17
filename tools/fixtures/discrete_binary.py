"""Logit / Probit reference values. See tools/gen_fixtures.py."""
import warnings

import numpy as np
import statsmodels.api as sm


def binary_case(name, model_cls, y, X):
    """Fit model_cls(y, X).fit() with defaults (Newton, maxiter=35, tol=1e-8)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model_cls(y, X).fit(disp=0)
    lo, hi = np.asarray(res.conf_int(0.05)).T
    return name, {
        "model": model_cls.__name__.lower(),
        "y": y.tolist(),
        "x": X.tolist(),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "tvalues": np.asarray(res.tvalues).tolist(),
        "pvalues": np.asarray(res.pvalues).tolist(),
        "conf_int_lower": lo.tolist(),
        "conf_int_upper": hi.tolist(),
        "cov_params": np.asarray(res.cov_params()).tolist(),
        "llf": float(res.llf),
        "llnull": float(res.llnull),
        "prsquared": float(res.prsquared),
        "llr": float(res.llr),
        "llr_pvalue": float(res.llr_pvalue),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "df_model": float(res.df_model),
        "df_resid": float(res.df_resid),
        "nobs": float(res.nobs),
        "converged": bool(res.mle_retvals["converged"]),
        "iterations": int(res.mle_retvals["iterations"]),
    }


def cases():
    d = sm.datasets.spector.load()
    X = sm.add_constant(d.exog, prepend=False)
    yield binary_case("logit_spector", sm.Logit, d.endog, X)
    yield binary_case("probit_spector", sm.Probit, d.endog, X)

    rng = np.random.default_rng(7)
    n = 500
    Z = rng.normal(size=(n, 4))
    X = sm.add_constant(Z)
    eta = 0.2 + Z @ np.array([0.9, -0.7, 0.4, 0.0])
    y_logit = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    yield binary_case("logit_synthetic", sm.Logit, y_logit, X)
    # Probit data: latent normal threshold.
    y_probit = (eta / 1.6 + rng.normal(size=n) > 0).astype(float)
    yield binary_case("probit_synthetic", sm.Probit, y_probit, X)
    # Without a constant column (llnull is still the intercept-only model).
    yield binary_case("logit_noconst_synthetic", sm.Logit, y_logit, Z)
    yield binary_case("probit_noconst_synthetic", sm.Probit, y_probit, Z)
