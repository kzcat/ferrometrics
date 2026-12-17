"""GLM (IRLS) reference values. See tools/gen_fixtures.py."""
import warnings

import numpy as np
import statsmodels.api as sm

F = sm.families


def glm_case(name, y, X, family, link_name, offset=None):
    """Fit sm.GLM(...).fit() with defaults and collect everything the Rust port checks.

    `y` is either a 1-d array or, for Binomial, a 2-column (successes, failures) array.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    kw = {} if offset is None else {"offset": np.asarray(offset, float)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(y, X, family=family, **kw).fit()
        bic = res.bic
    # res.bic is the deviance-based definition in statsmodels 0.14.
    assert bic == res.bic_deviance
    lo, hi = np.asarray(res.conf_int(0.05)).T
    out = {
        "family": type(family).__name__.lower(),
        "link": link_name,
        "x": X.tolist(),
        "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(),
        "tvalues": np.asarray(res.tvalues).tolist(),
        "pvalues": np.asarray(res.pvalues).tolist(),
        "conf_int_lower": lo.tolist(),
        "conf_int_upper": hi.tolist(),
        "cov_params": np.asarray(res.cov_params()).tolist(),
        "fittedvalues": np.asarray(res.fittedvalues).tolist(),
        "llf": float(res.llf),
        "llnull": float(res.llnull),
        "aic": float(res.aic),
        "bic": float(bic),
        "bic_deviance": float(res.bic_deviance),
        "bic_llf": float(res.bic_llf),
        "deviance": float(res.deviance),
        "null_deviance": float(res.null_deviance),
        "pearson_chi2": float(res.pearson_chi2),
        "scale": float(res.scale),
        "df_model": float(res.df_model),
        "df_resid": float(res.df_resid),
        "nobs": float(res.nobs),
        "converged": bool(res.converged),
        "iterations": int(res.fit_history["iteration"]),
    }
    if y.ndim == 2:
        out["successes"] = y[:, 0].tolist()
        out["failures"] = y[:, 1].tolist()
    else:
        out["y"] = y.tolist()
    if offset is not None:
        out["offset"] = np.asarray(offset, float).tolist()
    return name, out


def cases():
    # Binomial/logit with (successes, failures) counts: star98 (statsmodels docs example).
    d = sm.datasets.star98.load()
    yield glm_case("glm_binomial_star98", d.endog, sm.add_constant(d.exog, prepend=False),
                   F.Binomial(), "logit")

    # Binomial/logit, 0/1 response: spector.
    d = sm.datasets.spector.load()
    X = sm.add_constant(d.exog, prepend=False)
    yield glm_case("glm_binomial_spector", d.endog, X, F.Binomial(), "logit")
    yield glm_case("glm_binomial_probit_spector", d.endog, X, F.Binomial(F.links.Probit()), "probit")

    # Gamma with the default inverse_power link: scotland (statsmodels docs example).
    d = sm.datasets.scotland.load()
    X = sm.add_constant(d.exog, prepend=False)
    yield glm_case("glm_gamma_scotland", d.endog, X, F.Gamma(), "inverse_power")
    yield glm_case("glm_gamma_log_scotland", d.endog, X, F.Gamma(F.links.Log()), "log")

    rng = np.random.default_rng(20240)
    n = 300
    Z = rng.normal(size=(n, 3))
    X = sm.add_constant(Z)

    # Poisson/log.
    mu = np.exp(0.3 + Z @ np.array([0.4, -0.3, 0.2]))
    yp = rng.poisson(mu).astype(float)
    yield glm_case("glm_poisson_synthetic", yp, X, F.Poisson(), "log")

    # Poisson/log with an offset (log exposure).
    expo = rng.uniform(0.5, 3.0, size=n)
    ypo = rng.poisson(expo * mu).astype(float)
    yield glm_case("glm_poisson_offset_synthetic", ypo, X, F.Poisson(), "log", offset=np.log(expo))

    # Gaussian/identity (scale estimated by Pearson chi2) and Gaussian/log.
    yg = 1.0 + Z @ np.array([0.5, -1.0, 0.25]) + rng.normal(scale=0.7, size=n)
    yield glm_case("glm_gaussian_synthetic", yg, X, F.Gaussian(), "identity")
    yl = np.exp(0.5 + Z @ np.array([0.3, -0.2, 0.1])) + rng.normal(scale=0.2, size=n)
    yield glm_case("glm_gaussian_log_synthetic", yl, X, F.Gaussian(F.links.Log()), "log")

    # Gamma/log, synthetic.
    mug = np.exp(1.0 + Z @ np.array([0.3, -0.2, 0.1]))
    ygam = rng.gamma(shape=4.0, scale=mug / 4.0)
    yield glm_case("glm_gamma_log_synthetic", ygam, X, F.Gamma(F.links.Log()), "log")

    # Binomial/logit, 0/1 response, synthetic, without a constant column.
    pr = 1 / (1 + np.exp(-(Z @ np.array([0.8, -0.6, 0.3]))))
    yb = rng.binomial(1, pr).astype(float)
    yield glm_case("glm_binomial_noconst_synthetic", yb, Z, F.Binomial(), "logit")
