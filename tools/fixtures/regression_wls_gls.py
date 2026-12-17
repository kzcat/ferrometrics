"""WLS and GLS reference values (plus summary() diagnostics). See tools/gen_fixtures.py."""
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from fixtures.regression_ols import result_fields


def summary_fields(res):
    """Numbers printed in the statsmodels summary that Rust's `summary()` also prints."""
    jb, jb_p, skew, kurt = jarque_bera(res.wresid)
    return {
        "durbin_watson": float(durbin_watson(res.wresid)),
        "jarque_bera": float(jb),
        "jarque_bera_pvalue": float(jb_p),
        "skew": float(skew),
        "kurtosis": float(kurt),
        "condition_number": float(np.linalg.cond(res.model.wexog)),
    }


def wls_case(name, y, X, w):
    res = sm.WLS(y, X, weights=w).fit()
    return name, {
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "weights": np.asarray(w, float).tolist(),
        **result_fields(res),
        **summary_fields(res),
    }


def gls_case(name, y, X, sigma):
    res = sm.GLS(y, X, sigma=sigma).fit()
    return name, {
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "sigma": np.asarray(sigma, float).tolist(),
        **result_fields(res),
        **summary_fields(res),
    }


def cases():
    d = sm.datasets.longley.load_pandas()
    Xl = sm.add_constant(d.exog)
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 2.0, size=len(d.endog))
    yield wls_case("longley_wls", d.endog, Xl, w)

    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    scale = 0.5 + np.abs(X[:, 0])
    y = 1.5 + X @ np.array([0.5, -2.0, 0.0]) + rng.normal(size=200) * scale
    w = 1.0 / scale**2
    yield wls_case("synthetic_wls", y, sm.add_constant(X), w)
    yield wls_case("synthetic_wls_noconst", y, X, w)

    # AR(1) covariance, as in the statsmodels GLS documentation.
    rng = np.random.default_rng(3)
    n = 50
    rho = 0.6
    idx = np.arange(n)
    sigma = rho ** np.abs(np.subtract.outer(idx, idx))
    X = rng.normal(size=(n, 2))
    e = np.linalg.cholesky(sigma) @ rng.normal(size=n)
    y = 1.0 + X @ np.array([2.0, -1.0]) + e
    yield gls_case("synthetic_gls_ar1", y, sm.add_constant(X), sigma)
    yield gls_case("synthetic_gls_ar1_noconst", y, X, sigma)

    # A dense, non-Toeplitz positive definite sigma.
    rng = np.random.default_rng(4)
    n = 30
    A = rng.normal(size=(n, n)) / np.sqrt(n)
    sigma = A @ A.T + 0.5 * np.eye(n)
    X = rng.normal(size=(n, 3))
    y = 0.3 + X @ np.array([1.0, 0.0, -0.5]) + np.linalg.cholesky(sigma) @ rng.normal(size=n)
    yield gls_case("synthetic_gls_dense", y, sm.add_constant(X), sigma)

    # Longley with AR(1) sigma.
    n = len(d.endog)
    idx = np.arange(n)
    yield gls_case("longley_gls_ar1", d.endog, Xl, 0.5 ** np.abs(np.subtract.outer(idx, idx)))
