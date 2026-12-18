"""GLM hardening fixtures: zero weights in the robust covariance and HAC with
`maxlags >= nobs`. See tools/gen_fixtures.py.

Zero weights. statsmodels divides by the weight in `cov_type='HC0'..'HC3'` and
`'HAC'` (`score_obs / sqrt(freq_weights)`, `tmp / iweights`), so a zero
`freq_weights` or `var_weights` entry gives 0/0 and NaN standard errors. ferrometrics
returns the limit instead: a zero-weight observation contributes nothing. To get
statsmodels numbers for that limit, each case here is fitted with the zero replaced by
a weight of 1e-24 (the results differ from the limit by about 1e-12). The fixture
records the exact zeros for the Rust side in `freq_weights` / `var_weights`, and the
statsmodels fit on the data without the zero-weight rows in `*_dropped` (valid for
HC0, where row positions do not matter).

HAC with maxlags >= nobs. statsmodels allocates `maxlags + 1` Bartlett weights and
pairs no observations at lags of `nobs` or more, so the numbers only depend on
`maxlags` through the weights `1 - lag / (maxlags + 1)`.

Negative variances. The uniform HAC kernel with `maxlags` close to `nobs` gives a
covariance matrix with negative diagonal entries; statsmodels returns NaN standard
errors, ferrometrics an error.
"""
import numpy as np
import statsmodels.api as sm

from fixtures.genmod_glm_ext import case, design, tweedie_sample  # noqa: F401

F = sm.families
TINY = 1e-24
N = 30


def fam(name, link=None, **kw):
    return {"name": name, **({"link": {"name": link}} if link else {}), **kw}


def dropped_fit(spec, y, X, weights_kw, keep, cov_type, scale):
    """statsmodels fit on the rows with a positive weight (same `cov_type`)."""
    import warnings

    from fixtures.genmod_glm_ext import make_family

    kw = {k: np.asarray(v, float)[keep] for k, v in weights_kw.items()}
    fit_kw = {"cov_type": cov_type}
    if scale is not None:
        fit_kw["scale"] = scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(np.asarray(y, float)[keep], np.asarray(X, float)[keep],
                     family=make_family(spec), **kw).fit(**fit_kw)
    return {"params_dropped": res.params.tolist(), "bse_dropped": res.bse.tolist(),
            "cov_params_dropped": res.cov_params().tolist()}


def zero_weight_case(name, y, X, spec, zero_freq=(), zero_var=(), cov_type="HC0",
                     cov_kwds=None, scale=None, dropped=True):
    freq = np.ones(len(y))
    var = np.ones(len(y))
    # Non-trivial positive weights elsewhere.
    freq[::3] = 2.0
    var[1::4] = 0.5
    freq_tiny, var_tiny = freq.copy(), var.copy()
    for i in zero_freq:
        freq_tiny[i] = TINY
        freq[i] = 0.0
    for i in zero_var:
        var_tiny[i] = TINY
        var[i] = 0.0
    kw = {}
    if zero_freq:
        kw["freq_weights"] = freq_tiny
    if zero_var:
        kw["var_weights"] = var_tiny
    _, out = case(name, y, X, spec, cov_type=cov_type, cov_kwds=cov_kwds, scale=scale, **kw)
    # The Rust side gets the exact zeros.
    if zero_freq:
        out["freq_weights"] = freq.tolist()
    if zero_var:
        out["var_weights"] = var.tolist()
    out["zero_weight_rows"] = sorted(set(zero_freq) | set(zero_var))
    if dropped:
        keep = np.ones(len(y), bool)
        keep[out["zero_weight_rows"]] = False
        wkw = {}
        if zero_freq:
            wkw["freq_weights"] = freq
        if zero_var:
            wkw["var_weights"] = var
        out.update(dropped_fit(spec, y, X, wkw, keep, cov_type, scale))
    return name, out


def cases():
    rng, Z, X = design(9101, N)
    yp = rng.poisson(np.exp(0.5 + Z @ [0.3, -0.2])).astype(float)
    ygam = rng.gamma(shape=3.0, scale=np.exp(0.4 + Z @ [0.2, -0.1]) / 3.0)
    yb = rng.binomial(1, 1 / (1 + np.exp(-(0.2 + Z @ [0.5, -0.4])))).astype(float)
    yg = 1.0 + Z @ [0.7, -0.5] + rng.normal(scale=0.4, size=N)

    # ---------------- HAC with maxlags >= nobs ----------------
    for lags in (N - 2, N - 1, N, N + 1, 3 * N, 5000):
        yield case(f"glm_poisson_hac_maxlags{lags}", yp, X, fam("poisson"), cov_type="HAC",
                   cov_kwds={"maxlags": lags})
    # The uniform kernel is not positive semi-definite for such long windows: the
    # variances are negative and statsmodels returns NaN standard errors (null in the
    # fixture). ferrometrics returns an error instead.
    yield case(f"glm_poisson_hac_uniform_maxlags{N}", yp, X, fam("poisson"),
               cov_type="HAC", cov_kwds={"maxlags": N, "kernel": "uniform"})
    yield case(f"glm_gamma_log_hac_corr_maxlags{2 * N}", ygam, X, fam("gamma", "log"),
               cov_type="HAC", cov_kwds={"maxlags": 2 * N, "use_correction": True})

    # ---------------- zero weights ----------------
    yield zero_weight_case("glm_poisson_hc0_zero_freqw", yp, X, fam("poisson"),
                           zero_freq=(3, 17))
    yield zero_weight_case("glm_poisson_hc0_zero_varw", yp, X, fam("poisson"), zero_var=(5,))
    yield zero_weight_case("glm_poisson_hc0_zero_both", yp, X, fam("poisson"),
                           zero_freq=(0,), zero_var=(9, 21))
    yield zero_weight_case("glm_gamma_log_hc0_zero_freqw_x2", ygam, X, fam("gamma", "log"),
                           zero_freq=(12,), scale="X2")
    yield zero_weight_case("glm_binomial_hc0_zero_varw", yb, X, fam("binomial"),
                           zero_var=(2, 28))
    yield zero_weight_case("glm_gaussian_hc0_zero_freqw", yg, X, fam("gaussian"),
                           zero_freq=(0, N - 1))
    # HAC keeps the zero-weight observation in its time position, so there is no
    # dropped-rows reference.
    yield zero_weight_case("glm_poisson_hac_zero_freqw", yp, X, fam("poisson"),
                           zero_freq=(10,), cov_type="HAC", cov_kwds={"maxlags": 3},
                           dropped=False)
    yield zero_weight_case("glm_gamma_log_hac_zero_varw", ygam, X, fam("gamma", "log"),
                           zero_var=(4, 5), cov_type="HAC", cov_kwds={"maxlags": 2},
                           dropped=False)
    yield zero_weight_case("glm_gaussian_hac_uniform_zero_freqw", yg, X, fam("gaussian"),
                           zero_freq=(0, 14, N - 1), cov_type="HAC",
                           cov_kwds={"maxlags": 4, "kernel": "uniform"}, dropped=False)
