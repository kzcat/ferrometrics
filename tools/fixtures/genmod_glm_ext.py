"""GLM extensions (Phase 7b): more families and links, exposure and weights,
robust covariance and scale options. See tools/gen_fixtures.py.

Every case records the model specification (family, link, weights, offset,
exposure, fit options) next to the statsmodels results, so one generic Rust test
reads them all. NaN values (e.g. the Tweedie llf for var_power outside [1, 2])
are written as null.
"""
import math
import re
import warnings

import numpy as np
import statsmodels.api as sm


def stable_summary(res):
    """`summary().as_text()` with the run's date and time replaced by fixed
    values of the same width, so that regenerating a fixture changes nothing
    unless a number changes."""
    text = res.summary().as_text()
    text = re.sub(r"(Date:\s+)\w{3}, \d{2} \w{3} \d{4}", r"\g<1>Thu, 01 Jan 1970", text)
    return re.sub(r"(Time:\s+)\d{2}:\d{2}:\d{2}", r"\g<1>00:00:00", text)

F = sm.families
L = F.links


LINKS = {
    "identity": L.Identity,
    "log": L.Log,
    "logit": L.Logit,
    "probit": L.Probit,
    "inverse_power": L.InversePower,
    "sqrt": L.Sqrt,
    "inverse_squared": L.InverseSquared,
    "logc": L.LogC,
    "cauchy": L.Cauchy,
    "cloglog": L.CLogLog,
    "loglog": L.LogLog,
}


def make_link(spec):
    name = spec["name"]
    if name == "power":
        return L.Power(spec["power"])
    if name == "nbinom":
        return L.NegativeBinomial(spec["alpha"])
    return LINKS[name]()


def make_family(spec):
    link = make_link(spec["link"]) if "link" in spec else None
    name = spec["name"]
    if name == "gaussian":
        return F.Gaussian(link)
    if name == "binomial":
        return F.Binomial(link)
    if name == "poisson":
        return F.Poisson(link)
    if name == "gamma":
        return F.Gamma(link)
    if name == "inversegaussian":
        return F.InverseGaussian(link)
    if name == "negativebinomial":
        return F.NegativeBinomial(link, alpha=spec["alpha"])
    if name == "tweedie":
        return F.Tweedie(link, var_power=spec["var_power"], eql=spec.get("eql", False))
    raise ValueError(name)


def clean(v):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if not math.isfinite(v) else v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def case(name, y, X, fam, offset=None, exposure=None, freq_weights=None,
         var_weights=None, cov_type="nonrobust", cov_kwds=None, scale=None):
    """Fit sm.GLM and collect the results. `fam` is a family spec dict.

    `y` is a 1-d array or, for Binomial, a 2-column (successes, failures) array.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    kw = {}
    for key, val in (("offset", offset), ("exposure", exposure),
                     ("freq_weights", freq_weights), ("var_weights", var_weights)):
        if val is not None:
            kw[key] = np.asarray(val, float)
    family = make_family(fam)
    fit_kw = {"cov_type": cov_type}
    if cov_kwds:
        fit_kw["cov_kwds"] = cov_kwds
    if scale is not None:
        fit_kw["scale"] = scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(y, X, family=family, **kw).fit(**fit_kw)
        bic = res.bic
    lo, hi = np.asarray(res.conf_int(0.05)).T
    out = {
        "family": fam,
        "x": X,
        "cov_type": cov_type,
        "cov_kwds": cov_kwds or {},
        "scale_arg": scale,
        "params": res.params,
        "bse": res.bse,
        "tvalues": res.tvalues,
        "pvalues": res.pvalues,
        "conf_int_lower": lo,
        "conf_int_upper": hi,
        "cov_params": res.cov_params(),
        "fittedvalues": res.fittedvalues,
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
        "pseudo_rsquared_cs": float(res.pseudo_rsquared("cs")),
        "converged": bool(res.converged),
        "iterations": int(res.fit_history["iteration"]),
        "summary": stable_summary(res),
    }
    if y.ndim == 2:
        out["successes"] = y[:, 0]
        out["failures"] = y[:, 1]
    else:
        out["y"] = y
    for key, val in kw.items():
        out[key] = val
    return name, clean(out)


# ---------------------------------------------------------------------------
# Data generators (deterministic).
# ---------------------------------------------------------------------------

N = 200


def design(seed, n=N):
    rng = np.random.default_rng(seed)
    Z = np.clip(rng.normal(size=(n, 2)), -2.5, 2.5)
    return rng, Z, sm.add_constant(Z)


def tweedie_sample(rng, mu, p, phi):
    """Compound Poisson-gamma draws with mean mu, variance phi * mu**p, 1 < p < 2."""
    lam = mu ** (2 - p) / (phi * (2 - p))
    alpha = (2 - p) / (p - 1)
    gam = phi * (p - 1) * mu ** (p - 1)
    n = rng.poisson(lam)
    y = np.zeros(len(mu))
    pos = n > 0
    y[pos] = rng.gamma(shape=n[pos] * alpha, scale=gam[pos])
    return y


def gen_invgauss(link, seed):
    rng, Z, X = design(seed)
    eta = {
        "inverse_squared": 1.2 + Z @ [0.15, -0.1],
        "log": 0.6 + Z @ [0.2, -0.15],
        "inverse_power": 0.7 + Z @ [0.08, -0.05],
        "identity": 2.0 + Z @ [0.3, -0.2],
    }[link]
    mu = {"inverse_squared": eta ** -0.5, "log": np.exp(eta),
          "inverse_power": 1 / eta, "identity": eta}[link]
    y = rng.wald(mu, 6.0)
    return y, X


def gen_nb(mu_fn, alpha, seed):
    rng, Z, X = design(seed)
    mu = mu_fn(Z)
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(float)
    return y, X, Z


def cases():
    fam = lambda name, link=None, **kw: {"name": name, **({"link": {"name": link}} if link else {}), **kw}

    # ---------------- InverseGaussian ----------------
    for link, seed in (("inverse_squared", 7101), ("log", 7102), ("inverse_power", 7103),
                       ("identity", 7104)):
        y, X = gen_invgauss(link, seed)
        spec = fam("inversegaussian") if link == "inverse_squared" else fam("inversegaussian", link)
        yield case(f"glm_ig_{link}", y, X, spec)

    # ---------------- NegativeBinomial ----------------
    log_mu = lambda Z: np.exp(0.8 + Z @ [0.3, -0.25])
    y, X, Z = gen_nb(log_mu, 1.0, 7201)
    yield case("glm_nb_default_alpha", y, X, {"name": "negativebinomial", "alpha": 1.0})
    y, X, Z = gen_nb(log_mu, 0.5, 7202)
    yield case("glm_nb_alpha05_log", y, X, {"name": "negativebinomial", "alpha": 0.5})
    yield case("glm_nb_alpha17_log", y, X, {"name": "negativebinomial", "alpha": 1.7})
    y, X, Z = gen_nb(lambda Z: np.exp(-1.2 + Z @ [0.25, -0.2]), 0.5, 7203)
    yield case("glm_nb_cloglog", y, X, {"name": "negativebinomial", "alpha": 0.5,
                                          "link": {"name": "cloglog"}})
    y, X, Z = gen_nb(lambda Z: (2.0 + Z @ [0.3, -0.2]) ** 2, 0.4, 7204)
    yield case("glm_nb_sqrt", y, X, {"name": "negativebinomial", "alpha": 0.4,
                                       "link": {"name": "sqrt"}})
    y, X, Z = gen_nb(lambda Z: 4.0 + Z @ [0.6, -0.4], 0.3, 7205)
    yield case("glm_nb_identity", y, X, {"name": "negativebinomial", "alpha": 0.3,
                                           "link": {"name": "identity"}})
    y, X, Z = gen_nb(lambda Z: (1.6 + Z @ [0.1, -0.08]) ** (1 / 0.3), 0.3, 7206)
    yield case("glm_nb_power03", y, X, {"name": "negativebinomial", "alpha": 0.3,
                                          "link": {"name": "power", "power": 0.3}})
    # canonical link: eta = log(mu / (mu + 1/alpha)) < 0
    a = 0.6
    def nb_canon(Z):
        eta = -0.8 + Z @ [0.15, -0.1]
        return -1 / (a * (1 - np.exp(-eta)))
    y, X, Z = gen_nb(nb_canon, a, 7207)
    yield case("glm_nb_canonical_link", y, X, {"name": "negativebinomial", "alpha": a,
                                                 "link": {"name": "nbinom", "alpha": a}})

    # ---------------- Tweedie ----------------
    rng, Z, X = design(7301)
    mu = np.exp(0.7 + Z @ [0.3, -0.2])
    for p, tag in ((1.5, "p15"), (1.2, "p12"), (1.8, "p18")):
        y = tweedie_sample(rng, mu, p, 1.3)
        yield case(f"glm_tweedie_{tag}", y, X, {"name": "tweedie", "var_power": p})
        yield case(f"glm_tweedie_{tag}_eql", y, X,
                   {"name": "tweedie", "var_power": p, "eql": True})
    y = tweedie_sample(rng, mu, 1.5, 1.3)
    yield case("glm_tweedie_p15_sqrt", y, X, {"name": "tweedie", "var_power": 1.5,
                                                "link": {"name": "sqrt"}})
    yield case("glm_tweedie_p15_power07", y, X, {"name": "tweedie", "var_power": 1.5,
                                                   "link": {"name": "power", "power": 0.7}})
    yield case("glm_tweedie_p15_identity", y, X, {"name": "tweedie", "var_power": 1.5,
                                                    "link": {"name": "identity"}})
    # p = 1 and p = 2 delegate llf to Poisson and Gamma.
    yp = rng.poisson(mu).astype(float)
    yield case("glm_tweedie_p1", yp, X, {"name": "tweedie", "var_power": 1.0})
    yg = rng.gamma(shape=3.0, scale=mu / 3.0)
    yield case("glm_tweedie_p2", yg, X, {"name": "tweedie", "var_power": 2.0})
    # var_power outside [1, 2] without eql: statsmodels returns NaN for llf.
    yield case("glm_tweedie_p3_nan_llf", yg, X, {"name": "tweedie", "var_power": 3.0})
    yield case("glm_tweedie_p2_eql", yg, X, {"name": "tweedie", "var_power": 2.0, "eql": True})

    # ---------------- other links ----------------
    rng, Z, X = design(7401)
    # Poisson with sqrt and identity links.
    ys = rng.poisson((2.0 + Z @ [0.3, -0.2]) ** 2).astype(float)
    yield case("glm_poisson_sqrt", ys, X, fam("poisson", "sqrt"))
    yi = rng.poisson(4.0 + Z @ [0.8, -0.5]).astype(float)
    yield case("glm_poisson_identity", yi, X, fam("poisson", "identity"))
    # Binomial with the rarer links.
    eta = -0.3 + Z @ [0.6, -0.4]
    for link, inv in (
        ("cloglog", lambda e: 1 - np.exp(-np.exp(e))),
        ("loglog", lambda e: np.exp(-np.exp(-e))),
        ("cauchy", lambda e: 0.5 + np.arctan(e) / np.pi),
        ("probit", lambda e: sm.families.links.Probit().inverse(e)),
    ):
        yb = rng.binomial(1, inv(eta)).astype(float)
        yield case(f"glm_binomial_{link}", yb, X, fam("binomial", link))
    # logc: p = 1 - exp(eta) with eta < 0.
    yb = rng.binomial(1, 1 - np.exp(-1.2 + Z @ [0.15, -0.1])).astype(float)
    yield case("glm_binomial_logc", yb, X, fam("binomial", "logc"))
    # Binomial counts with cloglog on star98.
    d = sm.datasets.star98.load()
    Xs = sm.add_constant(d.exog, prepend=False)
    yield case("glm_binomial_cloglog_star98", d.endog, Xs, fam("binomial", "cloglog"))
    # Gamma identity, IG covered above.
    yg = rng.gamma(shape=5.0, scale=(3.0 + Z @ [0.4, -0.3]) / 5.0)
    yield case("glm_gamma_identity", yg, X, fam("gamma", "identity"))

    # ---------------- exposure, offset ----------------
    rng, Z, X = design(7501)
    expo = rng.uniform(0.5, 4.0, size=N)
    mu = np.exp(0.2 + Z @ [0.4, -0.3])
    yp = rng.poisson(expo * mu).astype(float)
    off = rng.normal(scale=0.2, size=N)
    yield case("glm_poisson_exposure", yp, X, fam("poisson"), exposure=expo)
    yield case("glm_poisson_exposure_offset", yp, X, fam("poisson"), exposure=expo, offset=off)
    ynb = rng.negative_binomial(2.0, 1 / (1 + 0.5 * expo * mu)).astype(float)
    yield case("glm_nb_exposure", ynb, X, {"name": "negativebinomial", "alpha": 0.5},
               exposure=expo)
    ygam = rng.gamma(shape=4.0, scale=expo * mu / 4.0)
    yield case("glm_gamma_log_exposure", ygam, X, fam("gamma", "log"), exposure=expo)
    yt = tweedie_sample(rng, expo * mu, 1.5, 1.0)
    yield case("glm_tweedie_exposure", yt, X, {"name": "tweedie", "var_power": 1.5},
               exposure=expo)

    # ---------------- var_weights ----------------
    rng, Z, X = design(7601)
    vw = rng.uniform(0.5, 2.5, size=N)
    mu = np.exp(0.3 + Z @ [0.3, -0.2])
    yg = 1.0 + Z @ [0.5, -0.8] + rng.normal(size=N) / np.sqrt(vw)
    yield case("glm_gaussian_varw", yg, X, fam("gaussian"), var_weights=vw)
    yp = rng.poisson(mu).astype(float)
    yield case("glm_poisson_varw", yp, X, fam("poisson"), var_weights=vw)
    ygam = rng.gamma(shape=4.0 * vw, scale=mu / (4.0 * vw))
    yield case("glm_gamma_log_varw", ygam, X, fam("gamma", "log"), var_weights=vw)
    pr = 1 / (1 + np.exp(-(0.2 + Z @ [0.7, -0.5])))
    yb = rng.binomial(1, pr).astype(float)
    yield case("glm_binomial_varw", yb, X, fam("binomial"), var_weights=vw)
    yiv = rng.wald(np.exp(0.5 + Z @ [0.2, -0.1]), 5.0)
    yield case("glm_ig_log_varw", yiv, X, fam("inversegaussian", "log"), var_weights=vw)
    ynb = rng.negative_binomial(2.0, 1 / (1 + 0.5 * mu)).astype(float)
    yield case("glm_nb_varw", ynb, X, {"name": "negativebinomial", "alpha": 0.5}, var_weights=vw)
    yt = tweedie_sample(rng, mu, 1.5, 1.0)
    yield case("glm_tweedie_varw", yt, X, {"name": "tweedie", "var_power": 1.5}, var_weights=vw)

    # ---------------- freq_weights ----------------
    fw = rng.integers(1, 6, size=N).astype(float)
    yield case("glm_gaussian_freqw", yg, X, fam("gaussian"), freq_weights=fw)
    yield case("glm_poisson_freqw", yp, X, fam("poisson"), freq_weights=fw)
    yield case("glm_gamma_log_freqw", ygam, X, fam("gamma", "log"), freq_weights=fw)
    yield case("glm_binomial_freqw", yb, X, fam("binomial"), freq_weights=fw)
    yield case("glm_nb_freqw", ynb, X, {"name": "negativebinomial", "alpha": 0.5},
               freq_weights=fw)
    yield case("glm_poisson_freqw_offset", yp, X, fam("poisson"), freq_weights=fw, offset=off)
    yield case("glm_gamma_log_freqw_varw", ygam, X, fam("gamma", "log"),
               freq_weights=fw, var_weights=vw)
    yield case("glm_poisson_freqw_varw_exposure", yp, X, fam("poisson"),
               freq_weights=fw, var_weights=vw, exposure=expo)
    yield case("glm_binomial_star98_freqw", d.endog, Xs, fam("binomial"),
               freq_weights=np.arange(1, len(d.endog) + 1) % 4 + 1.0)

    # ---------------- robust covariance ----------------
    rng, Z, X = design(7701)
    mu = np.exp(0.3 + Z @ [0.3, -0.2])
    yp = rng.poisson(mu * np.exp(rng.normal(scale=0.4, size=N))).astype(float)
    ygam = rng.gamma(shape=3.0, scale=mu / 3.0)
    pr = 1 / (1 + np.exp(-(0.2 + Z @ [0.7, -0.5])))
    yb = rng.binomial(1, pr).astype(float)
    yg = 1.0 + Z @ [0.5, -0.8] + rng.normal(size=N) * (1 + 0.5 * np.abs(Z[:, 0]))
    ynb = rng.negative_binomial(2.0, 1 / (1 + 0.5 * mu)).astype(float)
    yt = tweedie_sample(rng, mu, 1.5, 1.0)
    yiv = rng.wald(np.exp(0.5 + Z @ [0.2, -0.1]), 5.0)
    for ct in ("HC0", "HC1", "HC2", "HC3"):
        yield case(f"glm_poisson_{ct.lower()}", yp, X, fam("poisson"), cov_type=ct)
    yield case("glm_gamma_log_hc0", ygam, X, fam("gamma", "log"), cov_type="HC0")
    yield case("glm_gamma_inverse_hc0", ygam, X, fam("gamma"), cov_type="HC0")
    yield case("glm_binomial_hc0", yb, X, fam("binomial"), cov_type="HC0")
    yield case("glm_binomial_probit_hc0", yb, X, fam("binomial", "probit"), cov_type="HC0")
    yield case("glm_gaussian_hc0", yg, X, fam("gaussian"), cov_type="HC0")
    yield case("glm_nb_hc0", ynb, X, {"name": "negativebinomial", "alpha": 0.5}, cov_type="HC0")
    yield case("glm_tweedie_hc0", yt, X, {"name": "tweedie", "var_power": 1.5}, cov_type="HC0")
    yield case("glm_ig_log_hc0", yiv, X, fam("inversegaussian", "log"), cov_type="HC0")
    yield case("glm_poisson_offset_hc0", yp, X, fam("poisson"), cov_type="HC0", offset=off)
    yield case("glm_poisson_freqw_hc0", yp, X, fam("poisson"), cov_type="HC0", freq_weights=fw)
    yield case("glm_poisson_varw_hc0", yp, X, fam("poisson"), cov_type="HC0", var_weights=vw)
    yield case("glm_gamma_log_varw_hc0", ygam, X, fam("gamma", "log"), cov_type="HC0",
               var_weights=vw)
    yield case("glm_binomial_star98_hc0", d.endog, Xs, fam("binomial"), cov_type="HC0")
    yield case("glm_poisson_sqrt_hc0", rng.poisson((2.0 + Z @ [0.3, -0.2]) ** 2).astype(float),
               X, fam("poisson", "sqrt"), cov_type="HC0")
    yield case("glm_binomial_cloglog_hc0", rng.binomial(1, 1 - np.exp(-np.exp(-0.3 + Z @ [0.6, -0.4]))).astype(float),
               X, fam("binomial", "cloglog"), cov_type="HC0")
    for lags, corr in ((0, False), (2, False), (5, False), (3, True)):
        tag = f"lags{lags}" + ("_corr" if corr else "")
        yield case(f"glm_poisson_hac_{tag}", yp, X, fam("poisson"), cov_type="HAC",
                   cov_kwds={"maxlags": lags, "use_correction": corr})
    yield case("glm_gamma_log_hac_lags4", ygam, X, fam("gamma", "log"), cov_type="HAC",
               cov_kwds={"maxlags": 4})
    yield case("glm_binomial_hac_lags2", yb, X, fam("binomial"), cov_type="HAC",
               cov_kwds={"maxlags": 2})
    yield case("glm_poisson_hac_uniform_lags3", yp, X, fam("poisson"), cov_type="HAC",
               cov_kwds={"maxlags": 3, "kernel": "uniform"})
    yield case("glm_poisson_hac_freqw", yp, X, fam("poisson"), cov_type="HAC",
               cov_kwds={"maxlags": 2}, freq_weights=fw)

    # ---------------- scale options ----------------
    yield case("glm_poisson_scale_x2", yp, X, fam("poisson"), scale="X2")
    yield case("glm_poisson_scale_dev", yp, X, fam("poisson"), scale="dev")
    yield case("glm_poisson_scale_float", yp, X, fam("poisson"), scale=2.5)
    yield case("glm_poisson_scale_x2_hc0", yp, X, fam("poisson"), scale="X2", cov_type="HC0")
    yield case("glm_binomial_scale_x2", yb, X, fam("binomial"), scale="X2")
    yield case("glm_binomial_star98_scale_x2", d.endog, Xs, fam("binomial"), scale="X2")
    yield case("glm_binomial_star98_scale_dev", d.endog, Xs, fam("binomial"), scale="dev")
    yield case("glm_gaussian_scale_dev", yg, X, fam("gaussian"), scale="dev")
    yield case("glm_gaussian_scale_float", yg, X, fam("gaussian"), scale=0.8)
    yield case("glm_gamma_log_scale_dev", ygam, X, fam("gamma", "log"), scale="dev")
    yield case("glm_gamma_log_scale_float_hc0", ygam, X, fam("gamma", "log"), scale=0.4,
               cov_type="HC0")
    yield case("glm_nb_scale_x2", ynb, X, {"name": "negativebinomial", "alpha": 0.5}, scale="X2")
    yield case("glm_poisson_scale_x2_offset", yp, X, fam("poisson"), scale="X2", offset=off)
    yield case("glm_poisson_scale_dev_freqw", yp, X, fam("poisson"), scale="dev",
               freq_weights=fw)

    # ---------------- HC0 for the remaining links (checks link.deriv2) ----------------
    rng, Z, X = design(7801)
    eta = -0.3 + Z @ [0.6, -0.4]
    for link, inv in (
        ("cauchy", lambda e: 0.5 + np.arctan(e) / np.pi),
        ("loglog", lambda e: np.exp(-np.exp(-e))),
    ):
        yb = rng.binomial(1, inv(eta)).astype(float)
        yield case(f"glm_binomial_{link}_hc0", yb, X, fam("binomial", link), cov_type="HC0")
    yb = rng.binomial(1, 1 - np.exp(-1.2 + Z @ [0.15, -0.1])).astype(float)
    yield case("glm_binomial_logc_hc0", yb, X, fam("binomial", "logc"), cov_type="HC0")
    a = 0.6
    eta = -0.8 + Z @ [0.15, -0.1]
    mu_nb = -1 / (a * (1 - np.exp(-eta)))
    ynb = rng.negative_binomial(1 / a, 1 / (1 + a * mu_nb)).astype(float)
    yield case("glm_nb_canonical_link_hc0", ynb, X,
               {"name": "negativebinomial", "alpha": a, "link": {"name": "nbinom", "alpha": a}},
               cov_type="HC0")
    y = tweedie_sample(rng, np.exp(0.7 + Z @ [0.3, -0.2]), 1.5, 1.3)
    yield case("glm_tweedie_p15_power07_hc0", y, X,
               {"name": "tweedie", "var_power": 1.5, "link": {"name": "power", "power": 0.7}},
               cov_type="HC0")
    y, X2 = gen_invgauss("inverse_squared", 7802)
    yield case("glm_ig_inverse_squared_hc0", y, X2, fam("inversegaussian"), cov_type="HC0")
