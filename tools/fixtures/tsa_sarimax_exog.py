"""SARIMAX / ARIMA with exog, missing values, measurement error and
concentrated scale. See tools/gen_fixtures.py.

Same two-layer layout as tsa_arima.py: every case stores statsmodels'
fitted parameters together with quantities evaluated at those parameters
(log-likelihood, OPG standard errors, residuals, forecasts with future
exog), plus a second, tightly converged fit for the end-to-end layer.
"""
import warnings

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from fixtures.tsa_acf import clean

STEPS = 8


def arma_noise(rng, n, ar, ma, sigma, ar_s=(), ma_s=(), s=1):
    """ARMA(+ seasonal) errors with a burn-in, by direct recursion."""
    burn = 100
    e = rng.normal(0.0, sigma, n + burn)
    u = np.zeros(n + burn)
    for t in range(n + burn):
        v = e[t]
        for i, a in enumerate(ar):
            if t - i - 1 >= 0:
                v += a * u[t - i - 1]
        for i, b in enumerate(ma):
            if t - i - 1 >= 0:
                v += b * e[t - i - 1]
        for i, a in enumerate(ar_s):
            if t - (i + 1) * s >= 0:
                v += a * u[t - (i + 1) * s]
        u[t] = v
    return u[burn:]


def datasets():
    """name -> (endog, exog, exog_future), all deterministic."""
    macro = sm.datasets.macrodata.load_pandas().data
    infl = np.asarray(macro["infl"], float)
    x = np.asarray(macro[["realint", "unemp"]], float)
    # Future regressors: continue the last observation with a mild drift.
    xf = x[-1] + np.outer(np.arange(1, STEPS + 1), [0.05, -0.02])
    lgdp = 100 * np.log(np.asarray(macro["realgdp"], float))

    out = {"macro_infl": (infl, x, xf), "macro_lgdp": (lgdp, None, None)}

    # Regression with ARMA(1,1) errors and known coefficients.
    rng = np.random.default_rng(11)
    n = 200
    xs = np.column_stack([rng.normal(size=n + STEPS), rng.uniform(-1, 1, n + STEPS)])
    u = arma_noise(rng, n + STEPS, [0.6], [0.3], 0.5)
    y = 2.0 + 1.5 * xs[:, 0] - 0.8 * xs[:, 1] + u
    out["synth_reg"] = (y[:n], xs[:n], xs[n:])

    # Seasonal errors (period 4) with one regressor.
    rng = np.random.default_rng(12)
    n = 160
    xs = rng.normal(size=(n + STEPS, 1))
    u = arma_noise(rng, n + STEPS, [0.5], [], 0.8, ar_s=[0.4], s=4)
    y = 1.0 + 0.7 * xs[:, 0] + u
    out["synth_seas"] = (y[:n], xs[:n], xs[n:])

    # Integrated errors: regression on the level, y = 3 x + (random walk + AR).
    rng = np.random.default_rng(13)
    n = 150
    xs = rng.normal(size=(n + STEPS, 1)).cumsum(axis=0) * 0.3
    u = np.cumsum(arma_noise(rng, n + STEPS, [0.5], [], 0.4))
    y = 3.0 * xs[:, 0] + u
    out["synth_rw"] = (y[:n], xs[:n], xs[n:])
    return out


# Observation indices set to NaN.
NANS = {
    "macro_infl": [0, 1, 40, 41, 42, 100, 150, 201, 202],
    "macro_lgdp": [3, 4, 77, 120, 121, 202],
    "synth_seas": [2, 30, 31, 90, 159],
    "synth_reg": [10, 11, 12, 100, 199],
    "synth_rw": [5, 60, 61, 100, 149],
}


def spec(series, cls, order, sorder, trend, exog=False, nan=False, **extra):
    return dict(series=series, cls=cls, order=order, sorder=sorder, trend=trend,
                exog=exog, nan=nan, extra=extra)


SPECS = [
    # --- regression with SARIMA errors
    spec("macro_infl", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "n", exog=True),
    spec("macro_infl", "SARIMAX", (1, 0, 0), (0, 0, 0, 0), "c", exog=True),
    spec("macro_infl", "ARIMA", (1, 0, 0), (0, 0, 0, 0), None, exog=True),
    spec("macro_infl", "ARIMA", (1, 0, 1), (0, 0, 0, 0), "ct", exog=True),
    spec("synth_reg", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "n", exog=True),
    spec("synth_reg", "ARIMA", (1, 0, 1), (0, 0, 0, 0), "c", exog=True),
    spec("synth_seas", "SARIMAX", (1, 0, 0), (1, 0, 0, 4), "n", exog=True),
    spec("synth_rw", "SARIMAX", (1, 1, 0), (0, 0, 0, 0), "n", exog=True),
    spec("synth_rw", "ARIMA", (1, 1, 0), (0, 0, 0, 0), "t", exog=True),
    # --- missing values
    spec("macro_infl", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "c", nan=True),
    spec("macro_infl", "ARIMA", (2, 0, 0), (0, 0, 0, 0), None, nan=True),
    spec("macro_lgdp", "SARIMAX", (1, 1, 0), (0, 0, 0, 0), "n", nan=True),
    spec("synth_seas", "SARIMAX", (1, 0, 0), (1, 0, 0, 4), "c", nan=True),
    spec("macro_infl", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "n", exog=True, nan=True),
    spec("synth_reg", "ARIMA", (1, 0, 0), (0, 0, 0, 0), "c", exog=True, nan=True),
    # --- measurement error and concentrated scale
    spec("synth_reg", "SARIMAX", (1, 0, 0), (0, 0, 0, 0), "n", exog=True,
         measurement_error=True),
    spec("macro_infl", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "c",
         concentrate_scale=True),
    spec("synth_reg", "ARIMA", (1, 0, 1), (0, 0, 0, 0), "c", exog=True,
         concentrate_scale=True),
    spec("synth_rw", "SARIMAX", (1, 1, 0), (0, 0, 0, 0), "n", exog=True, nan=True,
         concentrate_scale=True),
    spec("synth_reg", "SARIMAX", (1, 0, 0), (0, 0, 0, 0), "n", exog=True,
         measurement_error=True, concentrate_scale=True),
]


def perturb(model, params):
    """A second admissible parameter vector: shrink ARMA terms, inflate variances."""
    p = np.array(params, float)
    for i, nm in enumerate(model.param_names):
        if nm.startswith(("ar.", "ma.")):
            p[i] *= 0.8
        elif nm == "sigma2" or nm.startswith(("var.", "snr.")):
            p[i] *= 1.2
        else:
            p[i] = p[i] * 1.1 + 0.01
    return p


def case(data, s):
    y, x, xf = data[s["series"]]
    y = y.copy()
    if s["nan"]:
        y[NANS[s["series"]]] = np.nan
    exog = x if s["exog"] else None
    exog_future = xf if s["exog"] else None
    extra = s["extra"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if s["cls"] == "ARIMA":
            model = ARIMA(y, exog=exog, order=s["order"], seasonal_order=s["sorder"],
                          trend=s["trend"], concentrate_scale=extra.get("concentrate_scale", False))
        else:
            model = SARIMAX(y, exog=exog, order=s["order"], seasonal_order=s["sorder"],
                            trend=s["trend"], **extra)
        res = model.fit()
        kw = dict(maxiter=2000, factr=10, pgtol=1e-10, optim_score="approx",
                  optim_complex_step=True)
        tight = model.fit(method_kwargs=kw) if s["cls"] == "ARIMA" else model.fit(**kw)
        start = np.asarray(model.start_params)
        pert = perturb(model, res.params)
        fkw = {"exog": exog_future} if s["exog"] else {}
        fc = res.get_forecast(STEPS, **fkw)
        ci = np.asarray(fc.conf_int(alpha=0.05))
        points = [start, pert]
        values = [model.loglike(p) for p in points]
        untransformed = model.untransform_params(res.params)
    return {
        "series": s["series"],
        "class": s["cls"],
        "order": s["order"],
        "seasonal_order": s["sorder"],
        "trend": s["trend"],
        "has_exog": s["exog"],
        "has_nan": s["nan"],
        "measurement_error": bool(extra.get("measurement_error", False)),
        "concentrate_scale": bool(extra.get("concentrate_scale", False)),
        "param_names": model.param_names,
        "loglikelihood_burn": model.loglikelihood_burn,
        "start_params": start,
        "params": res.params,
        "untransformed_params": untransformed,
        "converged": bool(res.mle_retvals["converged"]),
        "params_tight": tight.params,
        "llf_tight": tight.llf,
        "converged_tight": bool(tight.mle_retvals["converged"]),
        "llf": res.llf,
        "loglikeobs": model.loglikeobs(res.params),
        "bse": res.bse,
        "pvalues": res.pvalues,
        "aic": res.aic,
        "bic": res.bic,
        "hqic": res.hqic,
        "df_model": res.df_model,
        "scale": float(res.scale),
        "nobs": res.nobs,
        "nobs_effective": res.nobs_effective,
        "resid": res.resid,
        "fittedvalues": res.fittedvalues,
        "exog_future": exog_future,
        "forecast_mean": fc.predicted_mean,
        "forecast_var": fc.var_pred_mean,
        "forecast_ci_lower": ci[:, 0],
        "forecast_ci_upper": ci[:, 1],
        "loglike_points": points,
        "loglike_values": values,
    }


def cases():
    data = datasets()
    series = {}
    for name, (y, x, xf) in data.items():
        yy = y.copy()
        series[name] = {"endog": yy, "nan_index": NANS.get(name, []),
                        "exog": x, "exog_future": xf}
    cs = [case(data, s) for s in SPECS]
    yield "tsa_sarimax_exog", clean({"series": series, "cases": cs})
