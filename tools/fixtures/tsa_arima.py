"""ARIMA / SARIMAX reference values. See tools/gen_fixtures.py.

Each case stores statsmodels' fitted parameters together with quantities
evaluated at those parameters (log-likelihood, OPG standard errors,
forecasts), so the Rust side can test the likelihood exactly, independent
of the optimizer, and separately compare its own fit end to end.
"""
import warnings

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from fixtures.tsa_acf import clean

STEPS = 12


def airline_like():
    """Seeded series following the airline model (1-L)(1-L^12) y = (1-0.4L)(1-0.6L^12) e."""
    rng = np.random.default_rng(2024)
    n = 144
    e = rng.normal(0.0, 0.03, n + 13)
    w = e[13:] - 0.4 * e[12:-1] - 0.6 * e[1:-12] + 0.24 * e[:-13]
    t = np.arange(n)
    y = 4.8 + 0.01 * t + 0.15 * np.sin(2 * np.pi * t / 12) + 0.05 * np.cos(4 * np.pi * t / 12)
    for i in range(13, n):
        y[i] = y[i - 1] + y[i - 12] - y[i - 13] + w[i]
    return y


def all_series():
    sun = np.asarray(sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"], float)
    macro = sm.datasets.macrodata.load_pandas().data
    return {
        "sunspots": sun,
        "macro_infl": np.asarray(macro["infl"], float),
        "macro_lgdp": 100 * np.log(np.asarray(macro["realgdp"], float)),
        "airline": airline_like(),
    }


# (series, class, order, seasonal_order, trend)
SPECS = [
    ("macro_infl", "ARIMA", (1, 0, 0), (0, 0, 0, 0), None),
    ("macro_infl", "ARIMA", (1, 0, 0), (0, 0, 0, 0), "n"),
    ("sunspots", "ARIMA", (1, 0, 0), (0, 0, 0, 0), None),
    ("sunspots", "ARIMA", (2, 0, 1), (0, 0, 0, 0), None),
    ("sunspots", "ARIMA", (2, 0, 0), (0, 0, 0, 0), "ct"),
    ("macro_lgdp", "ARIMA", (0, 1, 1), (0, 0, 0, 0), None),
    ("macro_lgdp", "ARIMA", (0, 1, 1), (0, 0, 0, 0), "t"),
    ("macro_lgdp", "ARIMA", (2, 1, 2), (0, 0, 0, 0), "t"),
    ("macro_infl", "ARIMA", (2, 1, 2), (0, 0, 0, 0), None),
    ("airline", "ARIMA", (0, 1, 1), (0, 1, 1, 12), None),
    ("macro_infl", "SARIMAX", (1, 0, 0), (0, 0, 0, 0), "c"),
    ("sunspots", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "ct"),
    ("macro_lgdp", "SARIMAX", (1, 1, 0), (0, 0, 0, 0), "c"),
    ("macro_lgdp", "SARIMAX", (1, 1, 1), (0, 0, 0, 0), "t"),
    ("airline", "SARIMAX", (1, 1, 1), (0, 1, 1, 12), "n"),
    ("macro_infl", "SARIMAX", (1, 0, 1), (1, 0, 1, 4), "c"),
    ("macro_infl", "SARIMAX", (1, 0, 1), (0, 0, 0, 0), "c", False),
]


def perturb(model, params):
    """A second admissible parameter vector: shrink ARMA terms, inflate variance."""
    p = np.array(params, float)
    names = model.param_names
    for i, nm in enumerate(names):
        if nm.startswith(("ar.", "ma.")):
            p[i] *= 0.8
        elif nm == "sigma2":
            p[i] *= 1.2
        else:
            p[i] = p[i] * 1.1 + 0.01
    return p


def case(series, sname, cls, order, sorder, trend, enforce=True):
    x = series[sname]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cls == "ARIMA":
            model = ARIMA(x, order=order, seasonal_order=sorder, trend=trend)
        else:
            model = SARIMAX(x, order=order, seasonal_order=sorder, trend=trend,
                            enforce_stationarity=enforce,
                            enforce_invertibility=enforce)
        res = model.fit()
        # The same fit with complex-step gradients (statsmodels' own
        # optim_score="approx") run to tight convergence, to separate the
        # default optimizer's stopping error (forward differences with step
        # 1e-5, factr=1e7) from model differences.
        kw = dict(maxiter=2000, factr=10, pgtol=1e-10, optim_score="approx",
                  optim_complex_step=True)
        tight = model.fit(method_kwargs=kw) if cls == "ARIMA" else model.fit(**kw)
        start = np.asarray(model.start_params)
        pert = perturb(model, res.params)
        fc = res.get_forecast(STEPS)
        ci = np.asarray(fc.conf_int(alpha=0.05))
        loglike_points = [start, pert]
        loglike_values = [model.loglike(p) for p in loglike_points]
        untransformed = model.untransform_params(res.params)
    return {
        "series": sname,
        "class": cls,
        "order": order,
        "seasonal_order": sorder,
        "trend": trend,
        "enforce": enforce,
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
        "nobs_effective": res.nobs_effective,
        "resid": res.resid,
        "forecast_mean": fc.predicted_mean,
        "forecast_var": fc.var_pred_mean,
        "forecast_ci_lower": ci[:, 0],
        "forecast_ci_upper": ci[:, 1],
        "loglike_points": loglike_points,
        "loglike_values": loglike_values,
    }


def cases():
    series = all_series()
    cs = [case(series, *spec) for spec in SPECS]
    yield "tsa_arima", clean({"series": series, "cases": cs})
