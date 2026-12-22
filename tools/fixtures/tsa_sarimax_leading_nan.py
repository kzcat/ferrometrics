"""SARIMAX filtering at fixed parameters when the series starts with missing
observations (issue #49). See tools/gen_fixtures.py.

With a stationary start the state covariance does not change during a missing
period, which must not be taken for the steady state of the filter. Each case
stores statsmodels' per-observation log-likelihood and the forecast mean and
variance at fixed parameters.
"""
import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from fixtures.tsa_acf import clean

STEPS = 6
NAN = float("nan")

# name -> (y, order, seasonal_order, trend, params)
SPECS = {
    # The reproduction from the issue.
    "issue49_ar1": ([NAN, NAN, 1.0, 1.0, 1.0, 1.0], (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1.0]),
    "lead1_ar1": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.6, 0.7]),
    "lead2_ar1": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1.0]),
    "lead5_ar1": (None, (1, 0, 0), (0, 0, 0, 0), "n", [-0.5, 2.0]),
    "lead3_ar2": (None, (2, 0, 0), (0, 0, 0, 0), "n", [0.5, 0.2, 1.0]),
    "lead3_arma11": (None, (1, 0, 1), (0, 0, 0, 0), "n", [0.7, 0.4, 0.8]),
    "lead4_sar4": (None, (1, 0, 0), (1, 0, 0, 4), "n", [0.4, 0.5, 1.2]),
    "lead2_ar1_const": (None, (1, 0, 0), (0, 0, 0, 0), "c", [0.5, 0.6, 1.0]),
    # Leading and interior gaps together.
    "lead2_gap_ar1": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1.0]),
}
LEADING = {"lead1_ar1": 1, "lead2_ar1": 2, "lead5_ar1": 5, "lead3_ar2": 3,
           "lead3_arma11": 3, "lead4_sar4": 4, "lead2_ar1_const": 2, "lead2_gap_ar1": 2}
GAPS = {"lead2_gap_ar1": [20, 21]}


def series(name):
    y, *_ = SPECS[name]
    if y is not None:
        return np.array(y, float)
    rng = np.random.default_rng(4900 + list(SPECS).index(name))
    y = rng.normal(size=40) + 0.5
    y[: LEADING[name]] = np.nan
    for i in GAPS.get(name, []):
        y[i] = np.nan
    return y


def cases():
    out = []
    for name, (_, order, sorder, trend, params) in SPECS.items():
        y = series(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(y, order=order, seasonal_order=sorder, trend=trend)
            res = model.filter(np.array(params, float))
            fc = res.get_forecast(STEPS)
        out.append({
            "name": name,
            "endog": y,
            "order": order,
            "seasonal_order": sorder,
            "trend": trend,
            "params": params,
            "llf": res.llf,
            "loglikeobs": model.loglikeobs(np.array(params, float)),
            "forecast_mean": fc.predicted_mean,
            "forecast_var": fc.var_pred_mean,
        })
    yield "tsa_sarimax_leading_nan", clean({"cases": out})
