"""SARIMAX filtering at fixed parameters when an interior observation is missing
(issue #84). See tools/gen_fixtures.py.

statsmodels does not check the Kalman filter for steady-state convergence at a
period whose own or previous observation is missing. The covariance that enters the
first observed period after a gap is the one the missing step left behind, so a
small change over that period must not be taken for convergence, however small the
innovation variance makes the absolute change. Each case stores statsmodels'
per-observation log-likelihood and the forecast mean and variance at fixed
parameters.
"""
import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from fixtures.tsa_acf import clean

STEPS = 6
NAN = float("nan")

# name -> (y, order, seasonal_order, trend, params)
SPECS = {
    # The reproduction from the issue: innovation variance 1e-10.
    "issue84_ar1": (
        [1e-5, NAN, 3e-5, 1e-5, 2e-5, 3e-5, 1e-5, 2e-5],
        (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1e-10],
    ),
    # The same series at unit variance and at a moderate variance.
    "gap1_ar1_unit": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1.0]),
    "gap1_ar1_small": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1e-8]),
    "gap1_ar1_tiny": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.9, 1e-12]),
    "gap2_ar1_small": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.7, 1e-9]),
    "gap_two_ar1_small": (None, (1, 0, 0), (0, 0, 0, 0), "n", [0.8, 1e-9]),
    "gap_early_ar1_small": (None, (1, 0, 0), (0, 0, 0, 0), "n", [-0.6, 1e-9]),
    "gap1_ar2_small": (None, (2, 0, 0), (0, 0, 0, 0), "n", [0.5, 0.2, 1e-9]),
    "gap1_arma11_small": (None, (1, 0, 1), (0, 0, 0, 0), "n", [0.7, 0.4, 1e-9]),
    "gap1_sar4_small": (None, (1, 0, 0), (1, 0, 0, 4), "n", [0.4, 0.5, 1e-9]),
    "gap1_ar1_const_small": (None, (1, 0, 0), (0, 0, 0, 0), "c", [1e-5, 0.6, 1e-9]),
}
# Positions of the missing observations, by case.
GAPS = {
    "gap1_ar1_unit": [1],
    "gap1_ar1_small": [1],
    "gap1_ar1_tiny": [1],
    "gap2_ar1_small": [2],
    "gap_two_ar1_small": [1, 20],
    "gap_early_ar1_small": [1, 2],
    "gap1_ar2_small": [1],
    "gap1_arma11_small": [1],
    "gap1_sar4_small": [3],
    "gap1_ar1_const_small": [1],
}


def series(name):
    y, *_ = SPECS[name]
    if y is not None:
        return np.array(y, float)
    scale = np.sqrt(SPECS[name][4][-1])
    rng = np.random.default_rng(8400 + list(SPECS).index(name))
    y = rng.normal(size=40) * scale
    for i in GAPS[name]:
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
    yield "tsa_sarimax_interior_gap", clean({"cases": out})
