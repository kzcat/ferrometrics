"""SARIMAX at a nearly defective transition matrix (issue #79).

SARIMAX (2,0,1)x(1,0,0,3) without trend, n = 129, the draw (seed=20261221, model="sarimax",
index=87) of the differential harness. statsmodels' `fit()` does not leave its start parameters
(`mle_retvals["converged"]` is false): the AR polynomial has a root 4e-8 inside the unit
circle and the seasonal factor one at 2.3e-7, so the transition matrix of the stationary
initialization has three eigenvalues within 2e-7 of the unit circle and is nearly defective.
The doubling algorithm of the Lyapunov equation overflows there, and ferrometrics' `fit()`
returned the error "the log-likelihood is not finite" where statsmodels returns a result.

The statsmodels numbers at this point are not a reference. Its bilinear Lyapunov solver is
12% off the exact solution of the equation (measured against a 100-digit solve; the condition
number of the system is 4e21), its log-likelihood is -38.3 where a 100-digit Kalman filter
started from the exact solution gives -131.5, and the forecast variances it returns are
negative (recorded as `sm_forecast_var`). The test asserts what is well defined: `fit()`
returns a result, with finite numbers and positive forecast variances, and stays at
statsmodels' parameters. (`results_at` at those parameters is not tested: the point is
sensitive to the last bit of a parameter, see the test.)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.tsa_acf import clean  # noqa: E402

STEPS = 9


def case():
    c = diffgen.make_case(diffgen.load_models()["sarimax"], 20261221, "sarimax", 87)["input"]
    assert c["exog"] is None and not c["concentrate_scale"]
    x = np.asarray(c["x"], float)
    order, sorder, trend = tuple(c["order"]), tuple(c["seasonal_order"]), c["trend"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(x, order=order, seasonal_order=sorder, trend=trend)
        fit = model.fit(disp=False)
        fc = fit.get_forecast(STEPS)
    return {
        "name": "sarimax_87_near_defective_transition",
        "draw": "seed=20261221 model=sarimax index=87",
        "x": x,
        "order": list(order),
        "seasonal_order": list(sorder),
        "trend": trend,
        "param_names": list(model.param_names),
        "sm_params": np.asarray(fit.params),
        "sm_converged": bool(fit.mle_retvals["converged"]),
        "sm_llf": fit.llf,
        # negative: statsmodels' forecast variances are not usable at this point
        "sm_forecast_var": np.asarray(fc.var_pred_mean),
        "sm_forecast_mean": np.asarray(fc.predicted_mean),
        "steps": STEPS,
    }


def cases():
    yield "tsa_diff_sarimax_near_defective", {"cases": [clean(case())]}
