"""ARIMA fit whose path runs to a double AR unit root (issue #104).

ARIMA (2,0,2) with `trend="t"`, n = 94, the draw (seed=20261225, model="arima", index=213) of
the differential harness: a constant of about 1.525 plus noise of sd 1e-3. The start
parameters already have a double AR root 3.7e-4 outside the unit circle, and the likelihood
keeps rising towards the boundary where the AR and MA factors both approach `(1 - L)^2`.
statsmodels' default fit stops early (`converged` false) at 482.74 and its tight fit at 484.2
(CI runner) to 484.6 (another Linux machine); ferrometrics' fit climbs past both, as a 100-digit Kalman filter confirms along its
path (`tools/differential/kalman_mpref.py` on the detrended series).

ferrometrics' fit returned `Err` there, or with the double-double filter of #94 a result at
llf -103146: one trial point of the line search, 2e-11 from the double root, has a
complex-step objective of +1195043 (a negative forecast error variance, whose complex
logarithm is finite), so the optimizer moved there. The real filter at that point gives
-103146.46, as the 100-digit filter does.

The case records statsmodels' default fit and its tight complex-step fit (as
tools/fixtures/tsa_diff_sarimax_boundary.py does).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.tsa_acf import clean  # noqa: E402

SEED, INDEX = 20261225, 213


def case():
    c = diffgen.make_case(diffgen.load_models()["arima"], SEED, "arima", INDEX)["input"]
    assert c["exog"] is None and not c["concentrate_scale"] and c["cls"] == "ARIMA"
    x = np.asarray(c["x"], float)
    order, sorder, trend = tuple(c["order"]), tuple(c["seasonal_order"]), c["trend"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(x, order=order, seasonal_order=sorder, trend=trend)
        res = model.fit()
        kw = dict(maxiter=2000, factr=10, pgtol=1e-10, optim_score="approx", optim_complex_step=True)
        tight = model.fit(method_kwargs=kw)
    return clean({
        "draw": f"seed={SEED} model=arima index={INDEX}",
        "x": x,
        "order": list(order),
        "seasonal_order": list(sorder),
        "trend": trend,
        "param_names": list(model.param_names),
        "start_params": np.asarray(model.start_params),
        "params": np.asarray(res.params),
        "llf": res.llf,
        "loglike_at_params": model.loglike(res.params),
        "converged": bool(res.mle_retvals["converged"]),
        "params_tight": np.asarray(tight.params),
        "llf_tight": tight.llf,
    })


def cases():
    yield "tsa_diff_arima_double_unit_root", case()
