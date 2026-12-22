"""ARIMA/SARIMAX end-to-end fits that ended at a worse point than statsmodels' fit.

Series drawn by the differential harness (tools/differential) where the likelihood has a
maximum near the stationarity or invertibility boundary and the old line search of
ferrometrics' L-BFGS drifted elsewhere:

* SARIMAX (2,0,2)x(1,1,0,12), n = 245, draw (seed=20261221, model="sarimax", index=108),
  issue #45: the fit ran to the boundary where the AR and MA factors cancel (llf -370.51) and
  then returned an error there; statsmodels reaches about -367.7.
* ARIMA (0,2,2), n = 61, draw (seed=20261219, model="arima", index=311), issue #18:
  ferrometrics -102.36, statsmodels -99.01 (MA root 1.0029).

Each case records statsmodels' default fit and the same optimizer with complex-step gradients
run to tight convergence (as tools/fixtures/tsa_arima.py), so the reference is the better of
the two.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.tsa_acf import clean  # noqa: E402

DRAWS = [
    ("sarimax", 20261221, 108),
    ("arima", 20261219, 311),
]


def case(model_name, seed, index):
    c = diffgen.make_case(diffgen.load_models()[model_name], seed, model_name, index)["input"]
    assert c["exog"] is None
    x = np.asarray(c["x"], float)
    order, sorder, trend = tuple(c["order"]), tuple(c["seasonal_order"]), c["trend"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if c["cls"] == "ARIMA":
            model = ARIMA(x, order=order, seasonal_order=sorder, trend=trend,
                          concentrate_scale=c["concentrate_scale"])
            res = model.fit()
        else:
            model = SARIMAX(x, order=order, seasonal_order=sorder, trend=trend,
                            concentrate_scale=c["concentrate_scale"],
                            enforce_stationarity=c["enforce"], enforce_invertibility=c["enforce"])
            res = model.fit(disp=0)
        kw = dict(maxiter=2000, factr=10, pgtol=1e-10, optim_score="approx", optim_complex_step=True)
        tight = model.fit(method_kwargs=kw) if c["cls"] == "ARIMA" else model.fit(disp=0, **kw)
    return clean({
        "draw": f"seed={seed} model={model_name} index={index}",
        "class": c["cls"],
        "x": x,
        "order": list(order),
        "seasonal_order": list(sorder),
        "trend": trend,
        "concentrate_scale": c["concentrate_scale"],
        "enforce": c["enforce"],
        "param_names": list(model.param_names),
        "start_params": np.asarray(model.start_params),
        "params": np.asarray(res.params),
        "llf": res.llf,
        "converged": bool(res.mle_retvals["converged"]),
        "params_tight": np.asarray(tight.params),
        "llf_tight": tight.llf,
    })


def cases():
    yield "tsa_diff_sarimax_boundary", {"cases": [case(*d) for d in DRAWS]}
