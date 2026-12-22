"""Results at a point with a lag polynomial root on the unit circle (issue #69).

`model.smooth(params)` of statsmodels at parameters where a lag polynomial has a root within
1e-7 of the unit circle. ferrometrics' `Sarimax::results_at` and `fit` returned an error there:
the complex-step scores of the OPG covariance move the roots past the circle, and the stationary
initialization is not defined on the step. The point of this fixture is that the log-likelihood,
the residuals and the forecasts are finite and match, and that the standard errors are `NaN` in
ferrometrics.

* SARIMAX (2,0,2)x(1,1,0,12), n = 245, draw (seed=20261221, model="sarimax", index=108),
  at the end point of the optimizer before PR #67 that is given in issue #45: both lag
  polynomials have a root within 3e-12 of the unit circle (llf -370.51).
* ARIMA (2,0,2) with a time trend and missing values, n = 48, draw (seed=20261221,
  model="arima", index=290), at statsmodels' own fit: the AR polynomial is (1 - L)^2 to 2e-7.
  `fit()` ended there and returned an error.
* SARIMAX (2,0,0), n = 60, at phi1 = 1, phi2 = -(1 - 1e-12) (complex roots) on a deterministic series.

statsmodels' own standard errors at these points are noise, not a reference: they move by
orders of magnitude when the step of the complex-step scores is multiplied by 0.1 or 10 (each
case records them at the steps 0.1, 1 and 10 times the default as `bse_step_0_1`, `bse` and
`bse_step_10`, and the largest relative change as `bse_step_spread`).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import statsmodels.tsa.statespace.tools as sstools
from statsmodels.tools.numdiff import approx_fprime_cs
from statsmodels.tools.tools import pinv_extended
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402
from models.tsa import _doubling_lyapunov  # noqa: E402

from fixtures.tsa_acf import clean  # noqa: E402

STEPS = 6

# The end point of the fit of issue #45 (rounded as printed there).
POINT_108 = [1.6826864, -0.9999999999942, -1.6826845, 0.99999999995, -0.4611, 1.3351]


def model_for(cls, x, order, sorder, trend):
    if cls == "ARIMA":
        return ARIMA(x, order=order, seasonal_order=sorder, trend=trend)
    return SARIMAX(x, order=order, seasonal_order=sorder, trend=trend)


def opg_bse(model, params, scale):
    """OPG standard errors as MLEResults computes them, with the complex step of the scores
    (sqrt(eps) * max(|x|, 0.1)) multiplied by `scale`."""
    eps = np.sqrt(np.finfo(float).eps) * np.maximum(np.abs(params), 0.1) * scale
    s = approx_fprime_cs(params, model.loglikeobs, epsilon=eps,
                         kwargs={"transformed": True, "includes_fixed": True, "complex_step": True})
    s = s[int(model.loglikelihood_burn):]
    cov, _ = pinv_extended(s.T @ s)
    return np.sqrt(np.diag(cov))


def doubling_reference(make, params):
    """The same statsmodels filter started from a doubling-algorithm solution of the Lyapunov
    equation (what ferrometrics uses), entered as a known initialization: the construction of
    `stationary_init_error` in tools/differential/models/tsa.py. statsmodels' own solver is a
    bilinear transformation whose error grows with the condition of the transition matrix, which
    near a unit root is the difference between ferrometrics' numbers and the default ones."""
    model = make()
    model.update(params)
    solver, eigvals = sstools.solve_discrete_lyapunov, np.linalg.eigvals
    sstools.solve_discrete_lyapunov = _doubling_lyapunov
    # `Initialization.__call__` refuses a transition matrix with an eigenvalue above 1 - 1e-10;
    # the points of this fixture are closer than that, so the check is switched off here
    # (the doubling algorithm converges there: the call raises otherwise).
    np.linalg.eigvals = lambda a: np.zeros(len(a))
    try:
        mean, diffuse_cov, stationary_cov = model.ssm.initialization(model=model.ssm)
    finally:
        sstools.solve_discrete_lyapunov = solver
        np.linalg.eigvals = eigvals
    ref = make()
    ref.update(params)
    ref.ssm.initialize_known(mean, stationary_cov + ref.initial_variance * diffuse_cov)
    res = ref.smooth(params, cov_type="none")
    burn = int(ref.loglikelihood_burn)
    llf_obs = np.asarray(res.llf_obs, float).copy()
    llf_obs[:burn] = 0.0
    fc = res.get_forecast(STEPS)
    return {
        "llf": float(llf_obs.sum()),
        "llf_obs": llf_obs,
        "resid": np.asarray(res.resid),
        "fittedvalues": np.asarray(res.fittedvalues),
        "forecast_mean": np.asarray(fc.predicted_mean),
        "forecast_var": np.asarray(fc.var_pred_mean),
    }


def gap(a, b, relative):
    """Largest difference of the entries finite in both: relative to max(|b|, 1) or absolute."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[ok] - b[ok])
    return float(np.max(d / np.maximum(np.abs(b[ok]), 1.0) if relative else d, initial=0.0))


def reference(name, cls, x, order, sorder, trend, params, draw):
    x = np.asarray(x, float)
    params = np.asarray(params, float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = model_for(cls, x, order, sorder, trend)
        res = model.smooth(params)
        fc = res.get_forecast(STEPS)
        loglikeobs = np.asarray(model.loglikeobs(params))
        dbl = doubling_reference(lambda: model_for(cls, x, order, sorder, trend), params)
        noise = {f"bse_step_{k}": opg_bse(model, params, s)
                 for k, s in (("0_1", 0.1), ("10", 10.0))}
    bse = np.asarray(res.bse)
    spread = max(float(np.max(np.abs(v - bse) / np.abs(bse))) for v in noise.values())
    return {
        "name": name,
        "draw": draw,
        "class": cls,
        "x": x,
        "order": list(order),
        "seasonal_order": list(sorder),
        "trend": trend,
        "param_names": list(model.param_names),
        "params": params,
        "llf": res.llf,
        "aic": res.aic,
        "bic": res.bic,
        "hqic": res.hqic,
        "nobs_effective": int(res.nobs_effective),
        "loglikeobs": loglikeobs,
        "resid": np.asarray(res.resid),
        "fittedvalues": np.asarray(res.fittedvalues),
        "forecast_mean": np.asarray(fc.predicted_mean),
        "forecast_var": np.asarray(fc.var_pred_mean),
        "doubling": dbl,
        # how far statsmodels' default initialization is from the doubling one
        "init_gap": {
            "llf": abs(res.llf - dbl["llf"]) / abs(dbl["llf"]),
            "loglikeobs": gap(loglikeobs, dbl["llf_obs"], True),
            "resid": gap(res.resid, dbl["resid"], False),
            "forecast_mean": gap(fc.predicted_mean, dbl["forecast_mean"], True),
            "forecast_var": gap(fc.var_pred_mean, dbl["forecast_var"], True),
        },
        "bse": bse,
        "bse_step_spread": spread,
        "warnings": sorted({str(w.message) for w in caught}),
        **noise,
    }


def drawn(model_name, seed, index):
    c = diffgen.make_case(diffgen.load_models()[model_name], seed, model_name, index)["input"]
    assert c["exog"] is None and not c["concentrate_scale"]
    return c, f"seed={seed} model={model_name} index={index}"


def case_108():
    c, draw = drawn("sarimax", 20261221, 108)
    return reference("sarimax_108_issue_45_end_point", "SARIMAX", c["x"], tuple(c["order"]),
                     tuple(c["seasonal_order"]), c["trend"], POINT_108, draw)


def case_290():
    c, draw = drawn("arima", 20261221, 290)
    x = np.asarray(c["x"], float)
    order, sorder, trend = tuple(c["order"]), tuple(c["seasonal_order"]), c["trend"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model_for("ARIMA", x, order, sorder, trend).fit()
    out = reference("arima_290_statsmodels_fit", "ARIMA", x, order, sorder, trend,
                    np.asarray(fit.params), draw)
    out["fit_llf"] = fit.llf
    out["fit_converged"] = bool(fit.mle_retvals["converged"])
    return out


def case_ar2():
    rng = np.random.default_rng(69)
    y = np.cumsum(rng.normal(size=60)) * 0.1 + rng.normal(size=60)
    return reference("sarimax_ar2_complex_roots_1e_12", "SARIMAX", y, (2, 0, 0), (0, 0, 0, 0), "n",
                     [1.0, -(1 - 1e-12), 1.2], "rng=default_rng(69)")


def cases():
    yield "tsa_diff_sarimax_unit_root", {"cases": [clean(case_108()), clean(case_290()), clean(case_ar2())]}
