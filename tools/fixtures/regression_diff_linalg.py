"""Regression fixtures for bugs found by the differential harness (tools/differential).

* diff_wls_svd_accuracy: nalgebra's SVD of the small factor R was off by 2e-7 (relative) on a
  well-conditioned weighted design (condition number 1.3e3), moving coefficients in the 6th digit.
  The design is draw (seed=1, model="wls", index=125) of the harness.
* diff_ols_const_collinear: an exactly rank-deficient design [1, c] with a constant c and n = 351.
  QR-first SVDs put rounding noise of sqrt(n) * eps into the zero singular value (1.7e-15
  relative, above the 1e-15 cut-off), so the design was treated as full rank and the
  coefficients came out as 1e8 instead of the minimum-norm solution. Draw (1, "ols", 1360).
* diff_ols_hc3_rankdef / diff_ols_hac_rankdef: robust F test on a rank-deficient design. The
  covariance of the slopes is singular; inverting it gave F = 1e16 or NaN, statsmodels uses
  pinv and the rank as the number of restrictions.
* diff_ols_hc2_high_leverage / diff_ols_hc3_high_leverage: one row of a well-conditioned design
  with `1 - h` of about 2e-4, far above the rounding error of `h` (about 1e-14 there), so HC2 and
  HC3 divide by it as usual. They guard the rule that treats a leverage as 1 only within its
  rounding error (`LEVERAGE_ROUNDING` in src/regression/linear_model.rs).
"""
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "differential"))
import gen as diffgen  # noqa: E402

from fixtures.regression_robust import robust_case  # noqa: E402


def harness_input(model, seed, index):
    case = diffgen.make_case(diffgen.load_models()[model], seed, model, index)
    return {k: np.asarray(v, float) if not isinstance(v, (str, bool, type(None))) else v
            for k, v in case["input"].items()}


def plain(case):
    """JSON-safe copy: numpy arrays and scalars become lists and floats."""
    name, data = case

    def conv(v):
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, np.ndarray):
            return conv(v.tolist())
        if isinstance(v, np.generic):
            return v.item()
        return v

    return name, conv(data)


def cases():
    yield from (plain(c) for c in _cases())


def _cases():
    c = harness_input("wls", 1, 125)
    y, X, w = c["y"], c["x"], c["weights"]
    yield robust_case("diff_wls_svd_accuracy", sm.WLS(y, X, weights=w), y, X, "nonrobust",
                      extra={"model": "wls", "weights": w.tolist()})

    c = harness_input("ols", 1, 1360)
    y, X = c["y"], c["x"]
    res = sm.OLS(y, X).fit()
    yield "diff_ols_const_collinear", {
        "y": y.tolist(), "x": X.tolist(), "params": np.asarray(res.params).tolist(),
        "bse": np.asarray(res.bse).tolist(), "fittedvalues": np.asarray(res.fittedvalues).tolist(),
        "ssr": float(res.ssr), "llf": float(res.llf), "df_resid": float(res.df_resid),
    }

    rng = np.random.default_rng(20261218)
    n = 60
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2, 2.0 * x1])
    y = 1.0 + 0.5 * x1 - x2 + rng.normal(size=n) * (0.5 + np.abs(x1))
    yield robust_case("diff_ols_hc3_rankdef", sm.OLS(y, X), y, X, "HC3", extra={"model": "ols"})
    yield robust_case("diff_ols_hac_rankdef", sm.OLS(y, X), y, X, "HAC", extra={"model": "ols"},
                      cov_kwds={"maxlags": 3, "use_correction": True})

    rng = np.random.default_rng(20261228)
    n = 30
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    X[0, 1:] *= 150.0
    y = X @ np.array([1.0, 0.3, -0.2]) + rng.normal(size=n)
    h = np.sum(np.linalg.qr(X)[0] ** 2, axis=1)
    assert 1e-4 < 1.0 - h[0] < 1e-3, 1.0 - h[0]
    for cov in ("HC2", "HC3"):
        yield robust_case(f"diff_ols_{cov.lower()}_high_leverage", sm.OLS(y, X), y, X, cov,
                          extra={"model": "ols", "one_minus_h": float(1.0 - h[0])})
