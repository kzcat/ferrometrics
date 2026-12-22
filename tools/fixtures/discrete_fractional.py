"""Logit with fractional responses (issues #53 and #54). See tools/gen_fixtures.py.

statsmodels' Logit accepts responses in [0, 1] (`_continuous_ok`), and Probit does not.
Its loglike is sum(log(Lambda(q * xb))) with q = 2y - 1 while score and hessian are the
ones of the binomial likelihood, so the fit is the quasi-ML estimate and `llnull` is the
value reached by `fit(method="nm")` on the constant-only model (the following BFGS call
cannot improve it: its gradient is not the gradient of the objective). That value is the
maximum over c of sum(log(Lambda(q * c))), or its supremum when the maximum does not exist.

Next to the default `llnull` each case stores `llnull_tight`, the same Nelder-Mead fit
with xtol=1e-12 and ftol=1e-14, which is the maximum to about 1e-15. The default result
differs from it by up to 6e-10 (Nelder-Mead stops at xtol=ftol=1e-4); the Rust test
compares against both.
"""
import warnings

import numpy as np
import statsmodels.api as sm

from fixtures.discrete_binary import binary_case


def fractional_case(name, y, X):
    name, d = binary_case(name, sm.Logit, y, X)
    y = np.asarray(y, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        null = sm.Logit(y, np.ones(len(y))).fit(
            method="nm", xtol=1e-12, ftol=1e-14, maxiter=20000, disp=0, warn_convergence=False
        )
    d["llnull_tight"] = float(null.llf)
    return name, d


def cases():
    # The example of issue #54: llnull (-3.556) is above llf (-3.656), so llr < 0.
    x = sm.add_constant(np.arange(6.0))
    yield fractional_case("logit_fractional_issue", [0.0, 0.25, 0.5, 1.0, 0.25, 0.0], x)

    rng = np.random.default_rng(53)
    n = 60
    Z = rng.normal(size=(n, 2))
    X = sm.add_constant(Z)
    p = 1 / (1 + np.exp(-(0.3 + Z @ np.array([1.0, -0.5]))))

    # Many values strictly inside (0, 1).
    y_inner = np.clip(0.5 * p + 0.5 * rng.beta(3.0, 2.0, size=n), 0.01, 0.99)
    yield fractional_case("logit_fractional_interior", y_inner, X)

    # Zeros, ones and fractions in one response.
    u = rng.random(n)
    y_mixed = np.where(u < 0.3, 0.0, np.where(u < 0.55, 1.0, np.round(rng.random(n), 2)))
    yield fractional_case("logit_fractional_mixed", y_mixed, X)

    # Multiples of 0.25, without a constant column.
    y_quarter = np.round(4 * p) / 4
    yield fractional_case("logit_fractional_noconst", y_quarter, Z)

    # All responses at least 0.5 with some exactly 0.5: no finite maximum of the null
    # objective exists, and statsmodels returns its supremum, (number of 0.5) * log(0.5).
    x8 = sm.add_constant(np.arange(8.0))
    y_ge = [0.5, 0.75, 0.5, 0.9, 1.0, 0.6, 0.95, 0.8]
    yield fractional_case("logit_fractional_no_null_maximum", y_ge, x8)

    yield from probit_rejection_cases()


def probit_rejection_cases():
    """Probit(y, X) with a fractional y: the exception statsmodels raises (issue #53)."""
    x = sm.add_constant(np.arange(6.0))
    for name, y in [
        ("probit_fractional_rejected_issue", [0.0, 0.25, 0.5, 1.0, 0.25, 0.0]),
        ("probit_fractional_rejected_half", [0.0, 0.0, 0.5, 1.0, 1.0, 0.0]),
        ("probit_fractional_rejected_near_one", [0.0, 0.0, 1.0, 0.999, 1.0, 0.0]),
    ]:
        try:
            sm.Probit(np.asarray(y, float), x)
        except Exception as e:  # noqa: BLE001 - the type and message are the reference
            err = {"type": type(e).__name__, "message": str(e)}
        else:
            raise AssertionError(f"{name}: statsmodels accepted the response")
        yield name, {"model": "probit", "y": y, "x": x.tolist(), "error": err}
