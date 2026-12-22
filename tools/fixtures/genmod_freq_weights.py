"""GLM with frequency weights whose total exceeds the number of rows.

statsmodels has no check of the number of rows against the rank of the design: it
counts observations as `wnobs = freq_weights.sum()` (`df_resid = wnobs - df_model - 1`),
so a fit with fewer rows than parameters is fine when the frequency weights add up to
more. Each case is fitted twice: with `freq_weights` (`<name>`) and on the same data
with every row repeated `freq_weights` times (`<name>_expanded`), where statsmodels
gives the same estimates and standard errors. See tools/gen_fixtures.py.

With as many rows as parameters the fit is saturated (the deviance is zero up to
rounding), so the cases are about the degrees of freedom and the observation check,
not the likelihood of a poor fit.
"""
import numpy as np

from fixtures.genmod_glm_ext import case

X2 = np.array([[1.0, 0.0], [1.0, 1.0]])
X3 = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 2.0, 1.0]])


def pair(name, y, X, fam, fw, expand=True):
    """The weighted fit and, for integer weights, the fit on the repeated rows."""
    yield case(name, y, X, fam, freq_weights=fw)
    if expand:
        reps = np.asarray(fw).astype(int)
        yield case(f"{name}_expanded", np.repeat(y, reps), np.repeat(X, reps, axis=0), fam)


def cases():
    poisson = {"name": "poisson"}
    # The issue: two rows, two coefficients, total weight 10.
    yield from pair("glm_fw_nobs_poisson", np.array([2.0, 4.0]), X2, poisson, [5.0, 5.0])
    yield from pair("glm_fw_nobs_poisson_3x3", np.array([2.0, 4.0, 3.0]), X3, poisson,
                    [2.0, 3.0, 2.0])
    yield from pair("glm_fw_nobs_poisson_one_row", np.array([3.0]), np.ones((1, 1)), poisson,
                    [4.0])
    yield from pair("glm_fw_nobs_binomial_fraction", np.array([0.3, 0.6]), X2,
                    {"name": "binomial"}, [5.0, 5.0])
    # Weights that are not counts: the total is 3 > 2 parameters, no repeated-rows twin.
    yield from pair("glm_fw_nobs_poisson_fractional", np.array([2.0, 4.0]), X2, poisson,
                    [1.5, 1.5], expand=False)
    # Estimated scale: zero deviance, so the scale and standard errors are rounding noise.
    yield from pair("glm_fw_nobs_gaussian", np.array([2.0, 4.0]), X2, {"name": "gaussian"},
                    [5.0, 5.0])
