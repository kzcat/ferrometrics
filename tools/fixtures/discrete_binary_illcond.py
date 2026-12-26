"""Logit / Probit with an ill-conditioned Hessian (issue #121). See tools/gen_fixtures.py.

The covariance is the inverse of the Hessian at the optimum. With 2 to 4 parameters
nalgebra's `try_inverse` uses explicit cofactor formulas that lose far more digits than
the LU with partial pivoting behind `numpy.linalg.inv`; these designs have a Hessian of
condition about 1e6 to 1e7, where the difference is visible at the 1e-8 parity tolerance.
"""
import numpy as np
import statsmodels.api as sm

from fixtures.discrete_binary import binary_case


def design(seed, n, p, scale):
    """n x p design: a constant and p - 1 regressors.

    p = 2: one regressor centred at `scale`, so the constant and the regressor are nearly
    collinear. p >= 3: the last regressor is the first plus `scale` * noise.
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p - 1))
    if p == 2:
        Z[:, 0] += scale
    else:
        Z[:, -1] = Z[:, 0] + scale * rng.normal(size=n)
    return sm.add_constant(Z)


def cases():
    # (parameters, scale, models): the 4-parameter Logit at scale 1e-4 (Hessian condition
    # 3.6e8) is the one where the cofactor inverse is visibly off, `bse` by 2e-8 against
    # 1e-9 for LU. The others are regression guards for the 2 and 3 parameter formulas and
    # for Probit. Ill-posed scales (1e-5, a 2-parameter shift of 3000) are left out:
    # statsmodels itself stops converging or loses the digits there.
    for p, scale, models in [
        (2, 300.0, (sm.Logit,)),
        (3, 1e-3, (sm.Logit, sm.Probit)),
        (4, 1e-3, (sm.Probit,)),
        (4, 1e-4, (sm.Logit,)),
    ]:
        X = design(1000 + p, 400, p, scale)
        if p == 2:
            beta = np.array([0.5 - scale, 1.0])
        else:
            beta = np.array([0.3, 0.8, 0.0, -0.5])[:p]
        eta = X @ beta
        y = np.random.default_rng(2000 + p).binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
        for model in models:
            yield binary_case(f"illcond_{model.__name__.lower()}_p{p}_{scale:g}", model, y, X)
