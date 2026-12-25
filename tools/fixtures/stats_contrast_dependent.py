"""wald_test and f_test with linearly dependent restriction rows. See tools/gen_fixtures.py.

`LikelihoodModelResults.wald_test` does not look at the rank of R. It takes `pinv(R V R')`,
`J_ = matrix_rank(R V R')` and, when `J_ < J`, uses `J_` as the number of restrictions (the F
statistic is divided by it, it is `df_num`, and it is the degrees of freedom of the chi-squared
distribution). The cases cover a repeated row, a scaled repeat, a row that is the sum of two
others, all rows dependent with a consistent and an inconsistent `q`, a zero row, and
`df_constraints` and `cov_p` on top, for OLS, WLS, GLS, GLM, Logit and Probit results.

`models()` and `fit()` are shared with stats_contrast_constraints.py.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from fixtures.regression_hypothesis_options import ravel, run_tests, test

F = sm.families


def models(n_x=3):
    """Specs of the fitted models: a name, the model kind and its data (`n_x` regressors)."""
    rng = np.random.default_rng(76)
    n = 70
    X = rng.normal(size=(n, n_x))
    Xs = sm.add_constant(X)

    def pad(coefs):
        return np.array((list(coefs) + [0.0] * n_x)[:n_x])

    lin = 1.0 + X @ pad([0.8, -0.5, 0.0])
    scale = 0.4 + np.abs(X[:, 0])
    y = lin + rng.normal(size=n) * scale
    base = {"x": Xs.tolist()}
    w = 1.0 / scale**2
    idx = np.arange(n)
    sigma = 0.5 ** np.abs(np.subtract.outer(idx, idx))
    y_gls = lin + np.linalg.cholesky(sigma) @ rng.normal(size=n)
    prob = 1.0 / (1.0 + np.exp(-(0.2 + X @ pad([0.9, -0.7, 0.0]))))
    binary = (rng.uniform(size=n) < prob).astype(float)
    probit_y = (0.2 + X @ pad([0.6, -0.4, 0.0]) + rng.normal(size=n) > 0).astype(float)
    counts = rng.poisson(np.exp(0.3 + X @ pad([0.4, -0.3, 0.0]))).astype(float)
    return [
        ("ols", {**base, "model": "ols", "y": y.tolist()}),
        ("wls", {**base, "model": "wls", "y": y.tolist(), "weights": w.tolist()}),
        ("gls", {**base, "model": "gls", "y": y_gls.tolist(), "sigma": sigma.tolist()}),
        ("glm_poisson", {**base, "model": "glm", "family": "poisson", "y": counts.tolist()}),
        ("glm_binomial", {**base, "model": "glm", "family": "binomial", "y": binary.tolist()}),
        ("logit", {**base, "model": "logit", "y": binary.tolist()}),
        ("probit", {**base, "model": "probit", "y": probit_y.tolist()}),
    ]


def fit(spec, names=None):
    """Fit the model of a spec with real statsmodels; with `names` the columns are named."""
    y, x = np.asarray(spec["y"], float), np.asarray(spec["x"], float)
    if names is not None:
        x = pd.DataFrame(x, columns=names)
    kind = spec["model"]
    if kind == "ols":
        return sm.OLS(y, x).fit()
    if kind == "wls":
        return sm.WLS(y, x, weights=np.asarray(spec["weights"], float)).fit()
    if kind == "gls":
        return sm.GLS(y, x, sigma=np.asarray(spec["sigma"], float)).fit()
    if kind == "glm":
        fam = {"poisson": F.Poisson(), "binomial": F.Binomial()}[spec["family"]]
        return sm.GLM(y, x, family=fam).fit()
    if kind == "logit":
        return sm.Logit(y, x).fit(disp=0)
    return sm.Probit(y, x).fit(disp=0)


def dependent_tests(res):
    """Restriction matrices with dependent rows (the model has four parameters)."""
    eye = np.eye(4)
    e0, e1, e2, e3 = eye
    own = np.asarray(res.cov_params())
    # Consistent q: the dependent rows agree. Inconsistent q: they contradict each other.
    cases = [
        # the same row twice, a scaled repeat
        (np.array([e1, e1]), [None, [0.3, 0.3], [0.3, 0.1]]),
        (np.array([e1, 2 * e1]), [None, [0.3, 0.6], [0.3, 0.5]]),
        # a row that is the sum of two others
        (np.array([e1, e2, e1 + e2]), [None, [0.2, -0.1, 0.1], [0.2, -0.1, 0.5]]),
        # the first two rows and the difference of the others
        (np.array([e1 - e2, e2 - e3, e1 - e3]), [None, [0.1, 0.2, 0.3], [0.1, 0.2, 0.0]]),
        # all rows dependent on one
        (np.array([e1 + e2, 2 * (e1 + e2), -3 * (e1 + e2)]),
         [None, [0.5, 1.0, -1.5], [0.5, 1.0, 1.5]]),
        # four rows of rank three, five rows of rank four (one of them the constant)
        (np.array([e1, e2, e3, e1 + e2 + e3]), [None, [0.1, 0.2, 0.3, 0.6], [0.1, 0.2, 0.3, 0.0]]),
        (np.array([e0, e1, e2, e3, e0 + e1]), [None, [0.1, 0.2, 0.3, 0.4, 0.3]]),
        # a zero row (all rows zero is R V R' = 0, in regression_hypothesis_zero_variance.py)
        (np.array([e1, np.zeros(4)]), [None, [0.2, 0.0]]),
        # rows that are dependent only up to a real combination
        (np.array([[0.0, 1.0, 0.5, -0.25], [0.0, 2.0, 1.0, -0.5], [1.0, 0.0, 0.0, 0.0]]), [None]),
    ]
    out = []
    for r, qs in cases:
        for q in qs:
            out += [test("f", r, q=q), test("wald", r, q=q), test("wald", r, q=q, option=True),
                    test("wald", r, q=q, option=False)]
        out.append(test("t", r))
    r = np.array([e1, e2, e1 + e2])
    alt = 1.7 * own + 0.1 * np.diag(np.diag(own))
    out += [
        # the options on top of the lowered rank
        test("wald", r, df_constraints=3, option=False),
        test("wald", r, q=[0.2, -0.1, 0.5], df_constraints=1, option=True),
        test("f", r, cov_p=alt),
        test("wald", r, q=[0.2, -0.1, 0.5], cov_p=alt, option=False),
        test("t", r, cov_p=alt),
    ]
    return out


def cases():
    for tag, spec in models():
        res = fit(spec)
        tests = run_tests(res, dependent_tests(res))
        assert any(t["df_num"] < len(t["r"]) for t in tests if t["kind"] != "t")
        yield f"depends_{tag}", {
            **spec, "use_t": bool(res.use_t), "df_resid": float(res.df_resid),
            "params": ravel(res.params), "tests": tests,
        }
