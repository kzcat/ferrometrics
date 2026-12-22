"""t_test, f_test and wald_test on Logit and Probit results. See tools/gen_fixtures.py.

Same call format as regression_hypothesis_options.py: the matrix form of the restriction, a
`q` vector, use_t / use_f, and the options cov_p, invcov and df_constraints. The discrete
results use the normal and chi-squared distributions by default (use_t is False) and
df_resid = nobs - rank(X) as the denominator when t or F is requested.
"""
import numpy as np
import statsmodels.api as sm

from fixtures.regression_hypothesis_options import ravel, run_tests, option_tests, test


def standard_tests(k):
    """The matrix form without options, as in regression_hypothesis.py."""
    eye = np.eye(k)
    slope0 = eye[1:2]
    pad = [0.0] * (k - 3)
    return [
        test("t", slope0),
        test("t", slope0, q=[0.5]),
        test("t", eye[1:3]),
        test("t", eye[1:3], q=[0.3, -0.2]),
        test("t", np.array([[0.0, 1.0, -1.0] + pad])),
        test("t", eye),
        test("t", np.array([[1.0, 2.0, -0.5] + pad, [0.0, 1.0, 1.0] + pad]), q=[1.0, 0.0]),
        test("t", eye[1:3], option=True),
        test("t", eye[1:3], option=False),
        test("f", slope0),
        test("f", eye[1:3], q=[0.3, -0.2]),
        test("f", eye[1:]),
        test("f", np.array([[0.0, 1.0, -1.0] + pad, [0.0, 0.0, 1.0, -2.0][:k]])),
        test("wald", slope0),
        test("wald", eye[1:3], q=[0.3, -0.2]),
        test("wald", eye[1:]),
        test("wald", eye[1:], option=True),
        test("wald", eye[1:], option=False),
        test("wald", eye, q=[1.0, 0.5, -2.0, 0.0][:k]),
    ]


def case(name, model, y, X):
    res = model(y, X).fit(disp=0)
    k = X.shape[1]
    alt_cov = model(y, X).fit(disp=0, cov_type="HC0").cov_params()
    tests = standard_tests(k) + option_tests(res, np.asarray(alt_cov))
    return name, {
        "model": "logit" if model is sm.Logit else "probit",
        "x": np.asarray(X, float).tolist(), "y": np.asarray(y, float).tolist(),
        "use_t": bool(res.use_t), "df_resid": float(res.df_resid), "params": ravel(res.params),
        "tests": run_tests(res, tests),
    }


def cases():
    d = sm.datasets.spector.load_pandas()
    Xsp = sm.add_constant(d.exog)
    ysp = np.asarray(d.endog)
    yield case("hypdisc_logit_spector", sm.Logit, ysp, np.asarray(Xsp, float))
    yield case("hypdisc_probit_spector", sm.Probit, ysp, np.asarray(Xsp, float))

    rng = np.random.default_rng(143)
    n = 90
    X = rng.normal(size=(n, 3))
    Xs = sm.add_constant(X)
    lin = 0.3 + X @ np.array([0.9, -0.7, 0.0])
    y_logit = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-lin))).astype(float)
    y_probit = (lin + rng.normal(size=n) > 0).astype(float)
    yield case("hypdisc_logit_synthetic", sm.Logit, y_logit, Xs)
    yield case("hypdisc_probit_synthetic", sm.Probit, y_probit, Xs)
    # An intercept-free design with four columns: a different rank and df_resid.
    X4 = np.column_stack([X, X[:, 0] * X[:, 1]])
    yield case("hypdisc_logit_noconst", sm.Logit, y_logit, X4)
