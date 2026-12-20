"""t_test, f_test and wald_test reference values (matrix form). See tools/gen_fixtures.py.

Each case fits one model and records a list of tests on it. A test is the restriction
matrix `r` (and `q`), the call options and everything statsmodels returns.
"""
import warnings

import numpy as np
import statsmodels.api as sm

F = sm.families


def ravel(a):
    return np.asarray(a, float).ravel().tolist()


def run_tests(res, tests, ci_alphas=(0.05, 0.2)):
    """Run each `(kind, r, q, opt)` on `res`; `opt` is use_t for t_test and use_f for wald_test."""
    out = []
    for kind, r, q, opt in tests:
        r = np.asarray(r, float)
        arg = r if q is None else (r, np.asarray(q, float))
        entry = {"kind": kind, "r": r.tolist(), "q": None if q is None else list(map(float, q)),
                 "option": opt}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "t":
                t = res.t_test(arg, use_t=opt)
                entry.update(
                    effect=ravel(t.effect), sd=ravel(t.sd), tvalue=ravel(t.tvalue),
                    pvalue=ravel(t.pvalue), df_denom=float(t.df_denom) if t.distribution == "t" else None,
                    use_t=t.distribution == "t",
                    conf_int={str(a): np.asarray(t.conf_int(alpha=a)).reshape(-1, 2).tolist()
                              for a in ci_alphas},
                )
            elif kind == "f":
                w = res.f_test(arg)
                entry.update(statistic=float(np.squeeze(w.fvalue)), pvalue=float(w.pvalue),
                             df_num=float(w.df_num), df_denom=float(w.df_denom), dist="F")
            else:
                w = res.wald_test(arg, use_f=opt, scalar=True)
                if w.distribution == "F":
                    entry.update(statistic=float(np.squeeze(w.fvalue)), pvalue=float(w.pvalue),
                                 df_num=float(w.df_num), df_denom=float(w.df_denom), dist="F")
                else:
                    entry.update(statistic=float(np.squeeze(w.statistic)), pvalue=float(w.pvalue),
                                 df_num=float(w.df_denom), df_denom=None, dist="chi2")
        out.append(entry)
    return out


def standard_tests(k):
    """Restrictions that make sense for any model with a constant and k parameters."""
    eye = np.eye(k)
    slope0 = eye[1:2]
    tests = [
        ("t", slope0, None, None),
        ("t", slope0, [0.5], None),
        ("t", eye[1:3], None, None),
        ("t", eye[1:3], [0.3, -0.2], None),
        ("t", np.array([[0.0, 1.0, -1.0] + [0.0] * (k - 3)]), None, None),
        ("t", eye, None, None),
        ("t", np.array([[1.0, 2.0, -0.5] + [0.0] * (k - 3), [0.0, 1.0, 1.0] + [0.0] * (k - 3)]),
         [1.0, 0.0], None),
        ("f", slope0, None, None),
        ("f", eye[1:3], [0.3, -0.2], None),
        ("f", eye[1:], None, None),
        ("f", np.array([[0.0, 1.0, -1.0] + [0.0] * (k - 3), [0.0, 0.0, 1.0, -2.0][:k]]), None, None),
        ("wald", slope0, None, None),
        ("wald", eye[1:3], [0.3, -0.2], None),
        ("wald", eye[1:], None, None),
        ("wald", eye[1:], None, True),
        ("wald", eye[1:], None, False),
        ("wald", eye, [1.0, 0.5, -2.0, 0.0][:k], None),
        ("t", eye[1:3], None, True),
        ("t", eye[1:3], None, False),
    ]
    return tests


def case(name, res, extra, k):
    return name, {
        **extra,
        "use_t": bool(res.use_t),
        "params": ravel(res.params),
        "tests": run_tests(res, standard_tests(k)),
    }


def cases():
    rng = np.random.default_rng(37)
    n = 60
    X = rng.normal(size=(n, 3))
    Xs = sm.add_constant(X)
    k = Xs.shape[1]
    y = 1.0 + X @ np.array([0.8, -0.5, 0.0]) + rng.normal(size=n) * (0.4 + np.abs(X[:, 0]))
    base = {"x": Xs.tolist(), "y": y.tolist()}

    ols = sm.OLS(y, Xs)
    yield case("hyp_ols_nonrobust", ols.fit(), {**base, "model": "ols", "cov_type": "nonrobust"}, k)
    for hc in ("HC0", "HC1", "HC3"):
        yield case(f"hyp_ols_{hc.lower()}", ols.fit(cov_type=hc),
                   {**base, "model": "ols", "cov_type": hc}, k)
    yield case("hyp_ols_hc1_use_t", ols.fit(cov_type="HC1", use_t=True),
               {**base, "model": "ols", "cov_type": "HC1", "fit_use_t": True}, k)
    kw = {"maxlags": 3, "use_correction": True}
    yield case("hyp_ols_hac", ols.fit(cov_type="HAC", cov_kwds=kw),
               {**base, "model": "ols", "cov_type": "HAC", **kw}, k)

    w = 1.0 / (0.4 + np.abs(X[:, 0])) ** 2
    yield case("hyp_wls_nonrobust", sm.WLS(y, Xs, weights=w).fit(),
               {**base, "model": "wls", "weights": w.tolist(), "cov_type": "nonrobust"}, k)
    yield case("hyp_wls_hc1", sm.WLS(y, Xs, weights=w).fit(cov_type="HC1"),
               {**base, "model": "wls", "weights": w.tolist(), "cov_type": "HC1"}, k)

    # Longley: the examples in the statsmodels docstrings of f_test.
    d = sm.datasets.longley.load_pandas()
    Xl = sm.add_constant(d.exog)
    yl = d.endog
    res = sm.OLS(yl, Xl).fit()
    eye = np.eye(Xl.shape[1])
    tests = [
        ("f", eye[1:], None, None),
        ("f", np.array([[0, 0, 1, -1, 0, 0, 0], [0, 0, 0, 0, 0, 1, -1]]), None, None),
        ("wald", eye[1:], None, None),
        ("t", np.array([[0, 0, 1, -1, 0, 0, 0]]), None, None),
        ("t", eye, None, None),
    ]
    yield "hyp_ols_longley", {
        "model": "ols", "cov_type": "nonrobust", "x": np.asarray(Xl, float).tolist(),
        "y": np.asarray(yl, float).tolist(), "use_t": bool(res.use_t),
        "params": ravel(res.params), "tests": run_tests(res, tests),
    }

    # A duplicated column makes the covariance of the parameters singular: statsmodels
    # lowers the number of restrictions to the rank of the restriction covariance.
    Xd = np.column_stack([Xs, 2.0 * Xs[:, 1]])
    kd = Xd.shape[1]
    resd = sm.OLS(y, Xd).fit()
    tests = [
        ("f", np.eye(kd)[1:2], None, None),
        ("f", np.eye(kd)[[1, 4]], None, None),
        ("f", np.eye(kd)[1:], None, None),
        ("wald", np.eye(kd)[[1, 4]], None, None),
        ("wald", np.eye(kd)[1:], None, None),
        ("t", np.eye(kd), None, None),
    ]
    yield "hyp_ols_rank_deficient", {
        "model": "ols", "cov_type": "nonrobust", "x": Xd.tolist(), "y": y.tolist(),
        "use_t": bool(resd.use_t), "params": ravel(resd.params), "tests": run_tests(resd, tests),
    }

    # GLM: normal and chi-squared distributions by default.
    mu = np.exp(0.3 + X @ np.array([0.4, -0.3, 0.0]))
    counts = rng.poisson(mu).astype(float)
    prob = 1.0 / (1.0 + np.exp(-(0.2 + X @ np.array([0.9, -0.7, 0.0]))))
    binary = (rng.uniform(size=n) < prob).astype(float)
    glm_cases = [
        ("poisson", "poisson", counts, F.Poisson()),
        ("binomial", "binomial", binary, F.Binomial()),
        ("gaussian", "gaussian", y, F.Gaussian()),
    ]
    for tag, family, resp, fam in glm_cases:
        for cov in ("nonrobust", "HC0", "HC1"):
            res = sm.GLM(resp, Xs, family=fam).fit(cov_type=cov)
            yield case(f"hyp_glm_{tag}_{cov.lower()}", res,
                       {"model": "glm", "family": family, "x": Xs.tolist(), "y": resp.tolist(),
                        "cov_type": cov}, k)
