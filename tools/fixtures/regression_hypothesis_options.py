"""t_test, f_test and wald_test with the options cov_p, invcov and df_constraints.

The same call format as regression_hypothesis.py (see there), extended by the three options,
on OLS, WLS and GLM results. tools/fixtures/discrete_hypothesis.py reuses `run_tests` for Logit
and Probit. See tools/gen_fixtures.py.
"""
import warnings

import numpy as np
import statsmodels.api as sm

F = sm.families


def ravel(a):
    return np.asarray(a, float).ravel().tolist()


def tolist(a):
    return None if a is None else np.asarray(a, float).tolist()


def test(kind, r, q=None, option=None, cov_p=None, invcov=None, df_constraints=None):
    return {"kind": kind, "r": np.asarray(r, float), "q": q, "option": option, "cov_p": cov_p,
            "invcov": invcov, "df_constraints": df_constraints}


def run_tests(res, tests, ci_alphas=(0.05, 0.2)):
    """Run each test dict on `res` and record the call and everything statsmodels returns.

    `option` is use_t for kind "t" and use_f for kind "wald"; "f" has none.
    """
    out = []
    for t in tests:
        r, q = t["r"], t["q"]
        arg = r if q is None else (r, np.asarray(q, float))
        entry = {"kind": t["kind"], "r": r.tolist(), "q": q, "option": t["option"],
                 "cov_p": tolist(t["cov_p"]), "invcov": tolist(t["invcov"]),
                 "df_constraints": t["df_constraints"]}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if t["kind"] == "t":
                tt = res.t_test(arg, cov_p=t["cov_p"], use_t=t["option"])
                entry.update(
                    effect=ravel(tt.effect), sd=ravel(tt.sd), tvalue=ravel(tt.tvalue),
                    pvalue=ravel(tt.pvalue),
                    df_denom=float(tt.df_denom) if tt.distribution == "t" else None,
                    use_t=tt.distribution == "t",
                    conf_int={str(a): np.asarray(tt.conf_int(alpha=a)).reshape(-1, 2).tolist()
                              for a in ci_alphas},
                )
            elif t["kind"] == "f":
                w = res.f_test(arg, cov_p=t["cov_p"], invcov=t["invcov"])
                entry.update(statistic=float(np.squeeze(w.fvalue)), pvalue=float(w.pvalue),
                             df_num=float(w.df_num), df_denom=float(w.df_denom), dist="F")
            else:
                w = res.wald_test(arg, cov_p=t["cov_p"], invcov=t["invcov"], use_f=t["option"],
                                  df_constraints=t["df_constraints"], scalar=True)
                if w.distribution == "F":
                    entry.update(statistic=float(np.squeeze(w.fvalue)), pvalue=float(w.pvalue),
                                 df_num=float(w.df_num), df_denom=float(w.df_denom), dist="F")
                else:
                    entry.update(statistic=float(np.squeeze(w.statistic)), pvalue=float(w.pvalue),
                                 df_num=float(w.df_denom), df_denom=None, dist="chi2")
        out.append(entry)
    return out


def option_tests(res, alt_cov):
    """Restrictions on a model with at least four parameters, each with the new options.

    `alt_cov` is a covariance of the parameters other than the one of `res` (a robust one).
    """
    k = len(res.params)
    eye = np.eye(k)
    own = np.asarray(res.cov_params())
    r1 = eye[1:2]
    r2 = eye[1:3]
    r3 = np.array([[0.0, 1.0, -1.0] + [0.0] * (k - 3), [0.0, 0.0, 1.0, -2.0] + [0.0] * (k - 4)])

    def inv_of(r, cov):
        return np.linalg.pinv(r @ cov @ r.T)

    return [
        # cov_p: an alternative covariance and a rescaled one
        test("t", r1, cov_p=alt_cov),
        test("t", r2, q=[0.3, -0.2], cov_p=alt_cov),
        test("t", eye, cov_p=2.5 * own),
        test("t", r3, cov_p=alt_cov, option=True),
        test("t", r2, cov_p=alt_cov, option=False),
        test("f", r1, cov_p=alt_cov),
        test("f", r3, q=[0.1, 0.2], cov_p=alt_cov),
        test("f", eye[1:], cov_p=2.5 * own),
        test("wald", r2, cov_p=alt_cov),
        test("wald", r3, q=[0.1, 0.2], cov_p=alt_cov, option=True),
        test("wald", r3, cov_p=alt_cov, option=False),
        # invcov: the inverse covariance of the restrictions, and a made-up one
        test("f", r3, invcov=inv_of(r3, own)),
        test("f", r3, q=[0.1, 0.2], invcov=1.3 * inv_of(r3, alt_cov)),
        test("f", r1, invcov=np.array([[0.7]])),
        test("wald", r2, invcov=inv_of(r2, alt_cov)),
        test("wald", r3, invcov=np.array([[2.0, 0.5], [0.5, 1.0]]), option=True),
        test("wald", r3, invcov=np.array([[2.0, 0.5], [0.5, 1.0]]), option=False),
        # df_constraints replaces the number of restrictions
        test("wald", r2, df_constraints=5),
        test("wald", r2, df_constraints=1, option=True),
        test("wald", r2, cov_p=alt_cov, df_constraints=3, option=False),
        test("wald", r3, invcov=inv_of(r3, own), df_constraints=4, option=True),
        # a zero covariance of the restrictions: the statistic is 0, df_constraints decides df
        test("wald", r2, cov_p=0.0 * own, df_constraints=2, option=False),
        test("wald", r2, cov_p=0.0 * own, df_constraints=2, option=True),
        # a covariance that is not positive definite gives a negative statistic
        test("wald", r2, cov_p=-own, option=False),
    ]


def case(name, res, extra, alt_cov):
    return name, {
        **extra,
        "use_t": bool(res.use_t),
        "params": ravel(res.params),
        "tests": run_tests(res, option_tests(res, np.asarray(alt_cov))),
    }


def cases():
    rng = np.random.default_rng(43)
    n = 60
    X = rng.normal(size=(n, 3))
    Xs = sm.add_constant(X)
    y = 1.0 + X @ np.array([0.8, -0.5, 0.0]) + rng.normal(size=n) * (0.4 + np.abs(X[:, 0]))
    base = {"x": Xs.tolist(), "y": y.tolist()}

    ols = sm.OLS(y, Xs)
    hc1 = ols.fit(cov_type="HC1")
    yield case("hypopt_ols_nonrobust", ols.fit(), {**base, "model": "ols", "cov_type": "nonrobust"},
               hc1.cov_params())
    yield case("hypopt_ols_hc1", hc1, {**base, "model": "ols", "cov_type": "HC1"},
               ols.fit().cov_params())

    w = 1.0 / (0.4 + np.abs(X[:, 0])) ** 2
    wls = sm.WLS(y, Xs, weights=w)
    yield case("hypopt_wls_nonrobust", wls.fit(),
               {**base, "model": "wls", "weights": w.tolist(), "cov_type": "nonrobust"},
               wls.fit(cov_type="HC1").cov_params())

    prob = 1.0 / (1.0 + np.exp(-(0.2 + X @ np.array([0.9, -0.7, 0.0]))))
    binary = (rng.uniform(size=n) < prob).astype(float)
    counts = rng.poisson(np.exp(0.3 + X @ np.array([0.4, -0.3, 0.0]))).astype(float)
    for tag, resp, fam in [("binomial", binary, F.Binomial()), ("poisson", counts, F.Poisson())]:
        glm = sm.GLM(resp, Xs, family=fam)
        yield case(f"hypopt_glm_{tag}", glm.fit(),
                   {"model": "glm", "family": tag, "x": Xs.tolist(), "y": resp.tolist(),
                    "cov_type": "nonrobust"},
                   glm.fit(cov_type="HC0").cov_params())
