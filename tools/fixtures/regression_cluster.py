"""Cluster-robust covariance, `cov_type="cluster"` of OLS, WLS and GLS (issue #138).

One-way clustering (`sw.cov_cluster`) and two-way clustering (`sw.cov_cluster_2groups`) with
every combination of `use_correction` and `df_correction`, through both entry points:
`res.get_robustcov_results("cluster", groups=...)` on a plain fit (`use_t` inherited, True) and
`model.fit(cov_type="cluster", cov_kwds={...})` (`use_t` False). Each record holds `bse`,
`tvalues`, `pvalues`, `cov_params`, the 95% and 90% `conf_int`, `fvalue` / `f_pvalue` (read in
that order: `f_pvalue` read first is a different number in statsmodels), `df_resid_inference`
(null when the results have none), and the `f_test`, `wald_test` and `t_test` of the identity
restriction matrix and `wald_test_terms`. A JSON null stands for NaN.

The last case, `cluster_errors`, records what statsmodels does for the degenerate inputs that
ferrometrics rejects with `Err`.
"""
import warnings

import numpy as np
import statsmodels.api as sm


def nan_to_none(v):
    v = float(v)
    return None if np.isnan(v) else v


def nan_list(a):
    return [nan_to_none(v) for v in np.asarray(a, float).ravel()]


def record(res):
    k = len(res.params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fvalue = nan_to_none(res.fvalue)  # before f_pvalue, see the module docstring
        f_pvalue = nan_to_none(res.f_pvalue)
        lo, hi = np.asarray(res.conf_int(0.05)).T
        lo10, hi10 = np.asarray(res.conf_int(0.10)).T
        eye = np.eye(k)
        ft = res.f_test(eye)
        wt = res.wald_test(eye, scalar=True)
        tt = res.t_test(eye)
        row = np.zeros((1, k))
        row[0, -1] = 1.0
        ft1 = res.f_test(row)
        terms = res.wald_test_terms(scalar=True).table
        return {
            "use_t": bool(res.use_t),
            "df_resid": float(res.df_resid),
            "df_resid_inference": (
                float(res.df_resid_inference) if hasattr(res, "df_resid_inference") else None
            ),
            "params": nan_list(res.params),
            "bse": nan_list(res.bse),
            "tvalues": nan_list(res.tvalues),
            "pvalues": nan_list(res.pvalues),
            "cov_params": [nan_list(r) for r in np.asarray(res.cov_params())],
            "conf_int_lower": nan_list(lo),
            "conf_int_upper": nan_list(hi),
            "conf_int10_lower": nan_list(lo10),
            "conf_int10_upper": nan_list(hi10),
            "fvalue": fvalue,
            "f_pvalue": f_pvalue,
            "f_test_all": {
                "statistic": nan_to_none(ft.fvalue),
                "pvalue": nan_to_none(ft.pvalue),
                "df_num": float(ft.df_num),
                "df_denom": float(ft.df_denom),
            },
            "f_test_last": {
                "statistic": nan_to_none(ft1.fvalue),
                "pvalue": nan_to_none(ft1.pvalue),
                "df_num": float(ft1.df_num),
                "df_denom": float(ft1.df_denom),
            },
            # For the chi-squared distribution statsmodels keeps the restrictions in df_denom.
            "wald_all": {
                "statistic": nan_to_none(wt.statistic),
                "pvalue": nan_to_none(wt.pvalue),
                "df_num": float(wt.df_num if wt.distribution == "F" else wt.df_denom),
                "df_denom": float(wt.df_denom) if wt.distribution == "F" else None,
                "distribution": "F" if wt.distribution == "F" else "chi2",
            },
            # One test per parameter (an array design has no formula terms); the F
            # distribution has a df_denom column, the chi-squared one has none.
            "wald_terms": {
                "statistic": nan_list(terms["statistic"]),
                "pvalue": nan_list(terms["pvalue"]),
                "df_constraint": [int(v) for v in terms["df_constraint"]],
                "df_denom": (nan_list(terms["df_denom"]) if "df_denom" in terms else None),
            },
            "t_test_all": {
                "sd": nan_list(tt.sd),
                "tvalue": nan_list(tt.tvalue),
                "pvalue": nan_list(tt.pvalue),
                # ContrastResults keeps df_denom only for the t distribution.
                "df_denom": float(tt.df_denom) if res.use_t else None,
            },
        }


def variants(make, groups):
    """All the records of one model and one clustering."""
    plain = make().fit()
    out = {}
    for uc in (True, False):
        for dc in (True, False):
            kw = {"use_correction": uc, "df_correction": dc}
            key = f"uc{int(uc)}_dc{int(dc)}"
            out[f"grc_{key}"] = record(plain.get_robustcov_results("cluster", groups=groups, **kw))
            out[f"fit_{key}"] = record(make().fit(cov_type="cluster", cov_kwds={"groups": groups, **kw}))
    kw = {"groups": groups}
    out["grc_use_t_false"] = record(plain.get_robustcov_results("cluster", use_t=False, **kw))
    out["fit_use_t_true"] = record(make().fit(cov_type="cluster", cov_kwds=kw, use_t=True))
    # A result derived from a cluster result has no df_resid_inference of its own.
    out["chain_hc1_from_grc"] = record(
        plain.get_robustcov_results("cluster", **kw).get_robustcov_results("HC1"))
    out["chain_hc1_from_fit"] = record(
        make().fit(cov_type="cluster", cov_kwds=kw, use_t=True).get_robustcov_results("HC1"))
    return out


def case(model, make, y, X, groups, extra=None):
    groups = np.asarray(groups)
    return {
        "model": model,
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "groups": groups.tolist(),
        **(extra or {}),
        "variants": variants(make, groups),
    }


def data(seed, n, k=2, hetero=True):
    rng = np.random.default_rng(seed)
    X = sm.add_constant(rng.normal(size=(n, k)))
    scale = (0.4 + np.abs(X[:, 1])) if hetero else 1.0
    y = X @ np.linspace(1.0, -0.5, k + 1) + rng.normal(size=n) * scale
    return rng, y, X


def ols_case(y, X, groups):
    return case("ols", lambda: sm.OLS(y, X), y, X, groups)


def cases():
    # Balanced clusters: 8 clusters of 5.
    rng, y, X = data(138, 40)
    yield "cluster_ols_balanced", ols_case(y, X, np.repeat(np.arange(8), 5))

    # Unbalanced clusters with labels that are neither consecutive nor sorted, and an
    # error component shared by the members of a cluster.
    n = 53
    rng, y, X = data(139, n)
    sizes = [1, 2, 3, 5, 6, 8, 13, 15]
    labels = np.array([40, 7, 1000, 3, 12, 99, 5, 21])
    groups = np.repeat(labels, sizes)
    perm = rng.permutation(n)
    y = y + np.repeat(rng.normal(size=len(sizes)), sizes) * 1.5
    yield "cluster_ols_unbalanced", ols_case(y[perm], X[perm], groups[perm])

    # Every cluster has one observation: the estimator is HC0 with a correction.
    rng, y, X = data(140, 25)
    yield "cluster_ols_singletons", ols_case(y, X, np.arange(25))

    # Singletons and a few large clusters.
    rng, y, X = data(141, 30, k=3)
    groups = np.concatenate([np.arange(10), np.repeat([10, 11, 12], [6, 6, 8])])
    yield "cluster_ols_mixed_sizes", ols_case(y, X, groups)

    # The smallest usable number of clusters: 2, so df_resid_inference is 1.
    rng, y, X = data(142, 20)
    yield "cluster_ols_two_clusters", ols_case(y, X, np.repeat([0, 1], [8, 12]))

    # Three slopes and nine clusters.
    rng, y, X = data(143, 63, k=3)
    yield "cluster_ols_three_slopes", ols_case(y, X, np.repeat(np.arange(9), 7))

    # WLS (the scores use the whitened design and residuals) and GLS.
    rng, y, X = data(144, 45)
    w = rng.uniform(0.4, 2.5, size=45)
    g = np.repeat(np.arange(9), 5)
    yield "cluster_wls_balanced", case(
        "wls", lambda: sm.WLS(y, X, weights=w), y, X, g, {"weights": w.tolist()})
    g = np.repeat(np.arange(7), [3, 4, 5, 6, 7, 9, 11])
    yield "cluster_wls_unbalanced", case(
        "wls", lambda: sm.WLS(y, X, weights=w), y, X, g, {"weights": w.tolist()})
    idx = np.arange(45)
    sigma = 0.6 ** np.abs(np.subtract.outer(idx, idx))
    yield "cluster_gls_unbalanced", case(
        "gls", lambda: sm.GLS(y, X, sigma=sigma), y, X, g, {"sigma": sigma.tolist()})

    # No constant column: k_constant is 0, the F test is of all the parameters.
    rng, y, X = data(145, 36)
    Xn = X[:, 1:]
    yield "cluster_ols_no_constant", ols_case(y, Xn, np.repeat(np.arange(6), 6))

    # A full set of dummies: the constant is implicit, so the robust F test is NaN.
    rng = np.random.default_rng(146)
    d = np.repeat(np.arange(3), 12)
    Xd = np.column_stack([(d == j).astype(float) for j in range(3)] + [rng.normal(size=36)])
    yd = Xd @ np.array([1.0, 2.0, 0.5, 0.8]) + rng.normal(size=36)
    yield "cluster_ols_implicit_constant", ols_case(yd, Xd, np.repeat(np.arange(9), 4))

    # A constant-only model: no slope, so the F test is NaN.
    rng, y, X = data(147, 24)
    yield "cluster_ols_constant_only", ols_case(y, X[:, :1], np.repeat(np.arange(6), 4))

    # A rank-deficient design (a duplicated column): statsmodels uses the pseudo-inverse.
    rng, y, X = data(148, 30)
    Xr = np.column_stack([X, X[:, 1]])
    yield "cluster_ols_rank_deficient", ols_case(y, Xr, np.repeat(np.arange(6), 5))

    # Two-way clustering.
    yield from two_way_cases()

    yield "cluster_errors", cluster_errors()


def two_way_variants(make, g0, g1):
    plain = make().fit()
    groups = np.column_stack([g0, g1])
    out = {}
    for uc in (True, False):
        for dc in (True, False):
            kw = {"use_correction": uc, "df_correction": dc}
            key = f"uc{int(uc)}_dc{int(dc)}"
            out[f"grc_{key}"] = record(plain.get_robustcov_results("cluster", groups=groups, **kw))
            out[f"fit_{key}"] = record(make().fit(cov_type="cluster", cov_kwds={"groups": groups, **kw}))
    out["fit_use_t_true"] = record(make().fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True))
    out["chain_hc1_from_grc"] = record(
        plain.get_robustcov_results("cluster", groups=groups).get_robustcov_results("HC1"))
    return out


def two_way_case(model, make, y, X, g0, g1, extra=None):
    return {
        "model": model,
        "y": np.asarray(y, float).tolist(),
        "x": np.asarray(X, float).tolist(),
        "groups0": np.asarray(g0).tolist(),
        "groups1": np.asarray(g1).tolist(),
        **(extra or {}),
        "variants": two_way_variants(make, np.asarray(g0), np.asarray(g1)),
    }


def two_way_cases():
    # A firm x year panel: 6 firms, 5 years.
    rng = np.random.default_rng(150)
    firm = np.repeat(np.arange(6), 5)
    year = np.tile(np.arange(5), 6)
    X = sm.add_constant(rng.normal(size=(30, 2)))
    y = (X @ np.array([1.0, 0.7, -0.4]) + np.repeat(rng.normal(size=6), 5)
         + np.tile(rng.normal(size=5), 6) + rng.normal(size=30))
    yield "cluster2_ols_panel", two_way_case("ols", lambda: sm.OLS(y, X), y, X, firm, year)

    # Unbalanced, not a full grid, labels out of order.
    rng = np.random.default_rng(151)
    n = 48
    g0 = rng.integers(0, 6, n) * 10 + 3
    g1 = rng.integers(0, 4, n) * 7 + 2
    X = sm.add_constant(rng.normal(size=(n, 2)))
    y = X @ np.array([0.5, 1.0, -1.0]) + rng.normal(size=n) * (0.5 + np.abs(X[:, 1]))
    yield "cluster2_ols_unbalanced", two_way_case("ols", lambda: sm.OLS(y, X), y, X, g0, g1)

    w = rng.uniform(0.5, 2.0, size=n)
    yield "cluster2_wls_unbalanced", two_way_case(
        "wls", lambda: sm.WLS(y, X, weights=w), y, X, g0, g1, {"weights": w.tolist()})

    # Two-way covariance is cov0 + cov1 - cov01, which need not be positive definite:
    # seed 3 of a small search gives a negative variance, so statsmodels returns NaN bse.
    rng = np.random.default_rng(3)
    n = 14
    X = sm.add_constant(rng.normal(size=(n, 2)))
    y = X @ [1, .5, -.5] + rng.normal(size=n)
    g0 = rng.integers(0, 3, n)
    g1 = rng.integers(0, 3, n)
    yield "cluster2_ols_negative_variance", two_way_case(
        "ols", lambda: sm.OLS(y, X), y, X, g0, g1)


def outcome(f):
    """The exception of `f()` as text, or what it returned."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = f()
        except Exception as e:  # noqa: BLE001 - the type is the record
            return {"raises": type(e).__name__}
        return {"raises": None, "bse": nan_list(res.bse),
                "df_resid_inference": (float(res.df_resid_inference)
                                       if hasattr(res, "df_resid_inference") else None)}


def cluster_errors():
    rng, y, X = data(160, 12)
    one = np.zeros(12, dtype=int)
    six = np.repeat(np.arange(6), 2)
    plain = sm.OLS(y, X).fit()

    def grc(groups, **kw):
        return lambda: plain.get_robustcov_results("cluster", groups=groups, **kw)

    # n == number of columns, rank-deficient so the fit itself is valid.
    Xs = np.column_stack([np.ones(3), np.ones(3), np.arange(3.0)])
    ys = np.arange(3.0) + 0.1 * np.array([1.0, -1.0, 2.0])
    small = sm.OLS(ys, Xs).fit()
    return {
        "y": y.tolist(),
        "x": X.tolist(),
        "groups_single": one.tolist(),
        "groups_six": six.tolist(),
        "y_small": ys.tolist(),
        "x_small": Xs.tolist(),
        "single_cluster_correction": outcome(grc(one)),
        "single_cluster_no_correction": outcome(grc(one, use_correction=False)),
        "single_cluster_no_correction_no_df": outcome(
            grc(one, use_correction=False, df_correction=False)),
        "short_groups": outcome(grc(six[:-1])),
        "long_groups": outcome(grc(np.append(six, 0))),
        "missing_groups": outcome(lambda: plain.get_robustcov_results("cluster")),
        "nobs_equals_columns": outcome(
            lambda: small.get_robustcov_results("cluster", groups=np.array([0, 1, 2]))),
        "nobs_equals_columns_no_correction": outcome(
            lambda: small.get_robustcov_results(
                "cluster", groups=np.array([0, 1, 2]), use_correction=False)),
        "negative_int64_labels": outcome(grc(six - 3)),
        "negative_int32_labels": outcome(grc((six - 3).astype(np.int32))),
    }
