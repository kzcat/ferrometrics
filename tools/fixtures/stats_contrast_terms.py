"""wald_test_terms and t_test_pairwise of statsmodels' LikelihoodModelResults.

`res.wald_test_terms(skip_single, extra_constraints, combine_terms, scalar=True)` and
`res.t_test_pairwise(term_name, method, alpha, factor_labels)` (statsmodels 0.14.6,
statsmodels/base/model.py and statsmodels/stats/contrast.py) on formula models: OLS (plain
and HC1, so both the F and the chi-squared table), Logit, Probit and a Poisson GLM, with
categorical terms of three and four levels, Treatment, Treatment('r'), Sum, Helmert and Poly
codings, an integer-valued factor, a model without intercept, numeric-by-categorical and
categorical-by-categorical interactions; and an array-API OLS, where statsmodels falls back
to one test per parameter name. Every `multipletests` method is run for t_test_pairwise,
one at a time and all together. Inputs that statsmodels rejects are recorded as errors.

Writes: stats_contrast_terms.json. See tools/gen_fixtures.py.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from fixtures.formula_design import frame_json

METHODS = [
    "bonferroni",
    "sidak",
    "holm-sidak",
    "holm",
    "simes-hochberg",
    "hommel",
    "fdr_bh",
    "fdr_by",
    "fdr_tsbh",
    "fdr_tsbky",
    "fdr_gbs",
]


def data():
    rng = np.random.default_rng(20261225)
    n = 90
    df = pd.DataFrame(
        {
            "g3": rng.choice(np.array(["a", "b", "c"], dtype=object), n),
            "g4": rng.choice(np.array(["p", "q", "r", "s"], dtype=object), n),
            "k": rng.integers(1, 4, size=n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    eff3 = df["g3"].map({"a": 0.0, "b": 0.9, "c": 0.4}).to_numpy()
    eff4 = df["g4"].map({"p": 0.0, "q": -0.5, "r": 0.3, "s": 0.6}).to_numpy()
    df["y"] = 1.0 + eff3 + eff4 + 0.8 * df["x"] + rng.normal(size=n)
    eta = -0.2 + 0.8 * eff3 + eff4 + 0.9 * df["x"]
    df["yb"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    df["yc"] = rng.poisson(np.exp(0.3 + 0.5 * eff3 + 0.4 * eff4 + 0.3 * df["x"])).astype(float)
    return df


def fit(kind, formula, df, cov_type):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "ols":
            m = smf.ols(formula, df)
            return m.fit() if cov_type is None else m.fit(cov_type=cov_type)
        if kind == "logit":
            return smf.logit(formula, df).fit(disp=0)
        if kind == "probit":
            return smf.probit(formula, df).fit(disp=0)
        if kind == "poisson":
            return smf.glm(formula, df, family=sm.families.Poisson()).fit()
    raise ValueError(kind)


def wald_case(res, skip_single=False, combine_terms=None, extra=None):
    case = {
        "skip_single": skip_single,
        "combine_terms": combine_terms or [],
        "extra_constraints": [[name, r.tolist()] for name, r in (extra or [])],
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wt = res.wald_test_terms(
                skip_single=skip_single,
                combine_terms=combine_terms,
                extra_constraints=extra,
                scalar=True,
            )
    except Exception as e:  # noqa: BLE001 - the error itself is the reference
        case["error"] = f"{type(e).__name__}: {e}"
        return case
    t = wt.table
    case["distribution"] = wt.distribution
    case["names"] = [str(i) for i in t.index]
    case["statistic"] = t["statistic"].astype(float).tolist()
    case["pvalue"] = t["pvalue"].astype(float).tolist()
    case["df_constraint"] = [int(v) for v in t["df_constraint"]]
    case["df_denom"] = t["df_denom"].astype(float).tolist() if "df_denom" in t else None
    return case


def pairwise_case(res, term, method="hs", alpha=0.05, factor_labels=None):
    methods = method if isinstance(method, list) else [method]
    case = {"term": term, "method": methods, "alpha": alpha, "factor_labels": factor_labels}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pw = res.t_test_pairwise(term, method=method, alpha=alpha, factor_labels=factor_labels)
    except Exception as e:  # noqa: BLE001
        case["error"] = f"{type(e).__name__}: {e}"
        return case
    f = pw.result_frame
    stat = "t" if "t" in f.columns else "z"
    case["use_t"] = stat == "t"
    case["names"] = [str(i) for i in f.index]
    case["coef"] = f["coef"].tolist()
    case["std_err"] = f["std err"].tolist()
    case["tvalue"] = f[stat].tolist()
    case["pvalue"] = f[f"P>|{stat}|"].tolist()
    case["conf_int_low"] = f["Conf. Int. Low"].tolist()
    case["conf_int_upp"] = f["Conf. Int. Upp."].tolist()
    case["pvalue_corrected"] = [f[f"pvalue-{m}"].tolist() for m in methods]
    case["reject"] = [[bool(v) for v in f[f"reject-{m}"]] for m in methods]
    case["contrasts"] = np.asarray(pw.contrasts).tolist()
    case["term_encoding_matrix"] = np.asarray(pw.term_encoding_matrix).tolist()
    return case


MODELS = [
    # (name, kind, formula, cov_type, combine_terms lists, pairwise terms, other terms)
    ("ols_main", "ols", "y ~ C(g3) + C(g4) + x", None,
     [["g3"], ["C(g4)", "x"], ["g"], ["x", "x"]], ["C(g3)", "C(g4)"]),
    ("ols_interaction", "ols", "y ~ C(g3) * x + C(g4)", None,
     [["g3"], ["x"]], ["C(g3)", "C(g4)"]),
    ("ols_cat_interaction", "ols", "y ~ C(g3) + C(g4) + C(g3):C(g4)", None,
     [["C(g3)"], ["C(g4)"]], ["C(g3)", "C(g4)"]),
    ("ols_cat_only_interaction", "ols", "y ~ C(g4):C(g3)", None, [["g"]], []),
    ("ols_no_intercept", "ols", "y ~ 0 + C(g3) + C(g4) + x", None, [["C"]], ["C(g3)", "C(g4)"]),
    ("ols_codings", "ols", "y ~ C(g3, Sum) + C(g4, Treatment('r')) + z", None,
     [["Sum"], ["Treatment"]], ["C(g3, Sum)", "C(g4, Treatment('r'))"]),
    ("ols_helmert_poly", "ols", "y ~ C(g4, Helmert) + C(g3, Poly) + x", None,
     [["C("]], ["C(g4, Helmert)", "C(g3, Poly)"]),
    ("ols_numeric_first", "ols", "y ~ x:C(g3) + z + C(g4)", None, [["x"], ["z"]], ["C(g4)"]),
    ("ols_int_levels", "ols", "y ~ C(k) + g4 + x", None, [["k"]], ["C(k)", "g4"]),
    ("ols_hc1", "ols", "y ~ C(g3) + C(g4) + x", "HC1", [["g"]], ["C(g3)", "C(g4)"]),
    ("logit_main", "logit", "yb ~ C(g3) + C(g4) + x", None,
     [["g3"], ["C(g4)", "x"], ["g"]], ["C(g3)", "C(g4)"]),
    ("logit_interaction", "logit", "yb ~ C(g3) * x + C(g4, Sum)", None,
     [["g3"], ["x"]], ["C(g3)", "C(g4, Sum)"]),
    ("probit_main", "probit", "yb ~ C(g4) + x", None, [["g4"]], ["C(g4)"]),
    ("poisson_main", "poisson", "yc ~ C(g3) + C(g4) + x", None, [["g"]], ["C(g3)", "C(g4)"]),
]


def model_case(df, name, kind, formula, cov_type, combines, pair_terms):
    res = fit(kind, formula, df, cov_type)
    di = res.model.data.design_info
    k = len(res.params)
    r_extra = np.zeros((2, k))
    r_extra[0, 1] = 1.0
    r_extra[1, k - 1] = 1.0
    r_extra[1, 0] = -0.5
    wald = [wald_case(res), wald_case(res, skip_single=True)]
    for c in combines:
        wald.append(wald_case(res, combine_terms=c))
        wald.append(wald_case(res, skip_single=True, combine_terms=c))
    wald.append(wald_case(res, combine_terms=combines[0], extra=[("extra", r_extra)]))
    wald.append(wald_case(res, combine_terms=["no such term"]))
    wald.append(wald_case(res, extra=[("bad width", np.eye(k + 1))]))
    pairs = []
    for term in pair_terms:
        for m in METHODS:
            pairs.append(pairwise_case(res, term, method=m))
        pairs.append(pairwise_case(res, term, method=list(METHODS), alpha=0.1))
        pairs.append(pairwise_case(res, term, method=["hs", "fdr_bh"], alpha=0.2))
        n_levels = len(di.factor_infos[di.terms[di.term_names.index(term)].factors[0]].categories)
        labels = [f"L{i}" for i in range(n_levels)]
        pairs.append(pairwise_case(res, term, factor_labels=labels))
        pairs.append(pairwise_case(res, term, factor_labels=labels[:-1]))
    # Errors: a name that is not a term, a numeric term, an interaction, the intercept.
    for term in ["C(nothere)", "x", "z", "C(g3):x", "x:C(g3)", "C(g3):C(g4)", "C(g4):C(g3)",
                 "Intercept"]:
        if term in di.term_names or term == "C(nothere)":
            pairs.append(pairwise_case(res, term))
    return {
        "name": name,
        "kind": kind,
        "formula": formula,
        "cov_type": cov_type,
        "exog_names": list(res.model.exog_names),
        "params": np.asarray(res.params).tolist(),
        "term_names": list(di.term_names),
        "term_slices": [[s.start, s.stop] for s in di.term_name_slices.values()],
        "wald": wald,
        "pairwise": pairs,
    }


def array_case(df):
    """sm.OLS without a formula: one test per parameter, named by exog_names."""
    x = sm.add_constant(df[["x", "z"]].to_numpy())
    y = df["y"].to_numpy()
    res = sm.OLS(y, x).fit()
    k = len(res.params)
    r_extra = np.zeros((1, k))
    r_extra[0, 1] = 1.0
    r_extra[0, 2] = -1.0
    wald = [
        wald_case(res),
        wald_case(res, skip_single=True),
        wald_case(res, combine_terms=["x"]),
        wald_case(res, skip_single=True, combine_terms=["x", "const"]),
        wald_case(res, skip_single=True, extra=[("x1 = x2", r_extra)]),
        wald_case(res, combine_terms=["C(g)"]),
    ]
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "exog_names": list(res.model.exog_names),
        "wald": wald,
        "pairwise": [pairwise_case(res, "x1")],
    }


def cases():
    df = data()
    models = [model_case(df, *m) for m in MODELS]
    yield "stats_contrast_terms", {
        "data": frame_json(df),
        "methods": METHODS,
        "models": models,
        "array": array_case(df),
    }
