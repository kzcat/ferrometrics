"""patsy formulas: design matrix names and values, and OLS fits through the formula API."""
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf

from common import Skip, collect_fields, draw_n, run_sm

NUMERIC = ["x1", "x2", "np.log(x3)", "np.sqrt(x3)", "np.exp(z / 4)", "I(x1 ** 2)", "I(x1 * x2)", "center(x1)",
           "standardize(x2)", "scale(x1)", "I(x2 + 2 * x1)", "Q('wild col')", "k"]
CATEG = ["g", "h", "flag", "C(k)", "C(g)", "C(g, Sum)", "C(g, Treatment('mid'))", "C(g, Helmert)",
         "C(g, Poly)", "C(g, Diff)", "C(h, Sum)", "C(g, Treatment(reference='low'))", "C(g, Sum(omit='mid'))"]
INVALID = ["y ~ x1 +", "y ~ nosuchcolumn", "y ~ x1 + C(", "y ~ np.nosuchfunc(x1)", "~ x1", "y ~ x1 : : x2", "y ~ x1 ** ",
           "y ~ (x1", "y ~ C(g, NoSuchContrast)", "y ~ x1 | x2"]


def make_frame(rng, n):
    levels = ["low", "mid", "high", "top"][: int(rng.integers(2, 5))]
    df = pd.DataFrame({
        "x1": rng.normal(size=n) * 10.0 ** rng.uniform(-2, 2),
        "x2": rng.normal(size=n),
        "x3": rng.uniform(0.2, 6.0, size=n),
        "z": rng.normal(size=n),
        "k": rng.integers(1, 5, size=n),
        "g": rng.choice(levels, size=n),
        "h": rng.choice(["A", "B"], size=n),
        "flag": rng.random(n) < 0.4,
        "wild col": rng.normal(size=n),
    })
    df["y"] = 1 + 0.5 * df["x1"] - df["x2"] + rng.normal(size=n)
    for c in ("x1", "x2", "z", "wild col") if rng.random() < 0.3 else ():
        df.loc[rng.random(n) < 0.05, c] = np.nan
    if rng.random() < 0.2:
        df["g"] = df["g"].astype(object).where(rng.random(n) > 0.05, None)
    return df


def random_formula(rng):
    nt = int(rng.integers(1, 5))
    terms = []
    for _ in range(nt):
        r = rng.random()
        if r < 0.45:
            terms.append(str(rng.choice(NUMERIC)))
        elif r < 0.8:
            terms.append(str(rng.choice(CATEG)))
        else:
            a, b = str(rng.choice(NUMERIC + CATEG)), str(rng.choice(NUMERIC + CATEG))
            op = str(rng.choice([":", "*", "/"]))
            terms.append(f"{a}{op}{b}" if a != b else a)
    rhs = " + ".join(dict.fromkeys(terms))
    if rng.random() < 0.08 and nt >= 2:
        rhs = f"({' + '.join(dict.fromkeys(terms[:3]))}) ** 2"
    r = rng.random()
    if r < 0.12:
        rhs += " - 1"
    elif r < 0.2:
        rhs += " + 0"
    elif r < 0.25:
        rhs = "1 + " + rhs
    lhs = "y" if rng.random() < 0.9 else "np.log(x3)"
    if lhs in rhs:
        lhs = "y"  # the response must not be among the regressors (an exact fit has noise-level bse)
    return f"{lhs} ~ {rhs}"


def frame_json(df):
    cols = []
    for name in df.columns:
        s = df[name]
        if s.dtype == bool:
            cols.append({"name": name, "kind": "bool", "values": [bool(v) for v in s]})
        elif pd.api.types.is_integer_dtype(s.dtype):
            cols.append({"name": name, "kind": "int", "values": [int(v) for v in s]})
        elif pd.api.types.is_float_dtype(s.dtype):
            cols.append({"name": name, "kind": "float", "values": [float(v) for v in s]})
        else:
            cols.append({"name": name, "kind": "str", "values": [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in s]})
    return cols


def build(rng, index):
    n = int(draw_n(rng, 3, lo_extra=2, hi=300))
    df = make_frame(rng, n)
    invalid = rng.random() < 0.06
    formula = str(rng.choice(INVALID)) if invalid else random_formula(rng)
    fit = bool(rng.random() < 0.35) and not invalid
    inp = {"columns": frame_json(df), "formula": formula, "fit": fit}
    holder = {}

    def go():
        y, X = patsy.dmatrices(formula, df, return_type="dataframe", NA_action="drop")
        di = X.design_info
        holder["rows"] = [int(df.index.get_loc(i)) for i in X.index]
        out = {"y": y.to_numpy().ravel(), "x": X.to_numpy(), "rows": np.asarray(holder["rows"], float),
               "ncols": np.asarray(float(X.shape[1]))}
        holder["names"] = list(di.column_names)
        holder["y_name"] = list(y.design_info.column_names)[0]
        if fit:
            res = smf.ols(formula, df).fit()
            out["fit_params"] = np.asarray(res.params)
            out["fit_bse"] = np.asarray(res.bse)
            out["fit_rsquared"] = np.asarray(res.rsquared)
        return out

    expected, err = run_sm(go)
    meta = {"n": n, "gray": False}
    if expected is not None:
        expected["names_match"] = np.asarray(1.0)
        inp["names"] = holder["names"]
        inp["y_name"] = holder["y_name"]
        X = np.asarray(expected["x"])
        if "fit_rsquared" in expected and float(expected["fit_rsquared"]) > 1 - 1e-10:
            for k in ("fit_params", "fit_bse", "fit_rsquared"):
                expected.pop(k, None)  # (near-)exact fit: standard errors are rounding noise
        if X.size and np.linalg.matrix_rank(X) < X.shape[1]:
            meta["rank_deficient"] = True
            expected.pop("fit_params", None), expected.pop("fit_bse", None), expected.pop("fit_rsquared", None)
    return {"kind": "invalid" if invalid else "formula", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


def build_reuse(rng, index):
    """A design fitted on one random frame, applied to another (patsy.build_design_matrices).

    The second frame is drawn like the first, so it has other numeric moments, a different
    number of rows, often fewer (or more) levels of `g` and other values of `k`: an omitted level
    must keep its column, an unseen level is an error in patsy (and then Rust must not return
    non-finite numbers).
    """
    n = int(draw_n(rng, 3, lo_extra=2, hi=300))
    train = make_frame(rng, n)
    new = make_frame(rng, int(draw_n(rng, 1, lo_extra=2, hi=100)))
    formula = "~ " + random_formula(rng).split("~", 1)[1]
    inp = {"columns": frame_json(train), "new_columns": frame_json(new), "formula": formula}
    holder = {}

    def go():
        d = patsy.dmatrix(formula, train, return_type="dataframe", NA_action="drop")
        r = patsy.build_design_matrices([d.design_info], new, return_type="dataframe", NA_action="drop")[0]
        holder["names"] = list(r.design_info.column_names)
        return {"x": r.to_numpy(), "rows": np.asarray([int(new.index.get_loc(i)) for i in r.index], float),
                "ncols": np.asarray(float(r.shape[1]))}

    expected, err = run_sm(go)
    meta = {"n": n, "gray": False}
    if expected is not None:
        expected["names_match"] = np.asarray(1.0)
        inp["names"] = holder["names"]
    return {"kind": "formula_reuse", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


# Corrections whose corrected p-values are continuous in the raw ones. The two-stage methods
# and fdr_gbs count rejections at `alpha`, so a p-value at rounding distance from a threshold
# can move them by a step; the parity fixture covers them on fixed data.
PAIRWISE_METHODS = ["bonferroni", "sidak", "hs", "holm", "sh", "hommel", "fdr_bh", "fdr_by"]


def build_terms(rng, index):
    """wald_test_terms and t_test_pairwise of an OLS fit through a random formula.

    The term names and their column slices (`design_info.term_name_slices`) are compared
    exactly on every formula patsy accepts; the tests themselves when the design has full
    rank and the fit is not exact (otherwise standard errors are rounding noise, as in
    `build`). The pairwise term is a random categorical main effect of the formula.
    """
    n = int(draw_n(rng, 3, lo_extra=2, hi=300))
    df = make_frame(rng, n)
    formula = random_formula(rng)
    skip_single = bool(rng.random() < 0.3)
    combine = [str(rng.choice(["g", "x", "C(", "k", "h", ":"]))] if rng.random() < 0.4 else []
    method = str(rng.choice(PAIRWISE_METHODS))
    inp = {"columns": frame_json(df), "formula": formula, "skip_single": skip_single,
           "combine_terms": combine, "method": method}
    holder = {}

    def go():
        model = smf.ols(formula, df)
        di = model.data.design_info
        holder["term_names"] = list(di.term_names)
        cat_terms = [t.name() for t in di.terms if len(t.factors) == 1
                     and di.factor_infos[t.factors[0]].type == "categorical"]
        holder["pair_term"] = str(rng.choice(cat_terms)) if cat_terms else None
        out = {"term_slices": np.asarray([[s.start, s.stop] for s in di.term_name_slices.values()],
                                         float).ravel()}
        X = model.exog
        if X.shape[0] <= X.shape[1] + 1 or np.linalg.matrix_rank(X) < X.shape[1]:
            return out
        res = model.fit()
        if res.rsquared > 1 - 1e-10:
            return out
        wt = res.wald_test_terms(skip_single=skip_single, combine_terms=combine or None,
                                 scalar=True).table
        holder["wald_names"] = [str(i) for i in wt.index]
        out["wald_statistic"] = wt["statistic"].to_numpy(float)
        out["wald_pvalue"] = wt["pvalue"].to_numpy(float)
        out["wald_df_constraint"] = wt["df_constraint"].to_numpy(float)
        out["cond"] = np.asarray(np.linalg.cond(X))
        if holder["pair_term"] is not None:
            f = res.t_test_pairwise(holder["pair_term"], method=method).result_frame
            out["pair_coef"] = f["coef"].to_numpy(float)
            out["pair_std_err"] = f["std err"].to_numpy(float)
            out["pair_pvalue"] = f["P>|t|"].to_numpy(float)
            out["pair_pvalue_corrected"] = f[f"pvalue-{method}"].to_numpy(float)
        return out

    expected, err = run_sm(go)
    meta = {"n": n, "gray": False}
    if expected is not None:
        expected["names_match"] = np.asarray(1.0)
        inp["term_names"] = holder["term_names"]
        inp["pair_term"] = holder["pair_term"]
        inp["wald_names"] = holder.get("wald_names")
        cond = expected.pop("cond", None)
        if cond is not None:
            inp["cond"] = float(cond)
    return {"kind": "formula_terms", "input": inp, "expected": expected, "sm_error": err, "meta": meta}


MODELS = {"formula": build, "formula_reuse": build_reuse, "formula_terms": build_terms}
