"""Reusing a fitted formula design on new observations. See tools/gen_fixtures.py.

Reference values come from `patsy.dmatrix(formula, train)` followed by
`patsy.build_design_matrices([design.design_info], new)` (patsy 1.0.3): the column names,
their order, the values and the rows kept, or the error patsy raises. Every formula is
applied to the same set of new batches:

* the training data itself (must equal the matrix of `dmatrix`),
* a batch with all levels but other numeric moments (shifted and rescaled),
* a batch that omits training levels (a single level of g, h, k, f; a pandas Categorical
  column keeps its categories, as patsy requires),
* a single row, the training rows in reverse order,
* a batch with missing values (NaN, None),
* a batch with an unseen level in g, h, k or f, which patsy rejects wherever the factor
  is coded from that column,
* a batch whose pandas Categorical column has other categories (an error for the bare
  column, none for `C(ordc)`).

Each suite lists the training data, the new batches once, and per formula the matrix of
the fitted data and the result for every batch. Writes: formula_design_reuse.json.
"""
import numpy as np
import pandas as pd
import patsy

from fixtures.formula_design import frame_json, synthetic, with_missing

FORMULAS = [
    # The four cases of the issue, alone and together.
    "C(g)",
    "center(x1)",
    "standardize(x1)",
    "C(g) + center(x1)",
    "C(g) + standardize(x1) + x2",
    "C(g):center(x1)",
    "C(g) * center(x1)",
    "C(g):C(h)",
    "g * h",
    "center(x1):standardize(x2)",
    "standardize(x1):g - 1",
    # Options of the stateful transforms.
    "standardize(x1, ddof=1)",
    "standardize(x1, center=False)",
    "standardize(x1, rescale=False)",
    "scale(x1) + g",
    "center(x1) + center(x1 + x2)",
    # Contrasts, reference and level order of the fitted data.
    "C(g, Sum) + C(h, Poly)",
    "C(g, Treatment('mid')) + x1",
    "C(g, levels=['mid', 'low', 'high'])",
    "C(g, Helmert):h",
    "0 + g",
    "g:h - 1",
    "g + g:h",
    # Stateless functions are evaluated on the new data.
    "np.log(xp) + center(x1)",
    "center(np.log(xp))",
    "I(center(x1) ** 2)",
    "standardize(center(x1))",
    "np.log(xp):g",
    # Integer, float, boolean and ordered-categorical columns.
    "C(k)",
    "C(k):x1",
    "C(f) + center(x1)",
    "flag + x1",
    "flag:g",
    "ordc + x1",
    "C(ordc):h",
    "x1 + 0",
    "1",
    "~ center(x1) + g",
]

# The training data has a missing value in x1 and g, and a level that only occurs in a
# row dropped for another column: patsy still counts it as a level of g.
MISSING_FORMULAS = [
    "g + center(x2)",
    "C(g) + standardize(x2)",
    "g + center(x1)",
    "g * h + x2",
]


def new_batches(train):
    """New batches for `train`: (name, data frame) pairs; the batches share the dtypes."""
    n = len(train)
    cats = train["ordc"].cat.categories
    rng = np.random.default_rng(90)

    def make(g, h, k, f, flag, ordc, x1, x2, x3, xp, cat_categories=None):
        return pd.DataFrame(
            {
                "x1": np.asarray(x1, dtype=float),
                "x2": np.asarray(x2, dtype=float),
                "x3": np.asarray(x3, dtype=float),
                "xp": np.asarray(xp, dtype=float),
                "g": pd.Series(g, dtype=object),
                "h": pd.Series(h, dtype=object),
                "k": np.asarray(k, dtype=np.int64),
                "f": np.asarray(f, dtype=float),
                "flag": np.asarray(flag, dtype=bool),
                "ordc": pd.Categorical(ordc, categories=cat_categories if cat_categories is not None else cats, ordered=True),
            }
        )

    m = 9
    full = dict(
        g=["low", "mid", "high", "mid", "low", "high", "high", "low", "mid"],
        h=["A", "B", "A", "A", "B", "B", "A", "B", "A"],
        k=[1, 2, 3, 3, 2, 1, 1, 2, 3],
        f=[0.5, 1.0, 1.5, 1.5, 1.0, 0.5, 0.5, 1.0, 1.5],
        flag=[True, False, True, False, False, True, False, True, True],
        ordc=["small", "medium", "large", "large", "small", "medium", "small", "large", "medium"],
    )
    # Other numeric moments than the training data: another mean and another spread.
    shifted = dict(
        x1=rng.normal(loc=4.0, scale=3.0, size=m),
        x2=rng.normal(loc=-2.0, scale=0.2, size=m),
        x3=rng.uniform(10.0, 20.0, size=m),
        xp=rng.uniform(5.0, 9.0, size=m),
    )
    plain = dict(
        x1=rng.normal(size=m),
        x2=rng.normal(size=m),
        x3=rng.uniform(1.0, 5.0, size=m),
        xp=rng.uniform(0.5, 4.0, size=m),
    )

    batches = [
        ("train_again", train),
        ("other_moments", make(**full, **shifted)),
        ("reversed", train.iloc[::-1].reset_index(drop=True)),
        ("single_row", make(["mid"], ["B"], [2], [1.0], [True], ["medium"], [20.0], [0.3], [2.0], [1.7])),
    ]
    # Omit levels: every categorical column takes a single value (the pandas Categorical
    # keeps all its categories).
    one = dict(
        g=["mid"] * m, h=["B"] * m, k=[2] * m, f=[1.0] * m,
        flag=[True] * m, ordc=["medium"] * m,
    )
    batches.append(("omits_levels", make(**one, **plain)))
    batches.append(("omits_levels_shifted", make(**one, **shifted)))
    two = dict(full, g=["low", "high"] * 4 + ["high"], k=[1, 3] * 4 + [3])
    batches.append(("omits_one_level", make(**two, **plain)))
    # Missing values.
    miss = make(**full, **shifted)
    miss.loc[1, "x1"] = np.nan
    miss.loc[4, "g"] = None
    miss.loc[6, "xp"] = np.nan
    miss.loc[7, "h"] = None
    batches.append(("missing_values", miss))
    # Unseen levels.
    for col, bad in [("g", "zzz"), ("h", "Q"), ("k", 99), ("f", 7.5)]:
        d = make(**full, **plain)
        d[col] = d[col].astype(object)
        d.loc[3, col] = bad
        if col == "k":
            d["k"] = d["k"].astype(np.int64)
        if col == "f":
            d["f"] = d["f"].astype(float)
        batches.append((f"unseen_{col}", d))
    # An ordered Categorical with other categories: an error for `ordc`, none for C(ordc).
    batches.append(
        ("ordc_other_categories", make(**full, **plain, cat_categories=["large", "medium", "small"]))
    )
    batches.append(("ordc_missing_category", make(**dict(full, ordc=["small"] * m), **plain, cat_categories=["small", "medium"])))
    assert n > 0
    return batches


def reuse_case(train, formula, batches):
    design = patsy.dmatrix(formula, train, return_type="dataframe")
    fitted = {
        "names": [str(c) for c in design.columns],
        "x": design.to_numpy(dtype=float).tolist(),
        "rows": [int(i) for i in train.index.get_indexer(design.index)],
    }
    out = []
    for name, new in batches:
        entry = {"name": name}
        try:
            r = patsy.build_design_matrices([design.design_info], new, return_type="dataframe")[0]
        except Exception as exc:  # patsy.PatsyError
            entry["error"] = type(exc).__name__
        else:
            entry["names"] = [str(c) for c in r.columns]
            entry["x"] = r.to_numpy(dtype=float).tolist()
            entry["rows"] = [int(i) for i in new.index.get_indexer(r.index)]
        out.append(entry)
    return {"formula": formula, "fitted": fitted, "results": out}


def cases():
    train = synthetic(n=40, seed=90)
    batches = new_batches(train)
    yield "formula_design_reuse", {
        "suites": [
            {
                "name": "complete",
                "train": frame_json(train),
                "batches": [{"name": n, "data": frame_json(d)} for n, d in batches],
                "cases": [reuse_case(train, f, batches) for f in FORMULAS],
            },
            *_missing_suite(),
        ]
    }


def _missing_suite():
    base = synthetic(n=40, seed=91)
    train = with_missing(base, seed=4)
    batches = new_batches(base)
    # "zeta" is a fitted level that no new row has; the unseen-level batches still fail.
    yield {
        "name": "missing_in_training",
        "train": frame_json(train),
        "batches": [{"name": n, "data": frame_json(d)} for n, d in batches],
        "cases": [reuse_case(train, f, batches) for f in MISSING_FORMULAS],
    }
