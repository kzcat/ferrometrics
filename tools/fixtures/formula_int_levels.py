"""Formula parity for integer columns whose values need more than 53 bits.

`C(group)` on an int64 column must keep every distinct integer as its own level:
patsy sorts the integers, names the dummy columns with the integer itself and finds
a reference level by exact comparison, while a conversion to float64 merges
neighbours above 2**53. The reference values come from `patsy.dmatrix(es)` on a
pandas DataFrame, the same call as in formula_design.py.

Integer arithmetic inside `C()` stays int64 and wraps around on overflow, as numpy
does (`C(group * 4)` on 2**62 gives 0); the fixtures include such cases.

Writes: formula_int_levels_main.json, formula_int_levels_mixed.json,
formula_int_levels_extremes.json and formula_int_levels_errors.json. See tools/gen_fixtures.py.
"""
import numpy as np
import pandas as pd

from fixtures.formula_design import design_case, frame_json

A = 2**53  # the first integer whose successor float64 cannot hold
I64_MAX = 2**63 - 1
I64_MIN = -(2**63)


def int_frame(groups, seed):
    rng = np.random.default_rng(seed)
    n = len(groups)
    return pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x": np.round(rng.normal(size=n), 3),
            "group": np.array(groups, dtype=np.int64),
            "k": np.array([1, 2, 3, 1, 2, 3, 3, 1, 2, 3, 1, 2][:n], dtype=np.int64),
        }
    )


# The two values of the issue (2**53 and 2**53 + 1), each used several times.
PAIR = [A, A + 1, A, A + 1, A + 1, A, A + 1, A]
# Neighbours above 2**53, negatives, small values and values near 2**62.
MIXED = [A + 1, -A - 1, 5, -3, A + 1, 2**62, 2**62 + 1, -(2**62) - 1, A, A + 2, 5, -3]
# Both ends of the int64 range.
EXTREMES = [I64_MAX, I64_MAX - 1, I64_MIN, I64_MIN + 1, I64_MAX, I64_MIN, I64_MAX - 1, I64_MIN + 1]

PAIR_FORMULAS = [
    "C(group)",
    "y ~ C(group)",
    "y ~ C(group) + x",
    "y ~ C(group) * x",
    "y ~ C(group):x",
    "y ~ 0 + C(group)",
    "y ~ x + group",
    f"C(group, Treatment(reference={A + 1}))",
    f"C(group, Treatment({A}))",
    "C(group, Treatment(reference=1))",
    "C(group, Treatment(reference=-1))",
    f"C(group, Treatment(reference={A}.0))",
    # the float literal rounds to 2**53, which equals the level 2**53 exactly
    f"C(group, Treatment(reference={A + 1}.0))",
    f"C(group, Sum(omit={A}))",
    "C(group, Sum)",
    f"C(group, levels=[{A + 1}, {A}])",
    f"C(group, levels=[{A + 1}, {A}, {A + 2}])",
    "C(group, Helmert)",
    "C(group, Diff)",
    "C(group, Poly)",
    "C(group + 0)",
    "C(I(group))",
    "C(-group)",
    # integer arithmetic stays integer: exact levels, and names like 2, not 2.0
    f"C(group - {A})",
    "C(group * 3)",
    "C(group + 1)",
    "C(k + 1)",
    "C(k * 2 - 1)",
    "C(k + 0.5)",
    "x + C(k)",
]

MIXED_FORMULAS = [
    "C(group)",
    "y ~ C(group) + x",
    f"C(group, Treatment(reference={A + 1}))",
    f"C(group, Treatment(reference={-A - 1}))",
    f"C(group, Treatment(reference={2**62 + 1}))",
    "C(group, Treatment(reference=2))",
    "C(group, Treatment(reference=-3))",
    f"C(group, Sum(omit={A + 2}))",
    f"C(group, levels=[5, -3, {A}, {A + 1}, {A + 2}, {-A - 1}, {2**62}, {2**62 + 1}, {-(2**62) - 1}])",
    f"C(group, levels=[5.0, -3, {A}.0, {A + 1}, {A + 2}, {-A - 1}, {2**62}, {2**62 + 1}, {-(2**62) - 1}])",
    "C(-group)",
    # int64 arithmetic wraps around as in numpy: 4 * 2**62 is 0
    "C(group * 4)",
    "C(group + 1)",
    "C(group - 5)",
]

EXTREME_FORMULAS = [
    "C(group)",
    "y ~ C(group) + x",
    f"C(group, Treatment(reference={I64_MAX - 1}))",
    f"C(group, Treatment(reference={I64_MIN}))",
    # -2**63 is a float64 and an int64: equal, so it names the level
    f"C(group, Treatment(reference={I64_MIN}.0))",
    # 2**63 is a float64 but not an int64: no level equals it
    f"C(group, Treatment(reference={I64_MAX + 1}.0))",
    f"C(group, Sum(omit={I64_MIN + 1}))",
    f"C(group, levels=[{I64_MIN}, {I64_MIN + 1}, {I64_MAX - 1}, {I64_MAX}])",
    "C(-group)",
    "x + group",
    "C(group + 1)",
    "C(group - 1)",
    "C(-group)",
]

# patsy fails on these; so must the Rust port.
ERROR_FORMULAS = [
    # not a level, and not a valid position either
    f"C(group, Treatment(reference={A + 2}))",
    # a float is a level only when it equals an integer level exactly
    f"C(group, Treatment(reference={A + 2}.0))",
    f"C(group, levels=[{A}])",
    f"C(group, levels=[{A}, {A + 2}.0])",
    f"C(group, Sum(omit={A + 2}))",
]


def cases():
    pair = int_frame(PAIR, 1)
    yield "formula_int_levels_main", {
        "data": frame_json(pair),
        "cases": [design_case(pair, f) for f in PAIR_FORMULAS],
    }
    mixed = int_frame(MIXED, 2)
    yield "formula_int_levels_mixed", {
        "data": frame_json(mixed),
        "cases": [design_case(mixed, f) for f in MIXED_FORMULAS],
    }
    extremes = int_frame(EXTREMES, 3)
    yield "formula_int_levels_extremes", {
        "data": frame_json(extremes),
        "cases": [design_case(extremes, f) for f in EXTREME_FORMULAS],
    }
    errs = int_frame(PAIR, 4)
    yield "formula_int_levels_errors", {
        "data": frame_json(errs),
        "cases": [design_case(errs, f) for f in ERROR_FORMULAS],
    }
