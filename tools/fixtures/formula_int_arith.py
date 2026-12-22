"""Formula parity for integer arithmetic: literals, unary minus and `**`.

patsy hands every operand of a formula to Python's `eval`, so the result depends on
what each side is:

- A literal, or an expression made of literals only, is a Python `int` or `float`.
  A Python `int` has no fixed width (`4000000000 * 4000000000` is 1.6e19, `2 ** 70` is
  exact), `int / int` is a correctly rounded `float`, `int ** negative int` is a
  `float`, and a division by zero or `0 ** -1` raises.
- A column of dtype int64 is a NumPy int64 array. `+ - * **` between int64 operands
  stay int64 and wrap around; an exponent below zero raises ValueError. A Python
  `int` that does not fit in int64 raises OverflowError against such an array (NEP 50),
  except in a division, which is float64. The dtype shows in the level names under
  `C()`: `[T.4]` for int64 and `[T.4.0]` for float64.
- Anything else (a float column, a float literal) is float64.

The cases cover issues #85, #87 and #88 and the rule table for each operator. The
reference values come from `patsy.dmatrix(es)` on a pandas DataFrame, the same call as in
formula_design.py.

Writes: formula_int_arith_main.json and formula_int_arith_errors.json.
See tools/gen_fixtures.py.
"""
import numpy as np
import pandas as pd

from fixtures.formula_design import design_case, frame_json

A = 2**53
I64_MAX = 2**63 - 1
I64_MIN = -(2**63)


def arith_frame(seed):
    rng = np.random.default_rng(seed)
    n = 8
    return pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "f": np.round(rng.uniform(0.5, 4.0, size=n), 3),
            "i": np.arange(1, n + 1, dtype=np.int64),
            # two neighbours above 2**53, as in the issue
            "g": np.array([A, A + 1, A, A + 1, A + 1, A, A + 1, A], dtype=np.int64),
            "mn": np.array([I64_MIN, 1, 2, 3, -4, 5, 6, 7], dtype=np.int64),
            "mx": np.array([I64_MAX, 1, -2, 3, 4, 5, 6, 7], dtype=np.int64),
            # values whose squares and cubes wrap around
            "w": np.array([2**62, 2**62 + 1, 3, 2**31, 2**32, 5, 7, 2**40], dtype=np.int64),
            # exponents that are never negative
            "z": np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64),
            "neg": np.array([0, -1, 2, 3, 0, 1, 2, 3], dtype=np.int64),
        }
    )


# --- Python ints in a literal-only subexpression (#87) --------------------------------
LITERAL_FORMULAS = [
    # the issue: the product is 1.6e19, which int64 cannot hold
    "I(f / (4000000000 * 4000000000))",
    "I(i / (4000000000 * 4000000000))",
    "y ~ I(f / (4000000000 * 4000000000))",
    "I(f * (4000000000 * 4000000000))",
    "I(f + 4000000000 * 4000000000)",
    "I(f - 9223372036854775808)",
    "I(f + 18446744073709551616)",
    "I(f * 100000000000000000000000000000000000)",
    # a division by a Python int that int64 cannot hold is float64
    "I(i / 9223372036854775808)",
    "I(i / 18446744073709551616)",
    "I(i / (2 ** 70))",
    "I(i / -(2 ** 70))",
    "I((2 ** 70) / i)",
    "I((2 ** 63) / i)",
    # int / int of Python ints is correctly rounded, whatever the size
    "I(f * (7 / 3))",
    "I(f * (10 ** 30 / 3))",
    "I(f * (3 * 10 ** 20 / 7))",
    "I(f * (123456789012345678901234567890 / 98765432109876543210))",
    "I(f * (2 ** 100 / 3 ** 40))",
    "I(f * (-(10 ** 21) / 7))",
    "I(f * (10 ** 21 / -7))",
    "I(f * (9007199254740993 / 3))",
    "I(f * (9007199254740993 / 9007199254740992))",
    "I(f * (18014398509481985 / 2))",
    "I(f * (1 / 3 + 1 / 3 + 1 / 3))",
    # int arithmetic of literals is exact, so an intermediate beyond int64 may come back
    "I(i + (2 ** 63 - 2 ** 63))",
    "C(I(i + (2 ** 64 - 2 ** 64)))",
    "C(I(i + (2 ** 63 - 1)))",
    "C(I(i + (2 ** 62 + 2 ** 62 - 1)))",
    "C(I(i - (2 ** 63 - 1)))",
    "C(I(i + -(2 ** 63)))",
    "C(I(i * -(2 ** 63)))",
    "C(I(i - -(2 ** 63)))",
    "C(I(i + ((-(2 ** 63) + 5) * 2 + 2 ** 64)))",
    "C(I(g + (3 * 10 ** 18)))",
    "C(I(g * (10 ** 19 / 10 ** 19)))",
    # the column side keeps int64 semantics: the sum wraps
    "C(I(i + 9223372036854775807))",
    "I(i + 9223372036854775807)",
    "C(I(mx + 1))",
    "C(I(mn - 1))",
    "C(I(mn + -1))",
    "C(I(g * 3))",
    # a Python float or a negative power makes the literal float
    "I(f * 2 ** -1)",
    "C(I(i * 2 ** -1))",
    "C(I(i * (4 / 2)))",
    "C(I(i * 2 ** 3))",
    "C(I(i * (2 ** 3)))",
    "C(I(i + 0 ** 0))",
    "C(I(i + (-8) ** 3))",
    "C(I(i + 3 ** 20))",
    "I(f * 2 ** 0.5)",
    "I(f * 3 ** 50)",
    "I(f * 10 ** -30)",
    "I(f * 2 ** -1075)",
    "I(f * 2.5 ** 3)",
    "C(I(i + 0.5))",
    "C(I(i * 1.0))",
    "C(I(i + 2 ** 70 / 2 ** 70))",
]

# --- Unary minus (#88) -----------------------------------------------------------------
NEGATION_FORMULAS = [
    "I(-mn)",
    "y ~ I(-mn)",
    "C(I(-mn))",
    "I(-(-mn))",
    "C(I(-(-mn)))",
    "I(- - mn)",
    "I(-mn + 0)",
    "C(I(-mn + 0))",
    "I(mn * -1)",
    "I(mn - 1)",
    "I(-mx - 2)",
    "C(-mn)",
    "C(-mx)",
    "I(-i)",
    "C(I(-i))",
    "I(-f)",
    "I(+mn)",
    "I(-(-(-i)))",
    "I(-(i ** 2))",
    "I(-i ** 2)",
    "I((-i) ** 2)",
    "C(I((-i) ** 3))",
    "I(-(2 ** 63) + i)",
    "I(-(i * 0.5))",
    "I(f * -(2 ** 70))",
    "C(I(-g))",
]

# --- ** (#85) ----------------------------------------------------------------------------
POWER_FORMULAS = [
    # the issue: an integer power of an int64 column stays int64
    "C(I(g ** 1))",
    "C(I(i ** 2))",
    "I(i ** 2)",
    "I(i ** 0)",
    "I(i ** -0)",
    "C(I(i ** 0))",
    "I(mn ** 1)",
    "C(I(mn ** 1))",
    "I(mn ** 2)",
    "C(I(mn ** 2))",
    "C(I(mn ** 3))",
    "C(I(g ** 3))",
    "I(g ** 2)",
    "C(I(w ** 2))",
    "C(I(w ** 3))",
    "C(I(i ** 70))",
    "I(i ** 70)",
    "I(i ** 64)",
    "I(i ** 65)",
    "C(I(i ** 2 ** 2))",
    "C(I(i ** (z + 1)))",
    "C(I(i ** z))",
    "I(i ** z)",
    "C(I(2 ** z))",
    "I(2 ** i)",
    "C(I(2 ** i))",
    "C(I(2 ** (i * 8)))",
    "C(I((-2) ** z))",
    "C(I((-2) ** i))",
    "C(I(i ** i))",
    "C(I(3 ** i ** 2))",
    "C(I(z ** z))",
    "C(I(mn ** z))",
    "I(i ** (2 ** 62))",
    "I(i ** 4611686018427387904)",
    "I(i ** (2 ** 32 + 1))",
    "C(I((i - 1) ** (2 ** 32 + 1)))",
    "y ~ C(I(i ** 2))",
    "y ~ I(i ** 2) + C(I(g ** 1))",
    # a float exponent, or a float column, is float64
    "C(I(i ** 2.0))",
    "I(i ** 2.0)",
    "I(i ** -1.0)",
    "I(i ** 0.5)",
    "C(I(i ** (1 / 2)))",
    "C(I(i ** (2 / 1)))",
    "C(I(i ** (2 ** -1 + 1.5)))",
    "I(f ** 2)",
    "I(f ** -1)",
    "I(f ** i)",
    "I(i ** f)",
    "C(I(i * f))",
    "I(2.0 ** i)",
    "C(I(2.0 ** i))",
    "C(I(i ** (0 - z + 0.0)))",
    "I(i ** 0.0)",
    "I(2.0 ** -i)",
    # ** on Python ints in a literal-only subexpression
    "I(f ** (2 ** 3))",
    "I(f * 2 ** 100)",
    "I(f * (-2) ** 101)",
    "I(f * (-1) ** 100001)",
    "I(f * 0 ** 5)",
    "I(f * 1 ** 1000000000000)",
]

MIXED_FORMULAS = [
    "I(i / i)",
    "I(i / (i + 1))",
    "I(g / i)",
    "I(mn / 3)",
    "C(I(i + 1))",
    "C(I(i - 1))",
    "C(I(i * 2 - 1))",
    "C(I(i * 2 + 0.5))",
    "np.log(i ** 2)",
    "np.sqrt(i ** 2)",
    "np.exp(-i / 10)",
    "I(i + f)",
    "I(2 * i + f ** 2)",
    "y ~ i + I(i ** 2) + I(i ** 3)",
    "y ~ I(f / (4000000000 * 4000000000)) + I(-mn) + C(I(g ** 1))",
    "center(i ** 2)",
    "standardize(-i)",
]

# patsy fails on these; so must the Rust port.
ERROR_FORMULAS = [
    # an int64 raised to a negative integer power
    "I(i ** -1)",
    "I(i ** (-1))",
    "I(i ** (0 - 1))",
    "I(i ** -2 ** 2)",
    "I(i ** -9223372036854775808)",
    "I(mn ** -1)",
    "I(g ** -1)",
    "I(1 ** neg)",
    "I(i ** neg)",
    "I(2 ** neg)",
    "I(2 ** (0 - z))",
    "C(I(i ** -1))",
    "y ~ I(i ** -1)",
    "I(w ** (0 - 1))",
    # a Python int beyond int64 against an int64 array
    "I(i + 4000000000 * 4000000000)",
    "I(i * (4000000000 * 4000000000))",
    "I(4000000000 * 4000000000 - i)",
    "I(i - 9223372036854775808)",
    "I(i + 9223372036854775808)",
    "I(9223372036854775808 + i)",
    "I(i * 18446744073709551616)",
    "I(i + 18446744073709551615)",
    "I(i + (-(2 ** 63) - 1))",
    "I(i + (2 * 2 ** 62))",
    "I((2 ** 63) + i)",
    "I(g * 2 ** 64)",
    "I(i ** 9223372036854775808)",
    "I(i ** (2 ** 70))",
    "I(i ** -(2 ** 70))",
    "I((2 ** 70) ** i)",
    "C(I(i + 2 ** 63))",
    "y ~ I(mn - 2 ** 63 - 1)",
    # Python's own errors for a literal-only subexpression
    "I(f + 1 / 0)",
    "I(f * (1 / 0.0))",
    "I(f * (1.5 / 0))",
    "I(i / (1 / 0))",
    "I(f + 0 ** -1)",
    "I(f + 0.0 ** -1)",
    "I(f + 0 ** -1.0)",
    "I(f + 10.0 ** 400)",
    "I(f + (-8.0) ** 0.5)",
    "I(f + (-8) ** (1 / 3))",
    # a literal-only operand has no rows
    "I(4000000000 * 4000000000)",
    "I(-(2 ** 70))",
    "I(2 ** -1)",
    "y ~ I(1 / 3)",
]


def cases():
    df = arith_frame(7)
    yield "formula_int_arith_main", {
        "data": frame_json(df),
        "cases": [
            design_case(df, f)
            for f in LITERAL_FORMULAS + NEGATION_FORMULAS + POWER_FORMULAS + MIXED_FORMULAS
        ],
    }
    errs = arith_frame(8)
    yield "formula_int_arith_errors", {
        "data": frame_json(errs),
        "cases": [design_case(errs, f) for f in ERROR_FORMULAS],
    }
