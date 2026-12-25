"""Constraint strings, dictionaries and tuples for t_test, f_test and wald_test.
See tools/gen_fixtures.py.

statsmodels 0.14.6 turns the `r_matrix` argument of `t_test`, `f_test` and `wald_test` into
`(R, q)` with `patsy.DesignInfo(names).linear_constraint(r_matrix)` (patsy 1.0.3,
patsy/constraint.py). Two kinds of fixture:

* `contrast_patsy`: the `(R, q)` patsy builds, or the error it raises (the exception class and
  `str(exc)`, which for a PatsyError holds the string and the offending span), for a list of
  parameter names and a list of constraints. NaN and infinity are written as the strings
  "nan", "inf" and "-inf".
* `contrast_<model>`: the three tests called with a constraint on results with named columns
  (OLS, WLS, GLS, GLM, Logit and Probit), with the `(R, q)` patsy builds recorded next to them.
"""
import warnings
from collections import OrderedDict

import numpy as np

from fixtures.regression_hypothesis_options import ravel
from fixtures.stats_contrast_dependent import fit, models
from patsy import DesignInfo


def enc(x):
    """A float for JSON: NaN and infinity as strings."""
    x = float(x)
    if np.isnan(x):
        return "nan"
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def matrix_of(r):
    """A matrix as JSON: its shape (an empty matrix has no rows to show it) and its rows."""
    a = np.atleast_2d(np.asarray(r, float))
    return {"shape": list(a.shape), "r": [[enc(v) for v in row] for row in a]}


def spec_of(obj):
    """The JSON form of a constraint-like object (what the Rust side rebuilds)."""
    if isinstance(obj, str):
        return {"kind": "str", "value": obj}
    if isinstance(obj, list) and obj and isinstance(obj[0], str):
        return {"kind": "strs", "value": list(obj)}
    if isinstance(obj, list) and not obj:
        return {"kind": "strs", "value": []}
    if isinstance(obj, dict):
        return {"kind": "dict", "items": [[k, enc(v)] for k, v in obj.items()]}
    if isinstance(obj, tuple):
        r, q = obj  # a tuple of another length is not representable
        q_arr = np.asarray(q, float)
        if q_arr.ndim > 1 and q_arr.shape[1:] != (1,):
            raise ValueError("q is not a vector")
        return {"kind": "tuple", **matrix_of(r), "q": [enc(v) for v in q_arr.ravel()],
                "q_scalar": q_arr.ndim == 0}
    return {"kind": "matrix", **matrix_of(obj)}


def outcome(names, obj):
    """What `DesignInfo(names).linear_constraint(obj)` gives, or raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            lc = DesignInfo(names).linear_constraint(obj)
        except Exception as e:  # noqa: BLE001 - every exception class is recorded
            return {"error": type(e).__name__, "message": str(e)}
    return {"r": [[enc(v) for v in row] for row in lc.coefs],
            "q": [enc(v) for v in lc.constants.ravel()]}


def D(*pairs):
    return OrderedDict(pairs)


def patsy_cases():
    n1 = ["a", "b", "c"]
    n2 = ["x1", "x2", "x3", "x10"]
    n3 = ["Intercept", "C(g)[T.b]", "C(g)[T.c]", "x1 + x2", "np.log(x)", "a[1,1]", "I(x ** 2)"]
    n4 = ["a", "aa", "aaa"]
    n5 = ["1", "a"]
    n6 = ["a-1", "a"]
    n7 = ["a", ""]
    n8 = ["(a)", "b"]
    n9 = ["x y", "z"]
    n10 = ["\u00e9", "\u00f11", "z"]
    n11 = ["+a", "b", "c"]
    n12 = ["a", "a", "b"]
    n13 = ["a", "a b", "a b c"]

    strings_n1 = [
        "a", "a = 0", "a = 2", "a - 2", "a + 1 = 3", "a + b = 3", "a = 2, b = 3", "b = 3, a = 2",
        "2 * (a + b/3) + b + 2*3/4 = 1 + 2*3", "+2 * -a", "a - b, a + b = 2", "a = 1, a = 2, a = 3",
        "a * 2", "-a = 1", "(2 + a - a) * b", "a = 1 = b", "a = (1 = b)", "(a = b) = (b = 1)",
        "a = 1, a = b = c", "(a = b), (c = 0)", "(a = b), (c = 0),", "a = b = c = 1",
        "a + a = 2", "a + a", "a - a + b", "2*a + 3*a = 10", "a/2 = 1",
        "(a + b)/2 = c", "a = 2 * (b - c)", "a = b/4", "2 * 3 * a = 6", "a * 2 * 3", "a/2/2 = 1",
        "a - b - c = 0", "a - (b - c)", "-(-a) = 1", "- - a", "+ + a", "a - -b", "a -- b",
        "a + -b = 1", "-a*3", "-3*a", "3*-a", "a*-3", "1 + 2 = a", "0 = a", "1 = a - b",
        "a=1", "a=1,b=2", "a=b", "  a   =   1  ", "\ta\n=\r1\x0b", "a = 1\n, b = 2",
        # numbers
        "a = 1e3", "a = 1E-3", "a = .5", "a = 5.", "a = 1.5e+2", "a = 1e+2", "a = 0.5e1",
        "a = 007", "a = 1e0", "a = 100000000000000000000000", "a = 0.1 + 0.2",
        "a = 3 - 2e-1", "a = 1.", "a = 1e", "a = 1e+", "a = 1.5.2", "a = 1 e3", "a = 0x10",
        "a = 1_000", "a = \u0661", "a = 2.5E3x", "a = 1e400", "-1e400 * a", "a / 0", "0 / 0 * a",
        "a = 1/0", "a = 0 * (1/0)", "a * (1/0)",
        # errors of the parser
        "", "   ", "a +", "+", "a = ", "= a", "a = = b", "a == b", "a,,b", ",a", "a,", "a b",
        "a 2", "2 a", "a (", "a(", "(a", "a)", "()", "(", ")", "((a)", "(a))", "a = (b", "a + (",
        "a * * b", "a ** 2", "a ^ 2", "a = b ~ c", "a == 1", "a <= 1", "a != 1", "@", "a @ b",
        "a = $", "d = 1", "ab = 1", "a = b, d", "A = 1", "a; b", "a = 1; b = 2", "a = b = ",
        "(a = b", "a = b)", "[a]", "a[0]", "a = 1,\n", "a, = 1", "= 1", ", a",
        # errors of the evaluation
        "1 = 1", "a = 1, 1 = 1, b = 1", "a = 1, b * 2 - b + (-2/2 * b)", "a = 1, 1, b = 2",
        "a = 1, 2 * b = b + b, c", "a + a * b + c", "a + 2 / b + c", "a = 1, 2 * (a = b), c",
        "a = 1, a + (a = b), c", "a = 1, (a, b) + 2, c", "a * b", "a / b", "a = b * c",
        "1 / a", "(a = b) + 1", "-(a = b)", "(a, b) = 1", "a = (b, c)", "a - a", "a - a = 0",
        "0 * a", "0 * a = 1", "a = a", "a + b = a + b", "(a, b)", "(a = 1)", "((a = 1))",
        "((a = 1), (b = 2))", "((a)) = ((1))", "(a) = (b) = (c)", "a = (b = c)",
        "(a = b) = c = 1",
    ]
    for s in strings_n1:
        yield n1, s
    for s in ["x1 = x2, x3 = 0", "(x1 = x2), (x3 = 0)", "x1 + x2 = 2 * x3", "x10 = 1", "x1 = 10",
              "x1 + x10", "x10x1", "x1x2 = 1", "x1 = 1 x10", "x1 + x1 = 2", "x1 = x1",
              "x1, x3 = 10", "x1 = 0, x3 - 10 = x1", "2 * x1 = (x1 + 2 * x1) / 3", "x1 = x2 = 3",
              "x11 = 1", "x = 1", "1 = x1", "2x1 = 1"]:
        yield n2, s
    for s in ["C(g)[T.b] = 2", "C(g)[T.b] = C(g)[T.c]", "2*C(g)[T.b] - C(g)[T.c] = Intercept",
              "(C(g)[T.b]) = 1", "C(g)[T.b]", "C(g)[T.b = 1", "C(g)[T.b] + C(g)[T.c] = 2",
              "x1 + x2 = 2", "x1 + x2 + x1 + x2 = 2", "(x1 + x2) = 2", "x1 + x2", "x1",
              "np.log(x) = 0.5", "np.log(x)/2 = 1", "np.log( x ) = 1", "a[1,1] = 3",
              "a[1,1], C(g)[T.c]", "a[1, 1] = 3", "I(x ** 2) = 0", "I(x ** 2) + Intercept = 4",
              "Intercept=1,I(x ** 2)=2", "C(g) = 1", "C(g)[T.b", "g = 1", "T.b = 1",
              "C(g)[T.b]C(g)[T.c] = 1", "C(g)[T.b]*C(g)[T.c] = 1", "2 * (C(g)[T.b] = 1)"]:
        yield n3, s
    for s in ["a", "aa", "aaa", "a aa a", "a = aa = aaa", "aaaa", "aaaa = 1", "a + aa + aaa = 1",
              "aaa = 1, aa = 2, a = 3"]:
        yield n4, s
    for names in (["a", "aa"], ["aa", "a"]):
        yield names, "a aa a"
        yield names, "a + aa = 1"
    for s in ["1", "a", "1 = 1", "1 + a", "a = 1", "1 + 1 = a", "2 * 1 = 1"]:
        yield n5, s
    for s in ["a-1", "a - 1", "a-1 = 0", "a -1", "a-1 + a", "a-1-a"]:
        yield n6, s
    for s in ["a = 1", "a", "a=1", "a = 1, b", ""]:
        yield n7, s
    for s in ["(a) = 1", "b = 1", "(a)", "((a))", "b + (a)"]:
        yield n8, s
    for s in ["x y = 1", "x y", "z = x y", "x", "x  y = 1", "z + x y"]:
        yield n9, s
    for s in ["\u00e9 = 1", "\u00f11 = \u00e9", "\u00e9 + \u00f11 = z", "\u00f1 = 1", "\u00e9\u00f11"]:
        yield n10, s
    for s in ["+a", "+a = 1", "b", "b + c", "a", "-b + +a", "+ a"]:
        yield n11, s
    for s in ["a = 1", "a + b = 2", "b = 1, a = 2"]:
        yield n12, s
    for s in ["a b = 1", "a b c = 2", "a = a b", "a b + a b c", "a  b c", "a b d"]:
        yield n13, s
    # deep expressions: patsy evaluates the tree recursively and fails from about 497 levels
    # (RecursionError); the Rust evaluator has a limit of 400 levels of its own
    for s in [" + ".join(["a"] * 300), "-" * 300 + "a", "(" * 3000 + "a" + ")" * 3000,
              " + ".join(["a"] * 1000), "-" * 1000 + "a", "a = " + " = ".join(["b"] * 100)]:
        yield n1, s
    # no names at all
    yield [], "a = 1"
    yield [], ""
    yield [], "1 = 1"

    # dictionaries
    d4 = ["a", "b", "c", "d"]
    for d in [
        {"a": 2}, D(("a", 2), ("b", 3)), D(("b", 3), ("a", 2)), {0: 2}, D((0, 2), (1, 3)),
        D(("a", 2), (1, 3)), {"q": 1}, D(("a", 1), (0, 2)), {}, {"a": 0}, {"d": -1.5},
        {3: 1}, {-1: 1}, {-4: 1}, {4: 1}, {-5: 1}, D((-1, 0), (1, 2)), D((-1, 0), (3, 2)),
        {"a": float("nan")}, {"a": float("inf")}, {"a": 1e-300}, {"": 1}, {"A": 1}, {"a b": 1},
        D(("a", 1), ("b", 1), ("c", 1), ("d", 1)), {1.0: 2}, {None: 1}, {"a": 1, "b": 2, "c": 3},
        D((2, 0), ("a", 5), (1, -5)),
    ]:
        yield d4, d
    yield ["a", "a", "b"], {"a": 1}
    yield ["a", "a", "b"], D(("a", 1), (1, 2))
    yield ["a", "a", "b"], D(("b", 1), (-1, 2))
    yield ["a", "b'c", 'd"e', "f'g\"h", "i\nj", "k\\l"], {"zz": 1}
    yield ["a", "b'c", 'd"e', "f'g\"h", "i\nj", "k\\l"], D(("b'c", 1), (1, 2))
    yield ["a", "b'c", 'd"e', "f'g\"h", "i\nj", "k\\l"], D(('d"e', 1), (2, 2))
    yield ["a", "b'c", 'd"e', "f'g\"h", "i\nj", "k\\l"], D(("i\nj", 1), (4, 2))
    yield ["a", "b'c", 'd"e', "f'g\"h", "i\nj", "k\\l"], D(("k\\l", 1), (-1, 2))
    yield ["a", "b'c", 'd"e', "f'g\"h", "i\nj", "k\\l"], {"f'g\"h": 1, "nope\t": 2}

    # lists of strings
    for lst in [["a = 2", "b = 3"], ["a", "b = 0"], ["a = 1, b = 2", "c"], ["a = 1", "a = 2"],
                ["a = 1", "1 = 1"], ["a = 1", "(a = b)"], ["a = 1", ""], ["", "a = 1"],
                ["a = 1", "d"], ["a = 1", "b +"], ["a +", "d"], ["a = b", "b = c", "a = c"],
                ["a"], [], ["a = 1", {"b": 0}], ["a = 1", 2], [{"b": 0}], [1, 2], ["(a = 1)"]]:
        yield n1, lst

    # tuples and matrices
    k = ["a", "b"]
    for obj in [
        ([10, 20], [30]), ([10, 20], 30), ([[10, 20]], 30), ([[10, 20], [20, 40]], [[30], [35]]),
        ([[10, 20], [20, 40]], [30, 35]), ([[10, 20], [20, 40]], 30), ([[10, 20]], [30, 35]),
        ([1, 0], [0], [0]), ([1, 0],), ([[1, 0, 0]], 0), ([[1]], 0), (np.zeros((0, 2)), 0),
        ([[1, 0]], [[]]), ([[1, 0]], [[1, 2]]), ([[1, 0]], [[1], [2]]),
        ([[1, 0]], np.array([[0.5]])), ([[0, 0]], 1), ([[1, 0], [0, 1]], [1, 2]),
        ([[1, 0], [0, 1]], [0, 0]), ([[1.5, float("nan")]], 0), ([[1, 0]], float("inf")),
        ([10, 20], 30.5), ((1.0, 2.0), (3.0,)),
        [10, 20], [[10, 20], [20, 40]], np.array([10, 20]), np.array([[10, 20], [20, 40]]),
        np.array([[1, 2, 3]]), np.zeros((0, 2)), np.zeros((2, 0)), [[1, 2], [3]], 5, None,
        2.5, np.eye(2), np.zeros((2, 2)), [[0.0, 0.0]], [],
    ]:
        yield k, obj


def patsy_fixture():
    out = []
    for names, obj in patsy_cases():
        try:
            spec = spec_of(obj)
        except Exception:  # noqa: BLE001 - not representable on the Rust side
            continue
        if spec["kind"] == "strs" and not all(isinstance(s, str) for s in obj):
            continue  # a Rust list of strings holds only strings
        if spec["kind"] == "dict" and not all(
                isinstance(key, (str, int)) and not isinstance(key, bool) for key in obj):
            continue
        out.append({"names": names, "constraint": spec, **outcome(names, obj)})
    return out


# The named columns of the model fixtures: parameter names with parentheses and brackets, as a
# formula with a categorical variable gives.
NAMES = ["Intercept", "x1", "x2", "x3", "C(g)[T.b]"]


def model_constraints():
    e = np.eye(5)
    return [
        "x1 = x2, x3 = 0", "(x1 = x2), (x3 = 0)", "x1 + x2 = 2 * x3", "x1", "x1 = 0",
        "x1 = 0.5", "C(g)[T.b] = 0", "C(g)[T.b] = x1", "2 * C(g)[T.b] - x1 = Intercept",
        "x1 + x1 = 2", "x1 + x1 + x2 = 1 + 1", "3 = x1 + 2", "x1 - 2 = x2 + 3", "x1 = x2 = x3",
        "x1 = 1, x2 = 2, x3 = 3, C(g)[T.b] = 4", "Intercept, x1, x2", "(x1 + x2) / 2 = x3",
        "x1 + 1e-1 * x2 = .5", "-x1 = 1", "x1 = x2, x1 = x2", "x1 = x2, x2 = x1",
        "x1 = 0, x2 = 0, x1 + x2 = 0",
        ["x1 = 0", "x2 = 1"], ["x1 = x2, x3 = 0", "C(g)[T.b] = 2"],
        {"x1": 0, "x2": 1}, {"x3": 0.25}, D(("C(g)[T.b]", 1.5), (1, 0.5)), {0: 0, 4: 1},
        D(("Intercept", 0), ("x1", 0), ("x2", 0), ("x3", 0), ("C(g)[T.b]", 0)),
        D((-1, 2), ("x1", 0)),
        (e[1], 0.5), (e[1:3], [0.1, -0.2]), (e[[1, 3]], [0.0, 1.0]), (e[2:3], 1.0),
        (np.array([[0.0, 1.0, -1.0, 0.0, 0.0]]), 0.0), e[1:3], e[2], np.eye(5),
    ]


def run_constraint_tests(res, names, constraints):
    """Call t_test, f_test and wald_test with each constraint; record what statsmodels returns."""
    out = []
    for c in constraints:
        spec = spec_of(c)
        lc = outcome(names, c)
        options = [("t", None), ("t", True), ("t", False), ("f", None),
                   ("wald", None), ("wald", True), ("wald", False)]
        for kind, option in options:
            entry = {"kind": kind, "option": option, "constraint": spec, "patsy": lc}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if kind == "t":
                    tt = res.t_test(c, use_t=option)
                    entry.update(
                        effect=ravel(tt.effect), sd=ravel(tt.sd), tvalue=ravel(tt.tvalue),
                        pvalue=ravel(tt.pvalue),
                        df_denom=float(tt.df_denom) if tt.distribution == "t" else None,
                        use_t=tt.distribution == "t",
                        conf_int={str(a): np.asarray(tt.conf_int(alpha=a)).reshape(-1, 2).tolist()
                                  for a in (0.05, 0.2)},
                    )
                elif kind == "f":
                    w = res.f_test(c)
                    entry.update(statistic=float(np.squeeze(w.fvalue)), pvalue=float(w.pvalue),
                                 df_num=float(w.df_num), df_denom=float(w.df_denom), dist="F")
                else:
                    w = res.wald_test(c, use_f=option, scalar=True)
                    if w.distribution == "F":
                        entry.update(statistic=float(np.squeeze(w.fvalue)),
                                     pvalue=float(w.pvalue), df_num=float(w.df_num),
                                     df_denom=float(w.df_denom), dist="F")
                    else:
                        entry.update(statistic=float(np.squeeze(w.statistic)),
                                     pvalue=float(w.pvalue), df_num=float(w.df_denom),
                                     df_denom=None, dist="chi2")
            out.append(entry)
    return out


def cases():
    yield "contrast_patsy", {"cases": patsy_fixture()}
    for tag, spec in models(n_x=4):
        res = fit(spec, names=NAMES)
        tests = run_constraint_tests(res, NAMES, model_constraints())
        yield f"contrast_{tag}", {
            **spec, "exog_names": NAMES, "use_t": bool(res.use_t),
            "df_resid": float(res.df_resid), "params": ravel(res.params), "tests": tests,
        }
