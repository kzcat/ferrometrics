"""proportion_confint and proportions_ztest reference values, and the scipy functions they use.

`stats_proportion`: statsmodels.stats.proportion.proportion_confint (all six methods) and
proportions_ztest. `stats_proportion_special`: the distribution functions and the root finder
that ferrometrics implements for them (beta and binomial distributions, norm.isf, binomtest,
brentq), from scipy, to check src/stats/special.rs on its own.
"""
import math
import warnings

import numpy as np
import binom_roots
from scipy import optimize, stats
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

METHODS = ["normal", "agresti_coull", "beta", "wilson", "jeffreys", "binom_test"]

# (count, nobs): the boundaries (count 0 and count == nobs), small and large samples, a
# count in the middle and a count at the border of statsmodels' symmetry rule `count > nobs // 2`.
COUNTS = [
    (0, 1), (1, 1), (0, 10), (10, 10), (1, 10), (9, 10), (5, 10), (3, 20), (7, 20),
    (1, 2), (1, 3), (2, 3), (50, 100), (0, 100), (100, 100), (99, 100), (237, 1000),
    (0, 1000), (1000, 1000), (1, 1000), (999, 1000), (1234, 100000), (3, 100000),
    (500000, 1000000), (2, 1000000), (1, 25000000),
]
ALPHAS = [0.05, 0.1, 0.01, 0.5, 0.001, 1e-6]
# Counts and sizes that are not integers: every method but binom_test accepts them.
FLOAT_COUNTS = [(2.5, 10.0), (0.5, 7.0), (6.75, 20.5), (0.0, 3.5), (3.5, 3.5)]


def ci_case(count, nobs, alpha, method):
    """One confidence interval; `error` is set when statsmodels raises. For binom_test,
    `low_alt` / `upp_alt` list the other results statsmodels' algorithm can give (see
    tools/binom_roots.py); they are absent where the sign at the root is certain."""
    out = {"count": count, "nobs": nobs, "alpha": alpha, "method": method}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if method == "binom_test":
                lo, up, low_alt, upp_alt = binom_roots.alternatives(count, nobs, alpha)
                if low_alt:
                    out["low_alt"] = low_alt
                if upp_alt:
                    out["upp_alt"] = upp_alt
            else:
                lo, up = proportion_confint(count, nobs, alpha=alpha, method=method)
        except Exception as e:  # noqa: BLE001 - the error is the reference value
            out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
            return out
    out["low"], out["upp"] = float(lo), float(up)
    return out


def ztest_case(count, nobs, value, alternative, prop_var):
    out = {"count": list(count), "nobs": list(nobs), "value": value,
           "alternative": alternative, "prop_var": prop_var}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            # A one-sample test takes scalars: arrays of one element give array results.
            c_arg = count[0] if len(count) == 1 else np.array(count)
            n_arg = nobs[0] if len(nobs) == 1 and len(count) == 1 else np.array(nobs)
            z, p = proportions_ztest(c_arg, n_arg, value=value,
                                     alternative=alternative,
                                     prop_var=False if prop_var is None else prop_var)
    out["statistic"], out["pvalue"] = float(z), float(p)
    return out


def confint_cases():
    out = []
    for count, nobs in COUNTS:
        for alpha in ALPHAS:
            for method in METHODS:
                # binom_test inverts a test with discrete steps and is slow in scipy
                # for the biggest samples: fewer alphas there.
                if method == "binom_test" and nobs >= 100000 and alpha not in (0.05, 0.001):
                    continue
                out.append(ci_case(count, nobs, alpha, method))
    for count, nobs in FLOAT_COUNTS:
        for alpha in (0.05, 0.2):
            for method in METHODS[:-1]:
                out.append(ci_case(count, nobs, alpha, method))
    return out


def ztest_cases():
    out = []
    alts = ["two-sided", "larger", "smaller"]
    one = [(5, 83, 0.05), (0, 20, 0.1), (20, 20, 0.9), (1, 2, 0.5), (47, 100, 0.5),
           (5000, 12345, 0.4), (3, 1000000, 1e-5), (0.5, 4.0, 0.2)]
    for count, nobs, value in one:
        for alt in alts:
            for prop_var in (None, value, 0.3):
                if prop_var is None and count in (0, nobs):
                    continue  # variance 0 from the sample proportion: ferrometrics returns an Err
                out.append(ztest_case([count], [nobs], value, alt, prop_var))
    two = [([5, 12], [83, 99]), ([0, 3], [10, 12]), ([20, 4], [20, 40]), ([50, 52], [100, 100]),
           ([700, 650], [1000, 1000]), ([1, 1], [2, 3]), ([3, 100000], [1000000, 200000]),
           ([2.5, 4.0], [10.0, 9.5])]
    for count, nobs in two:
        for alt in alts:
            for value in (None, 0.0, 0.05, -0.1):
                for prop_var in (None, 0.25):
                    if prop_var is None and sum(count) in (0, sum(nobs)):
                        continue
                    out.append(ztest_case(count, nobs, value, alt, prop_var))
    # A single nobs for two samples: statsmodels broadcasts it.
    for alt in alts:
        out.append(ztest_case([5, 12], [83], None, alt, None))
        out.append(ztest_case([5, 12], [83], 0.02, alt, 0.1))
    # one-sample without `value` is an error in statsmodels; two samples default to 0
    return out


def special_cases():
    rng = np.random.default_rng(39)
    out = {"beta_ppf": [], "beta_isf": [], "beta_cdf": [], "binom": [], "binomtest": [],
           "norm_isf": [], "brentq": []}
    shapes = [(0.5, 0.5), (1.0, 1.0), (0.5, 10.5), (10.5, 0.5), (1.0, 10.0), (3.0, 8.0),
              (2.5, 400.5), (60.0, 41.0), (500.5, 500.5), (1.5, 99999.5), (5000.0, 5001.0),
              (120000.5, 380000.5), (500000.0, 500001.0), (1.0, 25000000.0),
              (3.0, 100000000.0), (50000000.5, 50000000.5), (1e9, 1e9 + 7)]
    qs = [1e-12, 1e-6, 5e-4, 0.0125, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.995,
          1 - 1e-6]
    for a, b in shapes:
        for q in qs:
            out["beta_ppf"].append({"q": q, "a": a, "b": b, "value": float(stats.beta.ppf(q, a, b))})
            out["beta_isf"].append({"q": q, "a": a, "b": b, "value": float(stats.beta.isf(q, a, b))})
        for q in (1e-12, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-9):
            x = float(stats.beta.ppf(q, a, b))
            if 0.0 < x < 1.0:
                out["beta_cdf"].append({"x": x, "a": a, "b": b, "value": float(stats.beta.cdf(x, a, b)),
                                        "q": q})
        for x in (1e-9, 0.01, a / (a + b), 0.5, 0.9, 0.999):
            out["beta_cdf"].append({"x": x, "a": a, "b": b, "value": float(stats.beta.cdf(x, a, b)),
                                    "q": None})
    for n in (1, 2, 3, 10, 57, 200, 1000, 12345, 100000, 3000000, 100000000):
        for _ in range(14):
            k = int(rng.integers(0, n + 1))
            p = float(rng.beta(2, 2)) if rng.random() < 0.6 else float(10 ** rng.uniform(-9, -0.3))
            if rng.random() < 0.3:
                k = int(np.clip(round(n * p + rng.normal() * math.sqrt(n * p * (1 - p) + 1)), 0, n))
            out["binom"].append({"k": k, "n": n, "p": p, "pmf": float(stats.binom.pmf(k, n, p)),
                                 "cdf": float(stats.binom.cdf(k, n, p)),
                                 "sf": float(stats.binom.sf(k, n, p))})
        for p in (0.0, 1.0):
            for k in (0, n // 2, n):
                out["binom"].append({"k": k, "n": n, "p": p, "pmf": float(stats.binom.pmf(k, n, p)),
                                     "cdf": float(stats.binom.cdf(k, n, p)),
                                     "sf": float(stats.binom.sf(k, n, p))})
    for n in (1, 2, 5, 10, 31, 100, 1001, 20000):
        for _ in range(12):
            k = int(rng.integers(0, n + 1))
            p = float(rng.uniform())
            if rng.random() < 0.3:
                p = k / n  # k == p * n
            out["binomtest"].append({"k": k, "n": n, "p": p,
                                     "pvalue": float(stats.binomtest(k, n, p).pvalue)})
        for p in (0.5, 0.25, 0.1):
            for k in (0, 1, n // 2, n - 1, n):
                out["binomtest"].append({"k": k, "n": n, "p": p,
                                         "pvalue": float(stats.binomtest(k, n, p).pvalue)})
    for q in (1e-300, 1e-100, 1e-16, 1e-9, 1e-6, 5e-4, 0.0005, 0.0125, 0.025, 0.05, 0.1, 0.25, 0.4999,
              0.5, 0.5001, 0.75, 0.9, 0.975, 0.995, 1 - 1e-9):
        out["norm_isf"].append({"q": q, "value": float(stats.norm.isf(q))})
    funcs = {
        "cos(x) - x": (lambda x: math.cos(x) - x, 0.0, 1.0),
        "x^3 - 2x - 5": (lambda x: x ** 3 - 2 * x - 5, 2.0, 3.0),
        "exp(x) - 10": (lambda x: math.exp(x) - 10, 0.0, 5.0),
        "x^2 - 1e-6": (lambda x: x * x - 1e-6, 0.0, 1.0),
        "atan(x - 3)": (lambda x: math.atan(x - 3), -10.0, 100.0),
        "step at 0.3": (lambda x: -1.0 if x < 0.3 else 2.0, 0.0, 1.0),
        "x - 0.5 reversed": (lambda x: 0.5 - x, 0.0, 2.0),
    }
    for name, (f, a, b) in funcs.items():
        calls = [0]

        def g(x, f=f, calls=calls):
            calls[0] += 1
            return f(x)

        root, r = optimize.brentq(g, a, b, full_output=True)
        out["brentq"].append({"name": name, "a": a, "b": b, "root": float(root),
                              "iterations": int(r.iterations), "function_calls": int(r.function_calls)})
    return out


def cases():
    yield "stats_proportion", {"confint": confint_cases(), "ztest": ztest_cases()}
    yield "stats_proportion_special", special_cases()
