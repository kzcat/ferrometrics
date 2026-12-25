# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "statsmodels==0.14.6",
#     "numpy==2.4.6",
#     "scipy==1.17.1",
#     "pandas==3.1.2",
#     "patsy==1.0.3",
#     "mpmath==1.4.1",
# ]
# ///
"""High-precision limits for tools/fixtures/stats_proportion_large.py (issue #70).

Writes tests/fixtures/stats_proportion_large_nobs_mp.json: the `beta` and `jeffreys` limits of
`proportion_confint` for the same cases, and `binom.cdf` of the `CDF_CASES`, computed with
mpmath 1.4.1 at 100 digits, from the exact inputs statsmodels hands to scipy (`alpha / 2`;
`(1 - conf) / 2` and `(1 + conf) / 2` in double arithmetic for `jeffreys`). scipy is not exact
for every case (a relative error of up to 9e-9 for the `beta` upper limit at `nobs` 1e9), which
is why the Rust tests compare with both.

    uv run tools/mp_proportion_large.py

mpmath is not among the pins of tools/gen_fixtures.py (which has a lock file), so this is a
separate script with its own metadata, like tools/differential/mpref.py.
"""
import json
import sys
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pinned_env  # noqa: E402
from fixtures import stats_proportion_large as cfg  # noqa: E402

mp.mp.dps = 100
OUT = ROOT.parent / "tests" / "fixtures" / "stats_proportion_large_nobs_mp.json"


def lower_tail(x, a, b):
    """The regularized incomplete beta function I_x(a, b) for a small x and a huge b.

    I_x(a, b) = x^a (1 - x)^(b - 1) / (a B(a, b)) * sum_n (b-1)...(b-n) z^n / (a+1)_n with
    z = x / (1 - x): the Pfaff transform of the hypergeometric series, whose terms are all
    positive for n < b (no cancellation). The result is checked against mpmath's own `betainc`
    in `selfcheck`.
    """
    x = mp.mpf(x)
    z = x / (1 - x)
    term = mp.mpf(1)
    total = term
    n = 0
    while True:
        n += 1
        term = term * (b - n) * z / (a + n)
        total += term
        if n > 5 and abs(term) < abs(total) * mp.mpf(10) ** -105:
            break
    return x ** a * (1 - x) ** (b - 1) / (a * mp.beta(a, b)) * total


def solve(f, guess):
    """The root of the increasing or decreasing `f` near `guess`, by bisection on a log scale
    in `[guess * 1e-16, guess * 1e3]`."""
    lo, hi = mp.mpf(guess) * mp.mpf(10) ** -16, mp.mpf(guess) * 1000
    sign = 1 if f(hi) > 0 else -1
    assert sign * f(lo) < 0 < sign * f(hi)
    for _ in range(130):
        mid = mp.sqrt(lo * hi)
        if sign * f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return mp.sqrt(lo * hi)


def limits(count, nobs, alpha, method):
    k, n = mp.mpf(count), mp.mpf(nobs)
    guess = (count + 3.0) / nobs
    if method == "beta":
        alpha_2 = mp.mpf(0.5 * alpha)
        upp = solve(lambda x: (1 - lower_tail(x, k + 1, n - k)) - alpha_2, guess)
        low = (solve(lambda x: lower_tail(x, k, n - k + 1) - alpha_2, (count + 0.1) / nobs)
               if count > 0 else mp.mpf(0))
    else:
        a, b = k + mp.mpf("0.5"), n - k + mp.mpf("0.5")
        conf = 1.0 - alpha
        q1, q2 = mp.mpf((1.0 - conf) / 2.0), mp.mpf((1.0 + conf) / 2.0)
        upp = solve(lambda x: lower_tail(x, a, b) - q2, guess)
        low = solve(lambda x: lower_tail(x, a, b) - q1, (count + 0.1) / nobs)
    return float(low), float(upp)


def selfcheck():
    """The series against mpmath's `betainc` where the latter is fast enough."""
    for x, a, b in [(1e-5, 2, 3e5), (2.5e-6, 0.5, 1e6 + 0.5), (3e-4, 6, 4e4)]:
        ref = mp.betainc(a, b, 0, x, regularized=True)
        got = lower_tail(x, mp.mpf(a), mp.mpf(b))
        assert abs(got - ref) < abs(ref) * mp.mpf(10) ** -80, (x, a, b)


def main():
    env = pinned_env.check()
    selfcheck()
    confint = []
    for count, nobs, alpha, method in cfg.case_list():
        low, upp = limits(count, nobs, alpha, method)
        confint.append({"count": count, "nobs": nobs, "alpha": alpha, "method": method,
                        "low": low, "upp": upp})
        print(method, nobs, count, alpha, low, upp, flush=True)
    cdf = []
    for k, n, p in cfg.CDF_CASES:
        upper = 1 - lower_tail(p, mp.mpf(k + 1), mp.mpf(n - k))
        cdf.append({"k": k, "n": n, "p": p, "cdf": float(upper)})
        print("cdf", k, n, p, float(upper), flush=True)
    data = {"mpmath_version": mp.__version__, "dps": mp.mp.dps, "environment": env,
            "confint": confint, "cdf": cdf}
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
