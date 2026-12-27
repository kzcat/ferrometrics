# /// script
# requires-python = ">=3.10"
# dependencies = ["mpmath==1.4.1", "numpy"]
# ///
"""50-digit reference for `lm` and `fvalue` of het_breuschpagan, het_white and het_arch, and how far
each library is off in units of `eps * tss / ess` (triage and measurement, not part of the nightly
run; findings/README.md (t)).

    # 1. ferrometrics' own values (an ignored test, one run per model):
    FERROMETRICS_DIFF_DIR=<dir> FERROMETRICS_PROBE_MODEL=het_breuschpagan \\
        FERROMETRICS_PROBE_OUT=<dir>/rust_het_breuschpagan.txt \\
        cargo test --release --test differential het_ess_probe -- --ignored
    # 2. the reference, and the errors of both libraries (statsmodels' are the case's `expected`):
    uv run tools/differential/het_ess_ref.py <model> <dir>/<model>.jsonl [...more files] \\
        --rust <dir>/rust_<model>.txt [--tsv out.tsv]

Every non-gray case that statsmodels ran and gave finite statistics for is solved in mpmath from the
very doubles both libraries see (the squares `resid ** 2` are rounded to doubles, the division by
their mean of the classic Breusch-Pagan test is exact): the pinv fit (singular values below
1e-15 of the largest dropped, as both libraries do) from the eigendecomposition of the Gram matrix
at 60 digits, `ess` as the sum of squares of the fitted values about their mean (no cancellation), `ssr` of the
residuals. The statistics are the ones of statsmodels' code: Breusch-Pagan classic `ess / 2`, robust
`nobs * ess / tss`, White `nobs * ess / tss`, ARCH `(m - ddof) * ess / tss`, and `fvalue =
(ess / df_model) / (ssr / df_resid)`. The unit is `eps * tss / ess`, the relative error that the
difference `centered_tss - ssr` (or `1 - ssr / tss`) of both libraries carries.

`old_tol` is the tolerance the harness had before the floor (`cond2_tol(cond)`, for White
`cond2_tol(cond^2)` and ten times `ref_spread`; infinite above 5%). What the floor has to cover is
the error beyond it, so the factor is read from the cases whose error exceeds `old_tol`.

The output has, per field (`lm`, `fvalue`) and per library, the maximum and the 99th percentile
of `|x - reference| / |reference|` in that unit, and the number of cases whose unit is above 1e-9.
"""
import argparse
import csv
import json
import sys

import mpmath as mp
import numpy as np

mp.mp.dps = 60
EPS = float(np.finfo(float).eps)


def fdot_cols(a, b):
    return mp.fdot(zip(a, b))


def ols_sums(cols, y):
    """(ess, ssr, tss, rank) of the pinv least-squares fit of y (mpf list) on the columns (lists
    of mpf), the fit having a constant column. The pinv drops the singular values below
    `1e-15 * max` like both libraries (eigenvalues of the Gram matrix below `1e-30 * max`), so a
    rank-deficient design is solved as they do. `ess` is the sum of squares of the fitted values
    about their mean."""
    n, k = len(y), len(cols)
    G = mp.matrix(k, k)
    for i in range(k):
        for j in range(i, k):
            v = fdot_cols(cols[i], cols[j])
            G[i, j] = G[j, i] = v
    b = [fdot_cols(c, y) for c in cols]
    lam, Q = mp.eigsy(G)
    keep = [i for i in range(k) if lam[i] > mp.mpf(10) ** -30 * max(lam)]
    beta = [mp.mpf(0)] * k
    for i in keep:
        proj = mp.fsum(Q[j, i] * b[j] for j in range(k)) / lam[i]
        for j in range(k):
            beta[j] += Q[j, i] * proj
    fit = [mp.fdot((cols[j][i], beta[j]) for j in range(k)) for i in range(n)]
    ym = mp.fsum(y) / n
    fm = mp.fsum(fit) / n
    ess = mp.fsum((f - fm) ** 2 for f in fit)
    ssr = mp.fsum((a - f) ** 2 for a, f in zip(y, fit))
    tss = mp.fsum((a - ym) ** 2 for a in y)
    # the two ways to the explained sum of squares must agree far beyond double precision
    if abs((tss - ssr) - ess) > mp.mpf(10) ** -25 * tss:
        raise ArithmeticError("the Gram matrix lost too many digits")
    return ess, ssr, tss, len(keep)


def squares(resid):
    return [float(v) ** 2 for v in resid]  # rounded to doubles, as both libraries do


def reference(model, c):
    """(lm, fvalue, ess / tss) at 60 digits, or None when the case is not comparable."""
    inp, meta = c["input"], c["meta"]
    e = [float(v) for v in inp["resid"]]
    n = len(e)
    sq = [mp.mpf(v) for v in squares(e)]
    if model == "het_arch":
        maxlag = inp["nlags"] if inp["nlags"] is not None else min(10, n // 5)
        m = n - maxlag
        if not (1 <= maxlag < n) or inp["ddof"] > m or m - maxlag - 1 <= 0:
            return None  # statsmodels' own degenerate cases, gray in the generator
        y = sq[maxlag:]
        cols = [[mp.mpf(1)] * m] + [sq[maxlag - j:n - j] for j in range(1, maxlag + 1)]
        nobs_lm = m - inp["ddof"]
    else:
        X = [[mp.mpf(v) for v in row] for row in inp["exog"]]
        k = len(X[0])
        if model == "het_breuschpagan":
            y = sq
            if not inp["robust"]:
                mean = mp.fsum(y) / n
                y = [v / mean for v in y]
            cols = [[row[j] for row in X] for j in range(k)]
            nobs_lm = n
        else:  # het_white
            i0, i1 = np.triu_indices(k)
            cols = [[row[i] * row[j] for row in X] for i, j in zip(i0, i1)]
            y = sq
            nobs_lm = n
    ess, ssr, tss, rank = ols_sums(cols, y)
    dfm, dfr = rank - 1, len(y) - rank
    if tss == 0 or ess <= 0 or ssr <= 0 or dfm < 1 or dfr < 1:
        return None
    r2 = ess / tss
    fv = (ess / dfm) / (ssr / dfr)
    if model == "het_breuschpagan" and not inp["robust"]:
        lm = ess / 2
    else:
        lm = nobs_lm * r2
    return lm, fv, r2


def old_tol(model, c):
    """The tolerance of tests/differential/stats.rs before the floor (common.rs `cond2_tol`)."""
    def cond_tol(cond):
        return max(5e-14 * cond, 1e-7)

    def cond2_tol(cond):
        return max(4e-15 * cond * cond, cond_tol(cond))

    m = c["meta"]
    cond = float(m["cond"]) if m.get("cond") is not None else 1.0
    t = cond2_tol(cond * cond) if model == "het_white" else cond2_tol(cond)
    if model == "het_white":
        t = max(t, 10.0 * float(m.get("ref_spread") or 0.0))
    return float("inf") if t > 0.05 else t


def rel(x, ref):
    if ref == 0:  # het_arch with ddof equal to the observations: lm is exactly 0
        return 0.0 if float(x) == 0 else float("inf")
    return float(abs(mp.mpf(float(x)) - ref) / abs(ref))


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["het_breuschpagan", "het_white", "het_arch"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--rust", nargs="+", default=[], help="probe output, one file per case file")
    ap.add_argument("--tsv", help="write the per-case errors here")
    ap.add_argument("--from-tsv", nargs="+", help="report from files written by --tsv (no reference is computed)")
    a = ap.parse_args()
    assert len(a.files) == len(a.rust)
    rows, skipped = [], {"gray": 0, "sm_error": 0, "nonfinite": 0, "not comparable": 0, "rust err": 0}
    for fname in a.from_tsv or []:
        for r in csv.DictReader(open(fname), delimiter="\t"):
            rows.append((int(r["seed"]), int(r["index"]), r["kind"], float(r["unit"]), float(r["rust_lm"]), float(r["rust_f"]),
                         float(r["sm_lm"]), float(r["sm_f"]), float(r["old_tol"])))
    for path, rpath in zip(a.files, a.rust):
        rust = {}
        for line in open(rpath):
            i, lm, f = line.split()[:3]
            rust[int(i)] = (float(lm), float(f))
        for line in open(path):
            c = json.loads(line)
            ex = c["expected"]
            if c["meta"].get("gray"):
                skipped["gray"] += 1
                continue
            if ex is None:
                skipped["sm_error"] += 1
                continue
            sm = (float(ex["lm"]), float(ex["fvalue"]))
            if not all(np.isfinite(sm)):
                skipped["nonfinite"] += 1
                continue
            if c["index"] not in rust:
                skipped["rust err"] += 1
                continue
            try:
                ref = reference(a.model, c)
            except ArithmeticError:
                skipped["reference unreliable"] = skipped.get("reference unreliable", 0) + 1
                continue
            if ref is None:
                skipped["not comparable"] += 1
                continue
            lm, fv, r2 = ref
            unit = EPS / float(r2)
            if unit == 0:
                continue
            rl, rf = rust[c["index"]]
            rows.append((c["seed"], c["index"], c["kind"], unit, rel(rl, lm), rel(rf, fv), rel(sm[0], lm), rel(sm[1], fv),
                         old_tol(a.model, c)))
    print(f"{a.model}: {len(rows)} cases compared; skipped {skipped}")
    if a.tsv:
        with open(a.tsv, "w") as fh:
            fh.write("seed\tindex\tkind\tunit\trust_lm\trust_f\tsm_lm\tsm_f\told_tol\n")
            for r in rows:
                fh.write("\t".join(str(v) for v in r) + "\n")
    report(rows)
    return 0


def report(rows):
    units = np.array([r[3] for r in rows])
    otol = np.array([r[8] for r in rows])
    print(f"unit eps*tss/ess: max {units.max():.3g}; above 1e-9: {int((units > 1e-9).sum())}; "
          f"above 1e-8: {int((units > 1e-8).sum())}; above 1e-7: {int((units > 1e-7).sum())}")
    print(f"unit above old_tol: {int((units > otol).sum())} cases; old_tol infinite (> 5%, skipped): {int(np.isinf(otol).sum())}")
    fields = ((4, "ferrometrics lm"), (5, "ferrometrics fvalue"), (6, "statsmodels lm"), (7, "statsmodels fvalue"))
    # The error of a case is cancellation only where its unit is not small next to the error that
    # the condition number allows: unit above 1e-9 (R-squared below 2e-7) and an old tolerance
    # at most 1e-5 (condition numbers up to about 450). The floor has to cover these.
    regime = (units > 1e-9) & (otol <= 1e-5)
    print(f"cancellation regime (unit > 1e-9, old_tol <= 1e-5): {int(regime.sum())} cases")
    for col, name in fields:
        err = np.array([r[col] for r in rows])
        ratio = err / units
        over = err > otol
        line = (f"{name:20s} error above old_tol in {int(over.sum())} cases (error/unit max "
                f"{ratio[over].max() if over.any() else 0:.3g})")
        if regime.any():
            line += (f"; regime: error/unit max {ratio[regime].max():.3g}, p99 {pct(ratio[regime], 99):.3g}, "
                     f"p50 {pct(ratio[regime], 50):.3g}")
        print(line)
    both = np.concatenate([(np.array([r[col] for r in rows]) / units)[regime] for col in (4, 5)])
    both_sm = np.concatenate([(np.array([r[col] for r in rows]) / units)[regime] for col in (6, 7)])
    if regime.any():
        print(f"regime, lm and fvalue together: ferrometrics max {both.max():.3g} p99 {pct(both, 99):.3g}; "
              f"statsmodels max {both_sm.max():.3g} p99 {pct(both_sm, 99):.3g}")
    worst = sorted([r for r in rows if max(r[4:8]) > r[8]], key=lambda r: -max(r[4:8]) / r[3])[:6]
    for r in worst:
        print("worst beyond old_tol:", r[0], r[1], r[2], f"unit {r[3]:.3g} old_tol {r[8]:.3g}",
              [f"{v / r[3]:.2f}" for v in r[4:8]])


if __name__ == "__main__":
    sys.exit(main())
