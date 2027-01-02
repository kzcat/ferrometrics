"""Statistical tests: heteroskedasticity, Durbin-Watson, normality, VIF, t/z tests, ANOVA."""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats import diagnostic as dg
from statsmodels.stats import stattools as st
from statsmodels.stats import proportion as sp
from statsmodels.stats import weightstats as ws
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

import binom_roots
from common import (Skip, collect_fields, design_info, draw_column, draw_n, leverage_one, log_uniform_int,
                    make_design, run_sm)
from models.formula import frame_json
from models.regression import draw_p

ALTS = ["two-sided", "larger", "smaller"]


def draw_sample(rng, n):
    kind = str(rng.choice(["normal", "t3", "lognormal", "uniform", "int", "cauchy", "constant", "offset"],
                          p=[0.35, 0.12, 0.1, 0.1, 0.1, 0.03, 0.03, 0.17]))
    if kind == "constant":
        x = np.full(n, float(rng.normal()))
    elif kind == "offset":
        x = 1e6 + rng.normal(size=n)  # large mean, small spread: stresses one-pass formulas
    else:
        x = draw_column(rng, n, {"normal": "normal", "t3": "t3", "lognormal": "lognormal", "uniform": "uniform",
                                 "int": "int", "cauchy": "cauchy"}[kind])
    if rng.random() < 0.3:
        x = x * 10.0 ** rng.uniform(-6, 6)
    return x


def draw_resid_n(rng, lo=1):
    return draw_n(rng, 0, lo_extra=lo, hi=2000)


def fields(**getters):
    f, errs = collect_fields(getters)
    return f, errs


def build_simple(rng, index, which):
    """Single-vector statistics."""
    n = draw_resid_n(rng, 1)
    x = draw_sample(rng, n)
    inp = {"x": x}

    def go():
        if which == "durbin_watson":
            return {"dw": np.asarray(st.durbin_watson(x))}
        if which == "jarque_bera":
            jb, p, s, k = st.jarque_bera(x)
            return {"jb": np.asarray(jb), "pvalue": np.asarray(p), "skew": np.asarray(s), "kurtosis": np.asarray(k)}
        if which == "omni_normtest":
            k2, p = st.omni_normtest(x)
            return {"statistic": np.asarray(k2), "pvalue": np.asarray(p)}
        raise ValueError(which)

    expected, err = run_sm(go)
    divergence = None
    gray = bool(np.ptp(x) == 0)  # a constant series: moments are rounding noise (documented NaN in Rust)
    if which == "durbin_watson" and n < 2:
        divergence = "durbin_watson rejects fewer than 2 residuals (documented)"
    return {"kind": which, "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "gray": gray}, "divergence": divergence}


ZERO_VAR = "rejects a zero variance of the mean, all samples constant (documented)"


def constant(x):
    """All values equal: the exact variance is 0 (statsmodels returns rounding noise)."""
    return bool(np.ptp(x) == 0)


def build_ttest(rng, index):
    n1, n2 = draw_resid_n(rng, 2), draw_resid_n(rng, 2)
    n1, n2 = min(n1, 800), min(n2, 800)
    x1, x2 = draw_sample(rng, n1), draw_sample(rng, n2)
    if rng.random() < 0.5:
        x2 = x2 * float(10.0 ** rng.uniform(-1, 1))
    alt = str(rng.choice(ALTS))
    usevar = str(rng.choice(["pooled", "unequal"]))
    value = float(rng.choice([0.0, 0.0, float(rng.normal())]))
    inp = {"x1": x1, "x2": x2, "alternative": alt, "usevar": usevar, "value": value}

    def go():
        t, p, df = ws.ttest_ind(x1, x2, alternative=alt, usevar=usevar, value=value)
        return {"statistic": np.asarray(t), "pvalue": np.asarray(p), "df": np.asarray(df)}

    expected, err = run_sm(go)
    divergence = ZERO_VAR if constant(x1) and constant(x2) else None
    return {"kind": f"ttest_ind-{usevar}-{alt}", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n1": n1, "n2": n2}, "divergence": divergence}


def build_ztest(rng, index):
    n1 = min(draw_resid_n(rng, 1), 800)
    two = rng.random() < 0.5
    x1 = draw_sample(rng, n1)
    x2 = draw_sample(rng, min(draw_resid_n(rng, 1), 800)) if two else None
    alt = str(rng.choice(ALTS))
    usevar = str(rng.choice(["pooled", "unequal"]))
    value = float(rng.choice([0.0, 0.0, float(rng.normal())]))
    ddof = float(rng.choice([1.0, 1.0, 0.0, 2.0]))
    inp = {"x1": x1, "value": value, "alternative": alt, "usevar": usevar, "ddof": ddof}
    if two:
        inp["x2"] = x2

    def go():
        z, p = ws.ztest(x1, x2, value=value, alternative=alt, usevar=usevar, ddof=ddof)
        return {"statistic": np.asarray(z), "pvalue": np.asarray(p)}

    expected, err = run_sm(go)
    n2 = len(x2) if two else 0
    no_dof = ((not two and ddof >= n1) or (two and usevar == "pooled" and 2 * ddof >= n1 + n2)
              or (two and usevar == "unequal" and (ddof >= n1 or ddof >= n2)))
    divergence = "ztest rejects a ddof that leaves no degrees of freedom (documented)" if no_dof else None
    if divergence is None and constant(x1) and (not two or constant(x2)):
        # Every sample is constant, so the variance of the mean is exactly 0. numpy's
        # two-pass variance leaves rounding noise (z = 1.9e22 for seed 20261219, index 231).
        divergence = ZERO_VAR
    return {"kind": f"ztest-{'two' if two else 'one'}-{usevar}-{alt}", "input": inp, "expected": expected,
            "sm_error": err, "meta": {"n1": n1}, "divergence": divergence}


def design_for_tests(rng, with_const=True, n_hi=1500):
    p = max(2, draw_p(rng))
    n = draw_n(rng, p, hi=n_hi)
    X, tags = make_design(rng, n, p, const="explicit" if with_const else None,
                          collinear=str(rng.choice(["none", "none", "none", "near", "dup", "int"])),
                          scales=str(rng.choice(["unit", "mixed"], p=[0.7, 0.3])))
    return n, X, tags


def het_white_ref_spread(e, X):
    """How far statsmodels' own White test moves when the same input is presented differently:
    rows reversed, six fixed random row permutations, columns reversed. The largest relative range
    (max - min over the 9 runs, divided by the largest magnitude) of `lm` and `fvalue`, which
    measures the rounding noise of the reference on this input (its auxiliary regression is solved
    by `pinv` on the squares and cross products of the columns, a design that is far worse
    conditioned than `exog`). A fixed generator keeps the case a pure function of (seed, index).
    The nine presentations (and the seed 12345) are part of what `meta.ref_spread` means and of the
    evidence for the factor in tests/differential/stats.rs (findings/README.md (g)): changing them
    needs that evidence measured again. Returns None when a run raises or gives a non-finite
    value; the key is then left out of `meta` and the harness compares as strictly as before."""
    try:
        e, X = np.asarray(e, float), np.asarray(X, float)
        n = len(e)
        rng = np.random.default_rng(12345)
        perms = [np.arange(n)[::-1]] + [rng.permutation(n) for _ in range(6)]
        outs = [dg.het_white(e, X)] + [dg.het_white(e[p], X[p]) for p in perms] + [dg.het_white(e, X[:, ::-1])]
        spread = 0.0
        for k in (0, 2):  # lm, fvalue
            v = np.array([float(o[k]) for o in outs])
            if not np.all(np.isfinite(v)):
                return None
            top = np.abs(v).max()
            spread = max(spread, float((v.max() - v.min()) / top) if top > 0 else 0.0)
        return spread
    except Exception:
        return None


def build_het(rng, index, which):
    n, X, tags = design_for_tests(rng)
    k = X.shape[1]
    hetero = rng.random() < 0.5
    sd = 0.2 + np.abs(X[:, -1]) / (np.abs(X[:, -1]).max() or 1.0) if hetero else np.ones(n)
    kind = str(rng.choice(["normal", "t3", "normal"]))
    e = (rng.normal(size=n) if kind == "normal" else rng.standard_t(3, size=n)) * sd
    if rng.random() < 0.3:
        e = e * 10.0 ** rng.uniform(-4, 4)
    robust = bool(rng.random() < 0.5)
    inp = {"resid": e, "exog": X, "robust": robust}

    def go():
        if which == "het_breuschpagan":
            lm, lmp, f, fp = dg.het_breuschpagan(e, X, robust=robust)
        else:
            lm, lmp, f, fp = dg.het_white(e, X)
        return {"lm": np.asarray(lm), "lm_pvalue": np.asarray(lmp), "fvalue": np.asarray(f), "f_pvalue": np.asarray(fp)}

    expected, err = run_sm(go)
    info = design_info(X)
    meta = {"n": n, "p": k, "cond": info["cond"], "rank": info["rank"], "gray": info["gray"], **tags}
    if which == "het_white":
        # the auxiliary design has the squares and cross products: k (k + 1) / 2 columns, more than
        # nobs means a rank-deficient auxiliary regression whose statistics are not meaningful
        meta["gray"] = bool(meta["gray"] or info["rank"] < k or k * (k + 1) // 2 >= n)
        if expected is not None:
            spread = het_white_ref_spread(e, X)
            if spread is not None:
                meta["ref_spread"] = spread
    return {"kind": f"{which}-{'robust' if robust else 'classic'}", "input": inp, "expected": expected,
            "sm_error": err, "meta": meta}


# The floor below which `het_arch` of ferrometrics rejects a negative LM or F statistic, per row of the
# auxiliary regression (`NEGATIVE_STAT_TOL` in src/stats/diagnostic.rs): a negative statistic below it is
# the documented divergence of issue #141, not rounding noise of an R-squared that is 0.
ARCH_NEGATIVE_STAT = 1e-9


def arch_series(rng, n):
    """A residual series: white noise, heavy tails, ARCH(1), or a constant (all squares equal)."""
    kind = str(rng.choice(["normal", "t3", "arch", "cauchy", "constant", "zero_runs"],
                          p=[0.35, 0.2, 0.25, 0.05, 0.05, 0.1]))
    if kind == "constant":
        e = np.full(n, float(rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 3.0)))
    elif kind == "arch":
        a0, a1 = rng.uniform(0.1, 1.0), rng.uniform(0.0, 0.9)
        z = rng.normal(size=n)
        e = np.zeros(n)
        prev = 0.0
        for t in range(n):
            e[t] = np.sqrt(a0 + a1 * prev * prev) * z[t]
            prev = e[t]
    elif kind == "zero_runs":
        e = rng.normal(size=n) * (rng.random(n) < 0.7)
    else:
        e = draw_column(rng, n, {"normal": "normal", "t3": "t3", "cauchy": "cauchy"}[kind])
    if kind != "constant" and rng.random() < 0.3:
        e = e * 10.0 ** rng.uniform(-6, 6)
    return kind, e


def pow2_normalized(e):
    """`e` times the power of two that puts its largest absolute value in [1, 2), as `het_arch` of
    ferrometrics does before squaring (issue #143). `np.ldexp` is exact apart from results that are
    subnormal."""
    amax = float(np.max(np.abs(e))) if len(e) else 0.0
    if amax == 0.0 or not np.isfinite(amax):
        return e
    _, ex = np.frexp(amax)  # amax = mant * 2**ex with mant in [0.5, 1)
    return np.ldexp(e, 1 - int(ex))


def arch_aux_design(sq, maxlag):
    from statsmodels.tsa.tsatools import lagmat
    return np.c_[np.ones(len(sq) - maxlag), lagmat(sq[:, None], maxlag, trim="both")]


def build_het_arch(rng, index):
    n = int(draw_n(rng, 0, lo_extra=1, hi=1200))
    kind, e = arch_series(rng, n)
    r = rng.random()
    if r < 0.4:
        nlags = None
    elif r < 0.9:
        nlags = int(rng.integers(1, max(2, min(n - 1, 25)) + 1))
    else:
        nlags = int(rng.choice([0, 1, n - 1, n, n + 3]))
    ddof = 0 if rng.random() < 0.6 else int(rng.integers(0, 9))
    if kind != "constant" and rng.random() < 0.1:
        # Units far from 1 (issue #143): with the scales of `arch_series` alone, 2 of 4000 cases of
        # seeds 20270103, 20261227, 11 and 12 reach squares where the raw auxiliary design loses its
        # constant. 10 ** U(-150, 150) reaches it in most of these cases and overflows the squares
        # beyond about 1e154 (findings (z)). Drawn last, so the other cases keep their inputs.
        e = e * 10.0 ** rng.uniform(-150, 150)
    inp = {"resid": e, "nlags": nlags, "ddof": ddof}

    def go(series):
        def run():
            lm, lmp, f, fp = dg.het_arch(series, nlags=nlags, ddof=ddof)
            return {"lm": np.asarray(lm), "lm_pvalue": np.asarray(lmp), "fvalue": np.asarray(f),
                    "f_pvalue": np.asarray(fp)}
        return run

    expected, err = run_sm(go(e))
    maxlag = nlags if nlags is not None else min(10, n // 5)
    meta = {"n": n, "maxlag": maxlag, "series": kind, "gray": False}
    divergence = None
    if 1 <= maxlag < n:
        m = n - maxlag
        with np.errstate(over="ignore"):
            sq = e ** 2
        info = design_info(arch_aux_design(sq, maxlag))
        meta.update({"m": m, "cond": info["cond"], "rank": info["rank"], "gray": info["gray"]})
        en = pow2_normalized(e)
        sqn = en ** 2
        info_n = design_info(arch_aux_design(sqn, maxlag))
        if info["gray"] or info["rank"] < maxlag + 1:
            if not info_n["gray"] and info_n["rank"] == maxlag + 1:
                # The statistics do not depend on the scale of `resid`, but statsmodels squares the
                # raw series: its auxiliary regression loses the constant to the pinv cut-off when
                # the squares are about 1e16 times larger than it (or the lag columns when they are
                # 1e15 times smaller), or has its rank decided by rounding (the gray band), while
                # the series normalized to max |resid| in [1, 2) has a full-rank design. ferrometrics
                # fits the normalized series (issue #143); the reference is statsmodels on that same
                # series, and statsmodels' raw result is kept in `meta.sm_raw`. Findings (z).
                raw = {k: repr(float(v)) for k, v in expected.items()} if expected is not None else None
                meta.update({"sm_raw": raw, "sm_raw_error": err, "raw_rank": info["rank"],
                             "raw_gray": info["gray"], "raw_cond": info["cond"],
                             "cond": info_n["cond"], "rank": info_n["rank"], "gray": False,
                             "reference": "pow2_normalized"})
                expected, err = run_sm(go(en))
        if np.ptp(sqn[maxlag:]) == 0:
            # the squares are constant in the rows used: R-squared and F are 0/0 or rounding noise
            meta["gray"] = True
        if ddof > m:
            divergence = "het_arch rejects a ddof above the observations of the auxiliary regression (documented)"
        elif (not meta["gray"] and expected is not None
              and any(float(expected[k]) < -ARCH_NEGATIVE_STAT * m for k in ("lm", "fvalue"))):
            # A negative LM or F statistic outside the gray band: the auxiliary regression lost its
            # constant to the pinv cut-off even after the normalization above, and ferrometrics
            # returns its documented error (findings (b), issues #141 and #143).
            divergence = "het_arch rejects a negative LM or F statistic of a rank-deficient auxiliary regression (documented)"
    return {"kind": f"het_arch-{kind}", "input": inp, "expected": expected, "sm_error": err, "meta": meta,
            "divergence": divergence}


def reset_aug_design(X, y, power, test_type):
    """The augmented design of linear_reset, as statsmodels builds it (None when it raises)."""
    res = sm.OLS(y, X).fit()
    if test_type == "fitted":
        aug = np.asarray(res.fittedvalues)[:, None]
    else:
        binary = ((X == X.max(axis=0)) | (X == X.min(axis=0))).all(axis=0)
        if binary.all():
            return None
        aug = X[:, ~binary]
    powers = np.arange(2, power + 1) if isinstance(power, int) else np.asarray(power)
    return np.hstack([X] + [aug ** p for p in powers])


def build_linear_reset(rng, index):
    # Powers of the fitted values or of the columns make the augmented design ill-conditioned by
    # themselves, so most designs are well scaled and not collinear: the fields stay comparable.
    p = max(2, draw_p(rng))
    n = draw_n(rng, p, hi=800)
    X, tags = make_design(rng, n, p, const="explicit" if rng.random() < 0.8 else None,
                          collinear=str(rng.choice(["none", "none", "none", "none", "near", "dup", "int"])),
                          scales=str(rng.choice(["unit", "unit", "unit", "mixed"])))
    k = X.shape[1]
    beta = rng.normal(size=k)
    curv = float(rng.choice([0.0, 0.0, 0.3, 1.0]))
    sd = float(10.0 ** rng.uniform(-2, 1))
    y = X @ beta + curv * (X[:, -1] / (np.abs(X[:, -1]).max() or 1.0)) ** 2 * np.abs(X @ beta).max() + sd * rng.normal(size=n)
    r = rng.random()
    if r < 0.45:
        power = 3
    elif r < 0.6:
        power = int(rng.integers(2, 6))
    elif r < 0.95:
        power = [int(p) for p in rng.permutation(np.arange(2, 7))[: int(rng.integers(1, 4))]]
    else:
        power = [[2, 2], [1, 3], [], 1, 0][int(rng.integers(0, 5))]  # invalid: statsmodels raises
    test_type = str(rng.choice(["fitted", "exog"]))
    use_f = bool(rng.random() < 0.5)
    cov_type = str(rng.choice(["nonrobust", "HC0", "HC1", "HC2", "HC3", "HAC"], p=[0.3, 0.14, 0.14, 0.14, 0.14, 0.14]))
    inp = {"y": y, "exog": X, "power": power, "test_type": test_type, "use_f": use_f, "cov_type": cov_type}

    def go():
        res = sm.OLS(y, X).fit()
        kwargs = {"cov_kwargs": {"maxlags": 2}} if cov_type == "HAC" else {}
        t = dg.linear_reset(res, power=power, test_type=test_type, use_f=use_f, cov_type=cov_type, **kwargs)
        return {"statistic": np.asarray(t.statistic), "pvalue": np.asarray(t.pvalue),
                "df_num": np.asarray(t.df_num if use_f else t.df_denom),
                "df_denom": np.asarray(t.df_denom if use_f else 0.0)}

    expected, err = run_sm(go)
    meta = {"n": n, "p": k, "gray": False, **tags}
    divergence = None
    valid_power = isinstance(power, int) and power >= 2 or (isinstance(power, list) and len(power) > 0
                                                            and len(set(power)) == len(power) and min(power) >= 2)
    if expected is not None and valid_power:
        aug = reset_aug_design(X, y, power, test_type)
        if aug is not None:
            info = design_info(aug)
            meta.update({"cond": info["cond"], "rank": info["rank"], "cols": aug.shape[1],
                         "gray": bool(info["gray"] or info["rank"] < aug.shape[1])})
            if cov_type != "nonrobust":
                # An observation with leverage close to 1 has a rounding-noise residual and the
                # sandwich divides by (1 - h) or (1 - h)^2 (as in models/regression.py and anova
                # above). seed 2: index 57 (HC3, 1 - h = 1.4e-14, statistic 5% off), index 777
                # (HC2, 1 - h = 2.9e-9, 3e-4 off): a 60-digit computation (mpmath, the same
                # formulas) agrees with ferrometrics to 1e-10 and 1e-11 there, so statsmodels is the
                # one that lost the digits.
                Q, R = np.linalg.qr(aug)
                keep = np.abs(np.diag(R)) > 1e-12 * np.abs(R).max()
                h = np.sum(Q[:, keep] ** 2, axis=1)
                meta["max_leverage"] = float(h.max())
                if leverage_one(h.max(), info["cond"]):
                    meta["gray"] = True
                    meta["leverage1"] = True
            if aug.shape[1] > n:
                divergence = "linear_reset rejects an augmented design with more columns than observations (documented)"
            elif info["rank"] >= n:
                divergence = "linear_reset rejects a refit with no residual degrees of freedom (documented)"
    return {"kind": f"linear_reset-{test_type}-{cov_type}", "input": inp, "expected": expected, "sm_error": err,
            "meta": meta, "divergence": divergence}


def build_vif(rng, index):
    n, X, tags = design_for_tests(rng, n_hi=600)
    k = X.shape[1]
    idx = int(rng.integers(0, k))
    inp = {"exog": X, "exog_idx": idx}

    def go():
        return {"vif": np.asarray(variance_inflation_factor(X, idx))}

    expected, err = run_sm(go)
    info = design_info(X)
    return {"kind": "vif", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "p": k, "cond": info["cond"], "rank": info["rank"],
                     "gray": bool(info["gray"] or info["rank"] < k), **tags}}


def build_anova(rng, index):
    n = int(draw_n(rng, 4, hi=600))
    la, lb = int(rng.integers(2, 5)), int(rng.integers(2, 4))
    df = pd.DataFrame({
        "a": rng.choice([f"a{i}" for i in range(la)], size=n),
        "b": rng.choice([f"b{i}" for i in range(lb)], size=n),
        "x": rng.normal(size=n) * 10.0 ** rng.uniform(-1, 2),
        "z": rng.normal(size=n),
    })
    unbalanced = rng.random() < 0.5
    if unbalanced:
        keep = rng.random(n) < 0.8
        df = df[keep].reset_index(drop=True)
    n = len(df)
    if n < 6:
        raise Skip
    sum_coding = rng.random() < 0.5
    ca = "C(a, Sum)" if sum_coding else "C(a)"
    cb = "C(b, Sum)" if sum_coding else "C(b)"
    formula = str(rng.choice([f"y ~ {ca} + {cb}", f"y ~ {ca} * {cb}", f"y ~ {ca} + x", f"y ~ {ca} + {cb} + x + z",
                              f"y ~ {ca} * {cb} + x", f"y ~ x + z", f"y ~ {ca}"]))
    beta = rng.normal(size=4)
    eff = {a: float(rng.normal()) for a in df["a"].unique()}
    df["y"] = df["a"].map(eff) + beta[0] * df["x"] + beta[1] * df["z"] + rng.normal(size=n) * float(10.0 ** rng.uniform(-1, 1))
    typ = int(rng.choice([1, 2, 3]))
    robust = [None, None, "hc0", "hc1", "hc2", "hc3"][int(rng.integers(0, 6))] if typ != 1 else None

    def go():
        res = smf.ols(formula, df).fit()
        di = res.model.data.design_info
        terms, intercept = [], None
        for t in di.terms:
            sl = di.slice(t)
            entry = {"name": t.name(), "columns": list(range(sl.start, sl.stop)), "factors": [f.name() for f in t.factors]}
            if t.name() == "Intercept":
                intercept = entry
            else:
                terms.append(entry)
        tab = anova_lm(res, typ=typ, robust=robust) if robust else anova_lm(res, typ=typ)
        names = ([intercept["name"]] if (typ == 3 and intercept) else []) + [t["name"] for t in terms] + ["Residual"]
        rows = []
        for nm in names:
            rows.append([float(tab.loc[nm, "df"]), float(tab.loc[nm, "sum_sq"]),
                         float(tab.loc[nm, "F"]), float(tab.loc[nm, "PR(>F)"])])
        holder["terms"], holder["intercept"], holder["x"], holder["y"] = terms, intercept, np.asarray(res.model.exog), np.asarray(res.model.endog)
        holder["names"] = names
        # The same table is the reference of anova_lm_results, which reads the terms from
        # the design of the formula fit instead of the lists above.
        return {"table": np.asarray(rows), "table_formula": np.asarray(rows)}

    holder = {}
    expected, err = run_sm(go)
    if err is not None or not holder:
        return {"kind": f"anova{typ}", "input": {"formula": formula, "typ": typ}, "expected": None, "sm_error": err,
                "meta": {"n": n, "gray": True}}
    X = holder["x"]
    info = design_info(X)
    inp = {"x": X, "y": holder["y"], "terms": holder["terms"], "intercept": holder["intercept"], "typ": typ,
           "robust": robust, "names": holder["names"], "formula": formula, "columns": frame_json(df)}
    meta = {"n": n, "p": X.shape[1], "cond": info["cond"], "rank": info["rank"], "gray": info["gray"],
            "formula": formula, "unbalanced": unbalanced}
    if robust:
        Q, R = np.linalg.qr(X)
        keep = np.abs(np.diag(R)) > 1e-12 * np.abs(R).max()
        h = np.sum(Q[:, keep] ** 2, axis=1)
        meta["max_leverage"] = float(h.max())
        if leverage_one(h.max(), info["cond"]):
            meta["gray"] = True  # leverage 1: rounding-noise residual, HC2/HC3 infinite in theory
            meta["leverage1"] = True
    if n - X.shape[1] <= 2 and (robust or typ != 1):
        meta["gray"] = True  # one or two residual degrees of freedom: leverages near 1, F tests on the edge
    return {"kind": f"anova{typ}" + (f"-{robust}" if robust else ""), "input": inp, "expected": expected,
            "sm_error": err, "meta": meta}

CONFINT_METHODS = ["normal", "agresti_coull", "beta", "wilson", "jeffreys", "binom_test"]
# ferrometrics rejects what statsmodels turns into NaN or accepts without a check.
BAD_ALPHA = "alpha outside (0, 1) is rejected (documented)"
BAD_COUNT = "count outside [0, nobs] or nobs <= 0 is rejected (documented)"


def draw_proportion_sample(rng, hi):
    """(count, nobs) for a binomial proportion: sizes from 1 to `hi` on a log scale, and counts
    at the boundaries and next to them as often as in the middle."""
    nobs = log_uniform_int(rng, 1, hi)
    kind = str(rng.choice(["mid", "zero", "all", "one", "all_but_one", "rare", "common"],
                          p=[0.35, 0.1, 0.1, 0.1, 0.1, 0.125, 0.125]))
    if kind == "zero":
        count = 0
    elif kind == "all":
        count = nobs
    elif kind == "one":
        count = min(1, nobs)
    elif kind == "all_but_one":
        count = max(nobs - 1, 0)
    elif kind in ("rare", "common"):
        p = 10.0 ** rng.uniform(-6, -1)
        count = int(np.clip(rng.binomial(nobs, p if kind == "rare" else 1 - p), 0, nobs))
    else:
        count = int(rng.integers(0, nobs + 1))
    return count, nobs


def draw_alpha(rng):
    kind = str(rng.choice(["usual", "log", "uniform"], p=[0.5, 0.3, 0.2]))
    if kind == "usual":
        return float(rng.choice([0.5, 0.2, 0.1, 0.05, 0.01, 0.001, 1e-6]))
    if kind == "log":
        return float(10.0 ** rng.uniform(-8, -0.1))
    return float(rng.uniform(0.01, 0.99))


def build_proportion_confint(rng, index):
    method = str(rng.choice(CONFINT_METHODS, p=[0.12, 0.12, 0.2, 0.12, 0.12, 0.32]))
    count, nobs = draw_proportion_sample(rng, 1_000_000)
    alpha = draw_alpha(rng)
    # Fractional counts and sizes: every method but binom_test takes them.
    if method != "binom_test" and rng.random() < 0.2:
        nobs = float(nobs) + float(rng.uniform(0.0, 1.0))
        count = min(float(count) + float(rng.uniform(0.0, 1.0)), nobs)
    bad = None
    if rng.random() < 0.04:
        bad = str(rng.choice(["count_high", "count_low", "nobs_zero", "alpha_low", "alpha_high"]))
        if bad == "count_high":
            count = nobs + int(rng.integers(1, 5))
        elif bad == "count_low":
            count = -int(rng.integers(1, 5))
        elif bad == "nobs_zero":
            nobs = 0
        elif bad == "alpha_low":
            alpha = float(rng.choice([0.0, -0.1]))
        else:
            alpha = float(rng.choice([1.0, 1.5]))
    inp = {"count": count, "nobs": nobs, "alpha": alpha, "method": method}
    meta = {"count": count, "nobs": nobs}

    def go():
        if method == "binom_test":
            # statsmodels' result, and the other results of its algorithm where the sign of the
            # p-value at the root of brentq is rounding noise: see tools/binom_roots.py
            lo, up, low_alt, upp_alt = binom_roots.alternatives(count, nobs, alpha)
            if low_alt:
                meta["low_alt"] = low_alt
            if upp_alt:
                meta["upp_alt"] = upp_alt
            if 0.0 < min(v for v in (lo, up) if v > 0.0) < 1e-4:
                # brentq's absolute tolerance 2e-12 is relative 2e-8 or worse for such a limit:
                # measure how far statsmodels' own limits move with it (findings/README.md (i))
                meta["ref_spread"] = binom_roots.xtol_spread(count, nobs, alpha, lo, up)
        else:
            lo, up = sp.proportion_confint(count, nobs, alpha=alpha, method=method)
        return {"low": np.asarray(lo), "upp": np.asarray(up)}

    expected, err = run_sm(go)
    divergence = None
    if bad is not None and bad.startswith("alpha"):
        divergence = BAD_ALPHA
    elif bad is not None:
        divergence = BAD_COUNT
    elif method in ("beta", "jeffreys") and nobs > 2 ** 53:
        divergence = "nobs above 2^53 is rejected for the beta methods (documented)"
    return {"kind": f"proportion_confint-{method}", "input": inp, "expected": expected, "sm_error": err,
            "meta": meta, "divergence": divergence}


def build_proportions_ztest(rng, index):
    two = rng.random() < 0.6
    k = 2 if two else 1
    nobs = [log_uniform_int(rng, 1, 2_000_000) for _ in range(k)]
    count = []
    for n in nobs:
        kind = str(rng.choice(["mid", "zero", "all", "p"], p=[0.3, 0.07, 0.07, 0.56]))
        if kind == "zero":
            c = 0
        elif kind == "all":
            c = n
        elif kind == "mid":
            c = int(rng.integers(0, n + 1))
        else:
            c = int(rng.binomial(n, float(rng.beta(2, 5))))
        count.append(c)
    shared = two and rng.random() < 0.15  # a single nobs for both samples
    if shared:
        count = [min(c, nobs[0]) for c in count]
        nobs = nobs[:1]
    if rng.random() < 0.15:  # fractional counts and sizes
        count = [float(c) * float(rng.uniform(0.3, 1.0)) for c in count]
    alt = str(rng.choice(ALTS))
    value = None if (two and rng.random() < 0.4) else float(rng.choice([0.0, float(rng.uniform(-0.3, 0.6)), 0.5]))
    if not two and value is None:
        value = 0.5
    prop_var = None
    pv_kind = str(rng.choice(["none", "none", "valid", "bad"], p=[0.4, 0.3, 0.27, 0.03]))
    if pv_kind == "valid":
        prop_var = float(rng.uniform(0.01, 0.99))
    elif pv_kind == "bad":
        prop_var = float(rng.choice([0.0, 1.0, 1.5]))
    inp = {"count": count, "nobs": nobs, "value": value, "alternative": alt, "prop_var": prop_var}

    def go():
        c = count[0] if len(count) == 1 else np.array(count)
        n = nobs[0] if len(nobs) == 1 and len(count) == 1 else np.array(nobs)
        z, p = sp.proportions_ztest(c, n, value=value, alternative=alt,
                                    prop_var=False if prop_var is None else prop_var)
        return {"statistic": np.asarray(z), "pvalue": np.asarray(p)}

    expected, err = run_sm(go)
    nobs_all = nobs * len(count) if len(nobs) == 1 else nobs
    divergence = None
    pooled = sum(count) / sum(nobs_all)
    if prop_var is not None and not (0.0 < prop_var < 1.0):
        divergence = "prop_var outside (0, 1) is rejected (documented)"
    elif prop_var is None and pooled in (0.0, 1.0):
        divergence = "a variance of zero (pooled proportion 0 or 1) is rejected (documented)"
    return {"kind": f"proportions_ztest-{'two' if two else 'one'}-{alt}", "input": inp, "expected": expected,
            "sm_error": err, "meta": {}, "divergence": divergence}


MT_METHODS = ["bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel", "fdr_bh", "fdr_by",
              "fdr_tsbh", "fdr_tsbky", "fdr_gbs"]
MT_ALIASES = {"bonferroni": ["b", "bonf"], "sidak": ["s"], "holm-sidak": ["hs"], "holm": ["h"],
              "simes-hochberg": ["sh"], "hommel": ["ho"], "fdr_bh": ["fdr_i", "fdrp"], "fdr_by": ["fdr_n", "fdrcorr"],
              "fdr_tsbh": ["fdr_2sbh"], "fdr_tsbky": ["fdr_2sbky", "fdr_twostage"], "fdr_gbs": []}
# maxiter of the two-stage methods: the default, a single stage, a few iterations, full iteration (-1),
# the negative values that statsmodels treats as 0 (an empty range) and one larger than the number of
# p-values. The other methods ignore it, and are given it too.
MT_MAXITERS = [1, 1, 1, 0, 2, 3, 5, -1, -1, -2, -7, 1000]


def draw_pvalues(rng, n):
    """A family of p-values: nulls, a few real effects, ties, exact 0 and 1, tiny values."""
    kind = str(rng.choice(["uniform", "mixture", "rounded", "tiny", "extremes", "constant", "dense"],
                          p=[0.2, 0.3, 0.15, 0.1, 0.1, 0.05, 0.1]))
    if kind == "uniform":
        p = rng.uniform(size=n)
    elif kind == "mixture":
        k = int(rng.integers(0, n + 1))
        p = np.concatenate([rng.beta(0.1, 30, size=k), rng.uniform(size=n - k)])
    elif kind == "rounded":  # ties, also on the thresholds alpha / n of the procedures
        p = np.round(rng.uniform(0, 0.2, size=n), int(rng.integers(1, 4)))
    elif kind == "tiny":
        p = 10.0 ** rng.uniform(-300, -1, size=n)
    elif kind == "extremes":
        p = rng.choice([0.0, 1.0, 0.5, 1e-12, 1 - 1e-12], size=n)
    elif kind == "constant":
        p = np.full(n, float(rng.choice([0.0, 0.01, 0.2, 1.0])))
    else:  # dense: many values just below the Bonferroni threshold
        p = rng.uniform(0, 0.1, size=n)
    return rng.permutation(np.clip(p, 0.0, 1.0)), kind


def build_multipletests(rng, index):
    n = 0 if rng.random() < 0.01 else draw_n(rng, 0, lo_extra=1, hi=300)  # empty: statsmodels raises
    p, pkind = draw_pvalues(rng, n)
    method = str(rng.choice(MT_METHODS))
    spelling = method
    if rng.random() < 0.3:
        spelling = str(rng.choice([method] + MT_ALIASES[method]))
    if rng.random() < 0.2:
        spelling = spelling.upper()
    alpha = float(rng.choice([0.05, 0.05, 0.01, 0.1, float(rng.uniform(0.001, 0.6))]))
    is_sorted = bool(rng.random() < 0.3)
    returnsorted = bool(rng.random() < 0.3)
    if is_sorted:
        p = np.sort(p)
    divergence = None
    # Input that statsmodels computes with and ferrometrics rejects (documented).
    bad = rng.random()
    if bad < 0.03 and n > 0:
        p = p.copy()
        p[int(rng.integers(0, n))] = float(rng.choice([np.nan, -0.1, 1.5, np.inf]))
        divergence = "multipletests rejects a p-value that is NaN or outside [0, 1] (documented)"
    elif bad < 0.06:
        alpha = float(rng.choice([0.0, 1.0, -0.1, 1.5, np.nan]))
        divergence = "multipletests rejects an alpha outside (0, 1) (documented)"
    elif bad < 0.09 and n > 1 and not np.all(p == p[0]):
        p = p[np.argsort(-p, kind="stable")]  # descending: not sorted unless all equal
        is_sorted = True
        divergence = "multipletests rejects is_sorted=True for p-values not in ascending order (documented)"
    maxiter = int(rng.choice(MT_MAXITERS))
    inp = {"pvals": p, "alpha": alpha, "method": spelling, "maxiter": maxiter, "is_sorted": is_sorted,
           "returnsorted": returnsorted}

    def go():
        reject, corrected, a_sidak, a_bonf = multipletests(
            p, alpha=alpha, method=spelling, maxiter=maxiter, is_sorted=is_sorted, returnsorted=returnsorted)
        return {"reject": reject.astype(float), "pvals_corrected": corrected,
                "alphac_sidak": np.asarray(a_sidak), "alphac_bonf": np.asarray(a_bonf)}

    expected, err = run_sm(go)
    return {"kind": f"multipletests-{method}", "input": inp, "expected": expected, "sm_error": err,
            "meta": {"n": n, "pvals": pkind, "maxiter": maxiter}, "divergence": divergence}


# ---------------------------------------------------------------- constraints (patsy)
CONSTRAINT_NAMES = ["x1", "x2", "x3", "x10", "a", "b", "aa", "const", "Intercept", "C(g)[T.b]", "C(g)[T.c]",
                    "C(h, Sum)[S.B]", "I(x ** 2)", "np.log(x)", "x1:x2", "x1 + x2", "a[1,1]", "2x", "1", "+a",
                    "-b", "a b", "(a)", "e", "\u00e9"]
CONSTRAINT_NUMBERS = ["0", "1", "2", "3", "10", "0.5", ".25", "1e-2", "3.", "1E3", "2.5e+1", "007", "1e400", "0.1"]
CONSTRAINT_JUNK = list("(),=+-*/ @.e1x'\"$;[]\t") + ["\u00e9", "\n", "**", "==", "= =", ",,"]


def random_expr(rng, names, depth=0):
    r = rng.random()
    if depth >= 3 or r < 0.35:
        return str(rng.choice(names)) if rng.random() < 0.75 else str(rng.choice(CONSTRAINT_NUMBERS))
    if r < 0.45:
        return str(rng.choice(["-", "+"])) + random_expr(rng, names, depth + 1)
    if r < 0.6:
        return "(" + random_expr(rng, names, depth + 1) + ")"
    op = str(rng.choice(["+", "-", "*", "/", "+", "-", "*"]))
    sp = " " if rng.random() < 0.7 else ""
    return f"{random_expr(rng, names, depth + 1)}{sp}{op}{sp}{random_expr(rng, names, depth + 1)}"


def random_linear(rng, names):
    """A linear expression that mentions at least one parameter: `2 * x1 - x2 / 4 + 3`, sometimes in parentheses."""
    terms = []
    for _ in range(int(rng.integers(1, 4))):
        t = str(rng.choice(names))
        r = rng.random()
        if r < 0.3:
            t = f"{rng.choice(CONSTRAINT_NUMBERS)} * {t}"
        elif r < 0.4:
            t = f"{t} / {rng.choice(['2', '4', '0.5'])}"
        elif r < 0.5:
            t = "-" + t
        terms.append(t)
    s = ""
    for i, t in enumerate(terms):
        s += t if i == 0 else f" {rng.choice(['+', '-'])} {t}"
    if rng.random() < 0.15:
        s += f" + {rng.choice(CONSTRAINT_NUMBERS)}"
    if rng.random() < 0.2:
        s = f"({s})"
    return s


def random_constraint_string(rng, names):
    parts = []
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.15:  # anything the grammar allows, including the evaluation errors
            n_eq = int(rng.choice([0, 1, 1, 1, 2]))
            parts.append(" = ".join(random_expr(rng, names) for _ in range(n_eq + 1)))
            continue
        lhs = random_linear(rng, names)
        r = rng.random()
        if r < 0.15:
            parts.append(lhs)
        elif r < 0.65:
            parts.append(f"{lhs} = {rng.choice(CONSTRAINT_NUMBERS)}")
        elif r < 0.9:
            parts.append(f"{lhs} = {random_linear(rng, names)}")
        else:
            parts.append(f"{lhs} = {random_linear(rng, names)} = {rng.choice(CONSTRAINT_NUMBERS)}")
    s = str(rng.choice([", ", ",", " , "])).join(parts)
    if rng.random() < 0.08:
        s = "(" + s + ")"
    if rng.random() < 0.2:  # damage it
        for _ in range(int(rng.integers(1, 3))):
            i = int(rng.integers(0, len(s) + 1))
            what = int(rng.integers(0, 3))
            if what == 0 and s:
                s = s[:i] + s[i + 1:]
            elif what == 1:
                s = s[:i] + str(rng.choice(CONSTRAINT_JUNK)) + s[i:]
            elif s:
                s = s[:i] + str(rng.choice(CONSTRAINT_JUNK)) + s[i + 1:]
    return s


def build_constraint(rng, index):
    """`DesignInfo(names).linear_constraint(obj)`: random strings, lists, dictionaries and tuples."""
    k = int(rng.integers(1, 7))
    pool = CONSTRAINT_NAMES[:12] if rng.random() < 0.7 else CONSTRAINT_NAMES
    names = [str(n) for n in rng.choice(pool, size=min(k, len(pool)), replace=False)]
    k = len(names)
    r = rng.random()
    if r < 0.78:
        obj = random_constraint_string(rng, names)
        spec = {"kind": "str", "value": obj}
    elif r < 0.86:
        obj = [random_constraint_string(rng, names) for _ in range(int(rng.integers(1, 4)))]
        spec = {"kind": "strs", "value": obj}
    elif r < 0.94:
        obj, items = {}, []
        for _ in range(int(rng.integers(0, 4))):
            key = str(rng.choice(names)) if rng.random() < 0.6 else int(rng.integers(-k - 1, k + 1))
            if key in obj:
                continue
            obj[key] = float(rng.choice([0.0, 1.0, -2.5, 1e-3, 7.0]))
            items.append([key, obj[key]])
        spec = {"kind": "dict", "items": items}
    else:
        rows = int(rng.integers(0, 4))
        cols = max(0, k + int(rng.choice([0, 0, 0, 0, 1, -1])))
        R = rng.integers(-2, 3, size=(rows, cols)).astype(float)
        q = rng.normal(size=int(rng.choice([rows, rows, 1]))).round(3)
        scalar = len(q) == 1 and rng.random() < 0.5
        if rng.random() < 0.4:
            obj, spec = R, {"kind": "matrix", "shape": [rows, cols], "r": R.tolist()}
        else:
            obj = (R, float(q[0]) if scalar else q)
            spec = {"kind": "tuple", "shape": [rows, cols], "r": R.tolist(), "q": q.tolist(), "q_scalar": scalar}
    inp = {"names": names, "constraint": spec}

    def go():
        lc = patsy.DesignInfo(names).linear_constraint(obj)
        return {"ok": np.asarray(1.0), "r": lc.coefs, "q": lc.constants.ravel()}

    expected, err = run_sm(go)
    if expected is None:  # patsy raised: Rust must return an error too
        expected = {"ok": np.asarray(0.0)}
    return {"kind": spec["kind"], "input": inp, "expected": expected, "sm_error": None,
            "meta": {"patsy_error": err, "k": k}}


MODELS = {
    "durbin_watson": lambda rng, i: build_simple(rng, i, "durbin_watson"),
    "jarque_bera": lambda rng, i: build_simple(rng, i, "jarque_bera"),
    "omni_normtest": lambda rng, i: build_simple(rng, i, "omni_normtest"),
    "ttest_ind": build_ttest,
    "ztest": build_ztest,
    "proportion_confint": build_proportion_confint,
    "proportions_ztest": build_proportions_ztest,
    "het_breuschpagan": lambda rng, i: build_het(rng, i, "het_breuschpagan"),
    "het_white": lambda rng, i: build_het(rng, i, "het_white"),
    "het_arch": build_het_arch,
    "linear_reset": build_linear_reset,
    "vif": build_vif,
    "anova": build_anova,
    "multipletests": build_multipletests,
    "constraint": build_constraint,
}
