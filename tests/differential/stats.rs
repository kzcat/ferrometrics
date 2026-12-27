//! Diagnostics and tests: Breusch-Pagan, White, Durbin-Watson, Jarque-Bera, omnibus, VIF,
//! t and z tests, ANOVA.

use ferrometrics::Error;
use ferrometrics::formula::ols;
use ferrometrics::regression::CovType;
use ferrometrics::stats::Alternative;
use ferrometrics::stats::anova::{
    AnovaTerm, AnovaType, anova_lm, anova_lm_results, anova_lm_robust,
};
use ferrometrics::stats::contrast::{Constraint, ConstraintKey, linear_constraint};
use ferrometrics::stats::diagnostic::{
    HetTestResult, ResetPower, ResetTestType, het_arch, het_breuschpagan, het_white, linear_reset,
};
use ferrometrics::stats::multitest::{MultiTestMethod, multipletests_with_maxiter};
use ferrometrics::stats::outliers_influence::variance_inflation_factor;
use ferrometrics::stats::proportion::{ConfintMethod, proportion_confint, proportions_ztest};
use ferrometrics::stats::stattools::{durbin_watson, jarque_bera, omni_normtest};
use ferrometrics::stats::weightstats::{UseVar, ttest_ind, ztest};
use serde_json::Value;

use super::common::{
    Case, Handler, Out, TOL, clamp_tol, cond_tol, cond2_tol, flatten, max_abs, parse_f64,
};

pub const HANDLERS: &[(&str, Handler)] = &[
    ("durbin_watson", dw),
    ("jarque_bera", jb),
    ("omni_normtest", omni),
    ("ttest_ind", ttest),
    ("ztest", ztest_h),
    ("proportion_confint", prop_confint),
    ("proportions_ztest", prop_ztest),
    ("het_breuschpagan", bp),
    ("het_white", white),
    ("het_arch", arch),
    ("linear_reset", reset),
    ("vif", vif),
    ("anova", anova),
    ("multipletests", multipletests_h),
    ("constraint", constraint_h),
];

/// Quantities computed from sums of squares about the mean: the relative error of a
/// one-pass formula grows like `eps * (mean / sd)^2`, so for data with a large mean the
/// two implementations are only comparable to `TOL * (1 + (|mean| / sd)^2)`.
fn centering_tol(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    if sd > 0.0 {
        (TOL * (1.0 + (mean / sd).powi(2))).min(0.5)
    } else {
        TOL
    }
}

fn dw(c: &Case) -> Result<Out, Error> {
    let x = c.dvec("x");
    let tol = centering_tol(x.as_slice()).max(TOL);
    let mut o = Out::new();
    o.scalar("dw", durbin_watson(&x)?, tol);
    Ok(o)
}

fn jb(c: &Case) -> Result<Out, Error> {
    let x = c.dvec("x");
    let tol = clamp_tol(centering_tol(x.as_slice()).max(TOL) * 10.0);
    let r = jarque_bera(&x)?;
    let mut o = Out::new();
    // The p-value of a chi-squared with 2 df is exp(-jb / 2): relative error * (1 + jb / 2).
    o.scalar("jb", r.jb, tol)
        .push_abs(
            "pvalue",
            [r.pvalue],
            clamp_tol(tol * (1.0 + r.jb / 2.0)),
            1e-300,
        )
        // Skewness is dimensionless and exactly 0 for n = 2 (and for symmetric
        // samples), where both sides only carry rounding noise: compare it with
        // an absolute floor equal to the relative tolerance (seed 20261219 had
        // 7 such n = 2 cases failing on a relative comparison).
        .push_abs("skew", [r.skew], tol, tol)
        .scalar("kurtosis", r.kurtosis, tol);
    Ok(o)
}

fn omni(c: &Case) -> Result<Out, Error> {
    let x = c.dvec("x");
    let tol = clamp_tol(centering_tol(x.as_slice()).max(TOL) * 10.0);
    let (k2, p) = omni_normtest(&x)?;
    let mut o = Out::new();
    o.scalar("statistic", k2, tol).push_abs(
        "pvalue",
        [p],
        clamp_tol(tol * (1.0 + k2.abs() / 2.0)),
        1e-300,
    );
    Ok(o)
}

fn alt(c: &Case) -> Alternative {
    match c.str("alternative") {
        "two-sided" => Alternative::TwoSided,
        "larger" => Alternative::Larger,
        "smaller" => Alternative::Smaller,
        o => panic!("alternative {o}"),
    }
}

fn usevar(c: &Case) -> UseVar {
    match c.str("usevar") {
        "pooled" => UseVar::Pooled,
        _ => UseVar::Unequal,
    }
}

fn ttest(c: &Case) -> Result<Out, Error> {
    let (x1, x2) = (c.dvec("x1"), c.dvec("x2"));
    let tol = clamp_tol(
        centering_tol(x1.as_slice())
            .max(centering_tol(x2.as_slice()))
            .max(TOL),
    );
    let r = ttest_ind(&x1, &x2, alt(c), usevar(c), c.f64("value"))?;
    let mut o = Out::new();
    o.scalar("statistic", r.statistic, tol)
        .push_abs(
            "pvalue",
            [r.pvalue],
            clamp_tol(tol * (1.0 + r.statistic * r.statistic)),
            1e-300,
        )
        .scalar("df", r.df, tol);
    Ok(o)
}

fn ztest_h(c: &Case) -> Result<Out, Error> {
    let x1 = c.dvec("x1");
    let x2 = c.has("x2").then(|| c.dvec("x2"));
    let mut tol = centering_tol(x1.as_slice());
    if let Some(x2) = &x2 {
        tol = tol.max(centering_tol(x2.as_slice()));
    }
    let tol = clamp_tol(tol.max(TOL));
    let r = ztest(
        &x1,
        x2.as_ref(),
        c.f64("value"),
        alt(c),
        usevar(c),
        c.f64("ddof"),
    )?;
    let mut o = Out::new();
    o.scalar("statistic", r.statistic, tol).push_abs(
        "pvalue",
        [r.pvalue],
        clamp_tol(tol * (1.0 + r.statistic * r.statistic)),
        1e-300,
    );
    Ok(o)
}

/// Factor between the spread of statsmodels' White test under reordering and the tolerance.
/// In 1,730 well-posed cases the error of statsmodels against a 60-digit reference was at most
/// 1.4 times the spread measured on the same machine (215 cases above 1e-12); another machine
/// gave 4 times it in the case that led here (findings/README.md (g)). Ten leaves room for a
/// machine that is further off than the one machine seen; a real error in `lm` or `fvalue` is
/// many orders of magnitude above these tolerances, so a looser factor costs no sensitivity.
/// A case without `ref_spread` (the measurement failed) is compared as strictly as before.
const REF_SPREAD_FACTOR: f64 = 10.0;

/// The three tests that regress the squared residuals (or the squares of a series) on an
/// auxiliary design and report `lm` and `fvalue` of that regression.
#[derive(Clone, Copy, PartialEq)]
enum Het {
    BreuschPagan,
    White,
    Arch,
}

/// Factors between `eps * tss / ess` and the tolerance of the Breusch-Pagan and ARCH tests: both
/// libraries compute the explained sum of squares of the auxiliary regression as the difference
/// `centered_tss - ssr` (or `lm = nobs * (1 - ssr / tss)`) of two numbers that agree in all but
/// the digits of `ess`, so `lm` and `fvalue` carry a relative error of about
/// `eps * tss / ess = eps / R^2` that the condition number of the design does not predict
/// (seed 20261227, index 285: R^2 2.1e-10, 1.1e-6 off the truth on one side and 0.9e-6 on the
/// other; findings/README.md (t)).
///
/// Measured against a 50-digit reference (`tools/differential/het_ess_ref.py`) over 9,800
/// Breusch-Pagan, 6,100 ARCH and 240 White cases of the generator plus cases made to have a tiny
/// R^2 (`tools/differential/het_ess_stress.py`), in units of `eps * tss / ess`. Where the
/// cancellation matters (R^2 below 2e-7 and a condition number small enough for an old tolerance
/// of at most 1e-5), the largest error of ferrometrics was 7.7 for Breusch-Pagan (261 cases,
/// 99th percentile 3.6; statsmodels at most 3.4) and 12.6 for ARCH (873 cases, 99th percentile
/// 8.8; statsmodels at most 3.5). The factors are ten times that, rounded. A real error in these
/// statistics is many orders of magnitude above the floors they give; the floor passes 5% only
/// for an R^2 below 3.6e-13 (Breusch-Pagan) or 5.8e-13 (ARCH), where the field is skipped as for any
/// tolerance above `MAX_TOL`. White's test has no floor: no error beyond its old tolerance was
/// found.
const BP_ESS_FACTOR: f64 = 80.0;
const ARCH_ESS_FACTOR: f64 = 130.0;

/// R-squared of the auxiliary regression of Breusch-Pagan from ferrometrics' `lm`: `lm / nobs` of
/// the robust test, `ess / tss = 2 lm / tss` of the classic one with `tss` the centered sum of
/// squares of the squared residuals divided by their mean.
fn bp_r2(c: &Case, lm: f64) -> f64 {
    let e = c.vec("resid");
    let n = e.len() as f64;
    if c.bool("robust") {
        return lm / n;
    }
    let y: Vec<f64> = e.iter().map(|r| r * r).collect();
    let mean = y.iter().sum::<f64>() / n;
    let y: Vec<f64> = y.iter().map(|v| v / mean).collect();
    let ymean = y.iter().sum::<f64>() / n;
    let tss: f64 = y.iter().map(|v| (v - ymean).powi(2)).sum();
    2.0 * lm / tss
}

/// R-squared of the auxiliary regression of ARCH from ferrometrics' `fvalue` (`lm` also has
/// `ddof` in it): `F = R^2 / (1 - R^2) * df_resid / df_model`.
fn arch_r2(c: &Case, fvalue: f64) -> f64 {
    let n = c.vec("resid").len();
    let maxlag = c.opt_usize("nlags").unwrap_or_else(|| (n / 5).min(10));
    let dfr = n as f64 - 2.0 * maxlag as f64 - 1.0;
    let r = fvalue * maxlag as f64 / dfr;
    if dfr > 0.0 && r.is_finite() {
        r / (1.0 + r)
    } else {
        f64::NAN
    }
}

/// The old tolerance (condition numbers, `ref_spread`, not clamped) and the floor of the
/// cancellation of `ess` (`0` for White's test, where the measurement found no error beyond the
/// old tolerance; infinite when the R-squared is not positive).
fn het_tols(c: &Case, kind: Het, r: &HetTestResult) -> (f64, f64) {
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    let floor = |factor: f64, r2: f64| {
        if r2 > 0.0 {
            factor * f64::EPSILON / r2
        } else {
            f64::INFINITY
        }
    };
    match kind {
        // The auxiliary regression of White's test has the squares and cross products of the
        // columns: its condition number is about cond^2. statsmodels solves that regression with
        // `pinv` and loses digits the condition number does not predict (about 1e-6 at cond 128
        // against the 1e-15 * cond^4 above, and a different amount on another machine: seed
        // 20261222, index 47). The generator measures how far its own answer moves under a
        // reordering of the same input (`ref_spread`); the comparison is no tighter than ten
        // times that, see findings/README.md (g).
        Het::White => (
            cond2_tol(cond * cond).max(REF_SPREAD_FACTOR * c.meta_f64("ref_spread").unwrap_or(0.0)),
            0.0,
        ),
        Het::BreuschPagan => (cond2_tol(cond), floor(BP_ESS_FACTOR, bp_r2(c, r.lm))),
        // The auxiliary regression of the squares on their lags, an OLS fit like Breusch-Pagan's.
        Het::Arch => (
            cond2_tol(cond),
            floor(ARCH_ESS_FACTOR, arch_r2(c, r.fvalue)),
        ),
    }
}

fn het_run(c: &Case, kind: Het) -> Result<HetTestResult, Error> {
    match kind {
        Het::White => het_white(&c.dvec("resid"), &c.matrix("exog")),
        Het::BreuschPagan => {
            het_breuschpagan(&c.dvec("resid"), &c.matrix("exog"), c.bool("robust"))
        }
        Het::Arch => het_arch(&c.dvec("resid"), c.opt_usize("nlags"), c.usize("ddof")),
    }
}

fn het(c: &Case, kind: Het) -> Result<Out, Error> {
    let r = het_run(c, kind)?;
    let (old, floor) = het_tols(c, kind, &r);
    // The p-values follow from the statistics: the relative change of a tail probability for a
    // relative change `rho` of the statistic x is `rho * x * pdf(x) / sf(x)`, at most `rho (1 + x)
    // / 2` for the chi-squared tail (checked for 1 to 55 degrees of freedom), and for the F tail
    // `x * pdf / sf` is at most 0.007 (1 + x) wherever a floor above the old tolerance applies
    // (x = F below 3e-4: R^2 below 2e-7), so `tol * (1 + x)` of the statistic covers them.
    let tol = clamp_tol(old.max(floor));
    let mut o = Out::new();
    o.scalar("lm", r.lm, tol)
        .push_abs(
            "lm_pvalue",
            [r.lm_pvalue],
            clamp_tol(tol * (1.0 + r.lm)),
            1e-300,
        )
        .scalar("fvalue", r.fvalue, tol)
        .push_abs(
            "f_pvalue",
            [r.f_pvalue],
            clamp_tol(tol * (1.0 + r.fvalue)),
            1e-300,
        );
    Ok(o)
}

/// Measurement probe for findings/README.md (t): writes `index lm fvalue old_tol floor` of
/// ferrometrics for every case of `$FERROMETRICS_DIFF_DIR/<model>.jsonl`
/// (`$FERROMETRICS_PROBE_MODEL`, one of `het_breuschpagan`, `het_white`, `het_arch`) to
/// `$FERROMETRICS_PROBE_OUT`, `lm` and `fvalue` as shortest round-trip decimals, for
/// `tools/differential/het_ess_ref.py` to compare with its mpmath reference, and the tolerances
/// the harness uses (the old one and the floor of the cancellation, before `clamp_tol`), to count
/// the cases that the floor loosens. Run with
/// `cargo test --release --test differential het_ess_probe -- --ignored`.
#[test]
#[ignore = "measurement probe, needs FERROMETRICS_DIFF_DIR, FERROMETRICS_PROBE_MODEL and FERROMETRICS_PROBE_OUT"]
fn het_ess_probe() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let model = var("FERROMETRICS_PROBE_MODEL");
    let kind = match model.as_str() {
        "het_breuschpagan" => Het::BreuschPagan,
        "het_white" => Het::White,
        "het_arch" => Het::Arch,
        m => panic!("unknown model {m}"),
    };
    let path = std::path::Path::new(&var("FERROMETRICS_DIFF_DIR")).join(format!("{model}.jsonl"));
    let mut out = String::new();
    for c in super::common::load_cases(&path) {
        if let Ok(r) = het_run(&c, kind) {
            let (old, floor) = het_tols(&c, kind, &r);
            out.push_str(&format!(
                "{} {:e} {:e} {old:e} {floor:e}\n",
                c.index, r.lm, r.fvalue
            ));
        }
    }
    std::fs::write(var("FERROMETRICS_PROBE_OUT"), out).expect("write probe output");
}

fn bp(c: &Case) -> Result<Out, Error> {
    het(c, Het::BreuschPagan)
}
fn white(c: &Case) -> Result<Out, Error> {
    het(c, Het::White)
}
fn arch(c: &Case) -> Result<Out, Error> {
    het(c, Het::Arch)
}

fn reset(c: &Case) -> Result<Out, Error> {
    let (y, x) = (c.dvec("y"), c.matrix("exog"));
    let power = match c.get("power") {
        Value::Array(a) => {
            // A negative or non-integer entry cannot be passed as usize; statsmodels raises.
            let list: Option<Vec<usize>> =
                a.iter().map(|p| p.as_u64().map(|p| p as usize)).collect();
            ResetPower::List(list.ok_or_else(|| Error::InvalidInput("power entry".into()))?)
        }
        p => ResetPower::Max(p.as_u64().unwrap_or(0) as usize),
    };
    let test_type = match c.str("test_type") {
        "exog" => ResetTestType::Exog,
        _ => ResetTestType::Fitted,
    };
    let cov = match c.str("cov_type") {
        "HC0" => CovType::Hc0,
        "HC1" => CovType::Hc1,
        "HC2" => CovType::Hc2,
        "HC3" => CovType::Hc3,
        "HAC" => CovType::Hac {
            maxlags: 2,
            use_correction: false,
        },
        _ => CovType::NonRobust,
    };
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    // HC2 and HC3 divide by `(1 - h)^k`: a leverage error is amplified by `k / (1 - h)` (as in
    // tests/differential/regression.rs).
    let hmax = c.meta_f64("max_leverage").unwrap_or(0.0).min(1.0 - 1e-9);
    let k_hc = match c.str("cov_type") {
        "HC2" => 1.0,
        "HC3" => 2.0,
        _ => 0.0,
    };
    let tol = clamp_tol(cond2_tol(cond) * (1.0 + k_hc / (1.0 - hmax)));
    let r = linear_reset(&y, &x, power, test_type, c.bool("use_f"), cov)?;
    let mut o = Out::new();
    o.scalar("statistic", r.statistic, tol)
        .push_abs(
            "pvalue",
            [r.pvalue],
            clamp_tol(tol * (1.0 + r.statistic)),
            1e-300,
        )
        .scalar("df_num", r.df_num, TOL)
        .scalar("df_denom", r.df_denom.unwrap_or(0.0), TOL);
    Ok(o)
}

fn vif(c: &Case) -> Result<Out, Error> {
    let x = c.matrix("exog");
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    // 1 / (1 - R^2): the error of R^2 is amplified by VIF itself.
    let v = variance_inflation_factor(&x, c.usize("exog_idx"))?;
    let tol = clamp_tol(cond_tol(cond) * (1.0 + if v.is_finite() { v } else { 1e8 }));
    let mut o = Out::new();
    o.scalar("vif", v, tol);
    Ok(o)
}

fn term_of(v: &Value) -> AnovaTerm {
    let cols: Vec<usize> = v["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_u64().unwrap() as usize)
        .collect();
    let factors: Vec<String> = v["factors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_str().unwrap().to_string())
        .collect();
    let refs: Vec<&str> = factors.iter().map(String::as_str).collect();
    AnovaTerm::new(v["name"].as_str().unwrap(), cols, &refs)
}

fn anova(c: &Case) -> Result<Out, Error> {
    if !c.has("terms") {
        // statsmodels could not even build the model (formula / design problem)
        return Err(Error::InvalidInput("no design".into()));
    }
    let (x, y) = (c.matrix("x"), c.dvec("y"));
    let mut terms: Vec<AnovaTerm> = c
        .get("terms")
        .as_array()
        .unwrap()
        .iter()
        .map(term_of)
        .collect();
    let typ = c.usize("typ");
    if typ == 3 && c.has("intercept") {
        terms.insert(0, term_of(c.get("intercept")));
    }
    let robust = match c.get("robust").as_str() {
        Some("hc0") => Some(CovType::Hc0),
        Some("hc1") => Some(CovType::Hc1),
        Some("hc2") => Some(CovType::Hc2),
        Some("hc3") => Some(CovType::Hc3),
        _ => None,
    };
    let at = match typ {
        1 => AnovaType::I,
        2 => AnovaType::II,
        _ => AnovaType::III,
    };
    let t = if robust.is_some() {
        anova_lm_robust(&y, &x, &terms, at, robust)?
    } else {
        anova_lm(&y, &x, &terms, at)?
    };
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    let tol = clamp_tol(if robust.is_some() {
        cond2_tol(cond)
    } else {
        cond_tol(cond)
    });
    let mut flat = Vec::new();
    for r in &t.rows {
        flat.extend([r.df, r.sum_sq, r.f_value, r.pvalue]);
    }
    let fmax = max_abs(&flat.iter().skip(2).step_by(4).copied().collect::<Vec<_>>());
    let _ = fmax;
    let mut o = Out::new();
    o.push("table", flat, tol);

    // The same table with the terms read from the design of the formula fit.
    let df = super::formula::frame_of(c, "columns")?;
    let res = ols(c.str("formula"), &df)?.fit()?;
    let t = anova_lm_results(&res, at, robust)?;
    let mut flat = Vec::new();
    for r in &t.rows {
        flat.extend([r.df, r.sum_sq, r.f_value, r.pvalue]);
    }
    o.push("table_formula", flat, tol);
    Ok(o)
}

/// A confidence limit is compared to 1e-7 relative, with an absolute floor of 1e-15 for the
/// boundaries that are 0 or 1 up to rounding (the Wilson limit of a count of 0).
const PROP_FLOOR: f64 = 1e-15;

fn prop_confint(c: &Case) -> Result<Out, Error> {
    let method = match c.str("method") {
        "normal" => ConfintMethod::Normal,
        "agresti_coull" => ConfintMethod::AgrestiCoull,
        "beta" => ConfintMethod::Beta,
        "wilson" => ConfintMethod::Wilson,
        "jeffreys" => ConfintMethod::Jeffreys,
        "binom_test" => ConfintMethod::BinomTest,
        o => panic!("method {o}"),
    };
    let (low, upp) = proportion_confint(c.f64("count"), c.f64("nobs"), c.f64("alpha"), method)?;
    // `binom_test` limits below 1e-4 are only determined to about `brentq`'s absolute tolerance
    // of 2e-12 (the generator measures how far statsmodels' own limits move with it,
    // `meta.ref_spread`); the comparison is no tighter than that (findings/README.md (i)).
    let tol = clamp_tol(TOL.max(c.meta_f64("ref_spread").unwrap_or(0.0)));
    // `binom_test`: the sign of the p-value minus alpha at the root of `brentq` decides whether
    // statsmodels takes its "conservative" step, and where that sign is rounding noise either
    // result is the algorithm's (tools/binom_roots.py). The generator lists the other results in
    // `meta.low_alt` and `meta.upp_alt`; a limit that matches one of them is compared as the
    // limit statsmodels returned.
    let accept_alt = |got: f64, field: &str, alt: &str| -> f64 {
        let near = |r: f64| (got - r).abs() <= tol * r.abs().max(PROP_FLOOR);
        match c.expected.as_ref() {
            Some(exp) if flatten(&c.meta[alt]).into_iter().any(near) => flatten(&exp[field])[0],
            _ => got,
        }
    };
    let mut o = Out::new();
    o.push_abs("low", [accept_alt(low, "low", "low_alt")], tol, PROP_FLOOR)
        .push_abs("upp", [accept_alt(upp, "upp", "upp_alt")], tol, PROP_FLOOR);
    Ok(o)
}

fn prop_ztest(c: &Case) -> Result<Out, Error> {
    let r = proportions_ztest(
        &c.vec("count"),
        &c.vec("nobs"),
        c.opt_f64("value"),
        alt(c),
        c.opt_f64("prop_var"),
    )?;
    let mut o = Out::new();
    // The relative error of a normal tail is about z^2 times that of z (a few ulp).
    o.scalar("statistic", r.statistic, TOL).push_abs(
        "pvalue",
        [r.pvalue],
        clamp_tol(TOL.max(1e-13 * (1.0 + r.statistic * r.statistic))),
        1e-300,
    );
    Ok(o)
}

/// `reject` is compared exactly (as 0 and 1), the corrected p-values and levels at the parity
/// tolerance without an absolute floor: both sides evaluate the same closed forms (the p-values
/// span 1e-300 to 1).
fn multipletests_h(c: &Case) -> Result<Out, Error> {
    let method: MultiTestMethod = c.str("method").parse()?;
    // `maxiter` is drawn for every method; only the two-stage ones use it.
    let maxiter = c
        .get("maxiter")
        .as_i64()
        .expect("input.maxiter is not an integer");
    let r = multipletests_with_maxiter(
        &c.dvec("pvals"),
        c.f64("alpha"),
        method,
        maxiter,
        c.bool("is_sorted"),
        c.bool("returnsorted"),
    )?;
    let mut o = Out::new();
    o.push_abs(
        "reject",
        r.reject.iter().map(|&b| f64::from(u8::from(b))),
        0.0,
        0.0,
    )
    .push_abs(
        "pvals_corrected",
        r.pvals_corrected.iter().copied(),
        TOL,
        0.0,
    )
    .scalar("alphac_sidak", r.alphac_sidak, TOL)
    .scalar("alphac_bonf", r.alphac_bonf, TOL);
    Ok(o)
}

/// `patsy.DesignInfo(names).linear_constraint(obj)` (tools/differential/models/stats.py,
/// `build_constraint`): the matrix form `(R, q)`, or an error where patsy raises. The error
/// text is not compared here (tests/parity_stats_contrast_constraints.rs does that); whether the
/// call fails is, through the field `ok`. `R` and `q` come from the same floating-point
/// operations in the same order as patsy's, so `TOL` is far above what is observed; the inputs
/// are parsed exactly (strings), unlike the parity fixtures.
fn constraint_h(c: &Case) -> Result<Out, Error> {
    let names: Vec<String> = c
        .get("names")
        .as_array()
        .expect("names")
        .iter()
        .map(|n| n.as_str().expect("name").to_string())
        .collect();
    let spec = c.get("constraint");
    let matrix = || {
        let shape = spec["shape"].as_array().expect("shape");
        let (nr, nc) = (
            shape[0].as_u64().expect("rows") as usize,
            shape[1].as_u64().expect("cols") as usize,
        );
        let flat: Vec<f64> = spec["r"]
            .as_array()
            .expect("r")
            .iter()
            .flat_map(flatten)
            .collect();
        nalgebra::DMatrix::from_row_slice(nr, nc, &flat)
    };
    let constraint = match spec["kind"].as_str().expect("kind") {
        "str" => Constraint::Str(spec["value"].as_str().expect("value").to_string()),
        "strs" => Constraint::Strs(
            spec["value"]
                .as_array()
                .expect("value")
                .iter()
                .map(|s| s.as_str().expect("string").to_string())
                .collect(),
        ),
        "dict" => Constraint::Dict(
            spec["items"]
                .as_array()
                .expect("items")
                .iter()
                .map(|kv| {
                    let key = match kv[0].as_str() {
                        Some(name) => ConstraintKey::Name(name.to_string()),
                        None => ConstraintKey::Index(kv[0].as_i64().expect("index") as isize),
                    };
                    (key, parse_f64(&kv[1]))
                })
                .collect(),
        ),
        "tuple" => {
            let q = spec["q"]
                .as_array()
                .expect("q")
                .iter()
                .map(parse_f64)
                .collect::<Vec<_>>();
            if spec["q_scalar"].as_bool().expect("q_scalar") {
                Constraint::from((matrix(), q[0]))
            } else {
                Constraint::from((matrix(), nalgebra::DVector::from_vec(q)))
            }
        }
        _ => Constraint::from(matrix()),
    };
    let mut o = Out::new();
    match linear_constraint(&names, constraint) {
        Ok(lc) => {
            o.push_abs("ok", [1.0], 0.0, 0.0)
                .matrix("r", &lc.coefs, TOL)
                .push("q", lc.constants.iter().copied(), TOL);
        }
        Err(_) => {
            o.push_abs("ok", [0.0], 0.0, 0.0);
        }
    }
    Ok(o)
}
