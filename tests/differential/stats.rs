//! Diagnostics and tests: Breusch-Pagan, White, Durbin-Watson, Jarque-Bera, omnibus, VIF,
//! t and z tests, ANOVA.

use ferrometrics::Error;
use ferrometrics::regression::CovType;
use ferrometrics::stats::Alternative;
use ferrometrics::stats::anova::{AnovaTerm, AnovaType, anova_lm, anova_lm_robust};
use ferrometrics::stats::diagnostic::{het_breuschpagan, het_white};
use ferrometrics::stats::multitest::{MultiTestMethod, multipletests_with_maxiter};
use ferrometrics::stats::outliers_influence::variance_inflation_factor;
use ferrometrics::stats::proportion::{ConfintMethod, proportion_confint, proportions_ztest};
use ferrometrics::stats::stattools::{durbin_watson, jarque_bera, omni_normtest};
use ferrometrics::stats::weightstats::{UseVar, ttest_ind, ztest};
use serde_json::Value;

use super::common::{Case, Handler, Out, TOL, clamp_tol, cond_tol, cond2_tol, flatten, max_abs};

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
    ("vif", vif),
    ("anova", anova),
    ("multipletests", multipletests_h),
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

fn het(c: &Case, white: bool) -> Result<Out, Error> {
    let (e, x) = (c.dvec("resid"), c.matrix("exog"));
    let cond = c.meta_f64("cond").unwrap_or(1.0);
    // The auxiliary regression of White's test has the squares and cross products of the columns:
    // its condition number is about cond^2.
    let tol = if white {
        // statsmodels solves that regression with `pinv` and loses digits the condition number
        // does not predict (about 1e-6 at cond 128 against the 1e-15 * cond^4 above, and a
        // different amount on another machine: seed 20261222, index 47). The generator measures
        // how far its own answer moves under a reordering of the same input (`ref_spread`); the
        // comparison is no tighter than ten times that, see findings/README.md (g).
        cond2_tol(cond * cond).max(REF_SPREAD_FACTOR * c.meta_f64("ref_spread").unwrap_or(0.0))
    } else {
        cond2_tol(cond)
    };
    let tol = clamp_tol(tol);
    let r = if white {
        het_white(&e, &x)?
    } else {
        het_breuschpagan(&e, &x, c.bool("robust"))?
    };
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

fn bp(c: &Case) -> Result<Out, Error> {
    het(c, false)
}
fn white(c: &Case) -> Result<Out, Error> {
    het(c, true)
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
