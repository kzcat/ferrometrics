//! Randomized differential tests against statsmodels.
//!
//! Inactive unless `FERROMETRICS_DIFF_DIR` points at a directory of `<model>.jsonl`
//! files written by `tools/differential/gen.py`, so plain `cargo test` and CI are
//! unaffected:
//!
//! ```sh
//! uv run tools/differential/gen.py --seed 1 --cases 500 --out /tmp/diff
//! FERROMETRICS_DIFF_DIR=/tmp/diff cargo test --release --test differential -- --nocapture
//! ```
//!
//! The full report (every mismatch, with a reproducer) goes to
//! `$FERROMETRICS_DIFF_REPORT` (default `<dir>/report.txt`); the console shows the
//! first `FERROMETRICS_DIFF_MAX_PRINT` (15) per model and a summary table.
//! See `tools/differential/README.md`.

#[allow(dead_code)]
mod differential {
    pub mod common;
    pub mod discrete;
    pub mod formula;
    pub mod genmod;
    pub mod nonparametric;
    pub mod regression;
    pub mod stats;
    pub mod tsa;
}

use differential::common::{Handler, run_dir};

/// Every handler: `(file stem of <model>.jsonl, function)`. Each area module keeps its own list.
fn handlers() -> Vec<(&'static str, Handler)> {
    [
        differential::regression::HANDLERS,
        differential::genmod::HANDLERS,
        differential::discrete::HANDLERS,
        differential::stats::HANDLERS,
        differential::tsa::HANDLERS,
        differential::formula::HANDLERS,
        differential::nonparametric::HANDLERS,
    ]
    .concat()
}

/// Cases that once failed a differential run although the cause was the statsmodels reference,
/// kept with the metadata the generator now records (`tests/differential/regressions/`: the CI
/// runner's own inputs, plus the second arima line, the same case regenerated on another machine,
/// see tools/differential/findings/README.md (f), the second glm line, regenerated after its
/// CI inputs expired, (h), the third and fourth, from a local run, (j), the fifth, from
/// a local run, (k), and the sixth, from a local run, (l): a case that statsmodels rejects only
/// because of a row with weight 0, compared with its refit without that row; the second sarimax
/// line is the CI runner's input of seed 20261224 index 259, (n): statsmodels' approximate
/// diffuse filter is off by 2.7e-5 in the log-likelihood terms at an innovation variance of
/// 8.4e-7; the seventh and eighth glm lines are fitted values that are rounding noise, (p), with
/// the measurement `meta.fv_ref_spread`; the ninth, from a local run, (q): statsmodels' Tweedie
/// log-likelihood is off by 1.7e-5 because of `scipy.special.wright_bessel`, with the
/// measurement `meta.wright_bessel_llf_error`; the Breusch-Pagan line is the CI runner's input of
/// seed 20261227 index 285, (t): an auxiliary R-squared of 2.1e-10, where `lm` and `fvalue` of both
/// libraries are off by 1e-6 because `ess` is the cancellation of `tss - ssr`; the third sarimax
/// line is the CI runner's input of seed 20261229 index 89, (u): the same rounding of the
/// approximate diffuse filter as (n) in a series whose missing value keeps one state diffuse past
/// the burn-in, measured since the generator pairs the terms of that stretch; the three lowess
/// lines are (v): seed 20261229 index 47, whose statsmodels fit is 1e4 off because of the
/// rounding noise of numpy's order of the ties (`meta.gray`), the same data in that order through
/// `is_sorted=True`, which Rust must reproduce, and seed 20261231 index 8, whose fits near 0 differ
/// by 1.45e-7 relative between the two orders, covered by `meta.lowess_noise`; `meta.source`
/// says which is which; the two het_arch lines, regenerated locally, are seed 20270103 index 222
/// of a CI run, (b), (z) and issues #141 and #143: Cauchy squares near 1e17 put the constant of
/// the auxiliary regression below the pinv cut-off and statsmodels returns a negative LM and F
/// statistic, and seed 11 index 237, (z): Cauchy residuals near 1e147 whose squares overflow
/// statsmodels' Gram matrix (NaN); both expect statsmodels on the series normalized by a power
/// of two, which Rust must return, with statsmodels' raw values in `meta.sm_raw`; the wls line
/// is (aa): an off-diagonal `cov_params` entry of a HAC covariance that is 0 in exact arithmetic,
/// whose rounding noise is 1.7e-10 of the diagonal, `meta.resid_amp`; the gls_cluster line is
/// the CI runner's input of seed 20270105 index 42, (ab): a rank-deficient design whose
/// `params[1]` is 5.7e-13 of the norm of the parameters, where statsmodels' confidence limits of
/// it are 1.2e-4 off and its floors are those of `params` and `bse`). Runs on
/// every `cargo test`, so that a change to the comparison rules is checked against them. The
/// ARIMA/SARIMAX lines check the strict layer only (`skip_end_to_end`: our own fit is not run).
#[test]
fn differential_regressions() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/differential/regressions");
    let (summary, report, failures) = run_dir(&dir, &handlers());
    for (model, cases) in [
        ("arima", "2"),
        ("glm", "9"),
        ("gls_cluster", "1"),
        ("het_arch", "2"),
        ("het_breuschpagan", "1"),
        ("het_white", "2"),
        ("lowess", "3"),
        ("sarimax", "3"),
        ("wls", "1"),
    ] {
        let row = summary
            .lines()
            .find(|l| l.starts_with(&format!("{model} ")));
        assert!(
            row.is_some_and(|l| l.split_whitespace().nth(1) == Some(cases)),
            "expected {cases} {model} case(s) in {}:\n{summary}",
            dir.display()
        );
    }
    assert_eq!(failures, 0, "{summary}\n{report}");
}

#[test]
fn differential() {
    let Some(dir) = std::env::var_os("FERROMETRICS_DIFF_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let (summary, report, failures) = run_dir(&dir, &handlers());
    let report_path = std::env::var_os("FERROMETRICS_DIFF_REPORT")
        .map_or_else(|| dir.join("report.txt"), std::path::PathBuf::from);
    std::fs::write(&report_path, &report).expect("write report");
    println!("{summary}");
    println!("full report: {}", report_path.display());
    assert_eq!(failures, 0, "{failures} differential failure(s), see above");
}
