//! Parity test for `GlmResults::summary()` against `GLMResults.summary()` of
//! statsmodels: the header values and the coefficient table are compared.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py genmod_glm_ext`.

mod parity_genmod_common;
use parity_genmod_common::{fit_fixture, load};
use std::collections::BTreeMap;

/// `label -> value` of the two header columns, skipping the date and time rows
/// that this crate does not print.
fn header(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines().skip(2) {
        if line.starts_with("====") {
            break;
        }
        let line: Vec<char> = line.chars().collect();
        let half = |a: usize, b: usize| -> String {
            line[a.min(line.len())..b.min(line.len())].iter().collect()
        };
        for part in [half(0, 38), half(41, 78)] {
            if let Some((label, value)) = part.split_once(':') {
                let (label, value) = (label.trim(), value.trim());
                if !label.is_empty() && label != "Date" && label != "Time" {
                    out.insert(label.to_string(), value.to_string());
                }
            }
        }
    }
    out
}

/// Rows of the coefficient table as whitespace-separated tokens.
fn table(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut in_table = false;
    for line in text.lines() {
        if line.starts_with("----") {
            in_table = true;
            continue;
        }
        if line.starts_with("====") && in_table {
            break;
        }
        if in_table {
            rows.push(line.split_whitespace().map(String::from).collect());
        }
    }
    rows
}

fn check(name: &str) {
    let f = load(name);
    let res = fit_fixture(&f);
    let want = f["summary"].as_str().unwrap();
    let got = res.summary();

    let (hw, hg) = (header(want), header(&got));
    for (label, value) in &hw {
        // statsmodels names a two-column (successes, failures) response "['y1', 'y2']".
        if label == "Dep. Variable" && value.starts_with('[') {
            continue;
        }
        assert_eq!(
            hg.get(label),
            Some(value),
            "{name}: header {label:?}\n--- statsmodels ---\n{want}\n--- ferrometrics ---\n{got}"
        );
    }
    assert_eq!(
        table(want),
        table(&got),
        "{name}: coefficient table\n--- statsmodels ---\n{want}\n--- ferrometrics ---\n{got}"
    );
}

#[test]
fn summary_poisson_hc0() {
    check("glm_poisson_hc0");
}

#[test]
fn summary_gamma_log_scale_dev() {
    check("glm_gamma_log_scale_dev");
}

#[test]
fn summary_binomial_star98_hc0() {
    check("glm_binomial_star98_hc0");
}

#[test]
fn summary_negative_binomial() {
    check("glm_nb_alpha05_log");
}

#[test]
fn summary_tweedie() {
    check("glm_tweedie_p15");
}

#[test]
fn summary_tweedie_nan_llf() {
    check("glm_tweedie_p3_nan_llf");
}

#[test]
fn summary_inverse_gaussian() {
    check("glm_ig_inverse_squared");
}

#[test]
fn summary_hac_with_freq_weights() {
    check("glm_poisson_hac_freqw");
}

#[test]
fn summary_gaussian_float_scale() {
    check("glm_gaussian_scale_float");
}
