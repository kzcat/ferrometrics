//! Cluster-robust covariance of OLS, WLS and GLS (issue #138).
//! Regenerate fixtures with `uv run tools/gen_fixtures.py regression_cluster`.
//!
//! One-way (`cov_cluster`) and two-way (`cov_cluster_2groups`) clustering through
//! `get_robustcov_results(cov_type="cluster")` and `fit(cov_type="cluster")`, with every
//! combination of `use_correction` and `df_correction`. The scores are sums over clusters
//! of closed-form linear algebra, so the default relative tolerance of 1e-7 applies.

mod parity_regression_common;

use ferrometrics::regression::{ClusterOptions, CovType, Gls, Ols, RegressionResults, Wls};
use ferrometrics::stats::contrast::WaldDistribution;
use nalgebra::{DMatrix, DVector};
use parity_regression_common::*;
use serde_json::Value;

/// A JSON null stands for NaN.
fn nan_floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn nan_f64(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

fn close(name: &str, got: f64, want: f64) {
    if want.is_nan() {
        assert!(got.is_nan(), "{name}: got {got}, want NaN");
    } else {
        assert!(!got.is_nan(), "{name}: got NaN, want {want}");
        assert_close(name, got, want, TOL);
    }
}

fn close_vec(name: &str, got: &DVector<f64>, want: &Value) {
    let want = nan_floats(want);
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        close(&format!("{name}[{i}]"), *g, *w);
    }
}

fn identity(k: usize) -> DMatrix<f64> {
    DMatrix::identity(k, k)
}

fn last_row(k: usize) -> DMatrix<f64> {
    DMatrix::from_fn(1, k, |_, j| if j == k - 1 { 1.0 } else { 0.0 })
}

fn check_wald(label: &str, got: &ferrometrics::stats::contrast::WaldTestResults, want: &Value) {
    close(
        &format!("{label} statistic"),
        got.statistic,
        nan_f64(&want["statistic"]),
    );
    close(
        &format!("{label} pvalue"),
        got.pvalue,
        nan_f64(&want["pvalue"]),
    );
    assert_eq!(
        got.df_num,
        want["df_num"].as_f64().unwrap(),
        "{label} df_num"
    );
}

/// Everything `record` in tools/fixtures/regression_cluster.py stores.
fn check(label: &str, res: &RegressionResults, want: &Value) {
    let k = res.params.len();
    assert_eq!(res.cov_type, CovType::Cluster, "{label}: cov_type");
    assert_eq!(
        res.use_t,
        want["use_t"].as_bool().unwrap(),
        "{label}: use_t"
    );
    assert_eq!(
        res.df_resid,
        want["df_resid"].as_f64().unwrap(),
        "{label}: df_resid"
    );
    // statsmodels has no df_resid_inference without the df correction (null).
    assert_eq!(
        res.df_resid_inference,
        want["df_resid_inference"].as_f64(),
        "{label}: df_resid_inference"
    );

    close_vec(&format!("{label} params"), &res.params, &want["params"]);
    close_vec(&format!("{label} bse"), &res.bse, &want["bse"]);
    close_vec(&format!("{label} tvalues"), &res.tvalues, &want["tvalues"]);
    close_vec(&format!("{label} pvalues"), &res.pvalues, &want["pvalues"]);
    for (i, row) in want["cov_params"].as_array().unwrap().iter().enumerate() {
        let got = res.cov_params.row(i).transpose();
        close_vec(&format!("{label} cov_params row {i}"), &got, row);
    }
    let (lo, hi) = res.conf_int(0.05).unwrap();
    close_vec(&format!("{label} ci lower"), &lo, &want["conf_int_lower"]);
    close_vec(&format!("{label} ci upper"), &hi, &want["conf_int_upper"]);
    let (lo, hi) = res.conf_int(0.10).unwrap();
    close_vec(
        &format!("{label} ci10 lower"),
        &lo,
        &want["conf_int10_lower"],
    );
    close_vec(
        &format!("{label} ci10 upper"),
        &hi,
        &want["conf_int10_upper"],
    );
    close(
        &format!("{label} fvalue"),
        res.fvalue,
        nan_f64(&want["fvalue"]),
    );
    close(
        &format!("{label} f_pvalue"),
        res.f_pvalue,
        nan_f64(&want["f_pvalue"]),
    );

    let ft = res.f_test(&identity(k), None);
    match ft {
        Ok(ft) => {
            check_wald(&format!("{label} f_test"), &ft, &want["f_test_all"]);
            assert_eq!(
                ft.df_denom.unwrap(),
                want["f_test_all"]["df_denom"].as_f64().unwrap(),
                "{label} f_test df_denom"
            );
        }
        // The rank-deficient design has a singular covariance: statsmodels still returns a
        // number, and so must we.
        Err(e) => panic!("{label}: f_test failed: {e}"),
    }
    let ft1 = res.f_test(&last_row(k), None).unwrap();
    check_wald(&format!("{label} f_test last"), &ft1, &want["f_test_last"]);
    assert_eq!(
        ft1.df_denom.unwrap(),
        want["f_test_last"]["df_denom"].as_f64().unwrap(),
        "{label} f_test last df_denom"
    );

    let wt = res.wald_test(&identity(k), None, None).unwrap();
    check_wald(&format!("{label} wald_test"), &wt, &want["wald_all"]);
    match want["wald_all"]["distribution"].as_str().unwrap() {
        "F" => {
            assert_eq!(wt.distribution, WaldDistribution::F, "{label}");
            assert_eq!(
                wt.df_denom.unwrap(),
                want["wald_all"]["df_denom"].as_f64().unwrap(),
                "{label} wald_test df_denom"
            );
        }
        _ => {
            assert_eq!(wt.distribution, WaldDistribution::ChiSquared, "{label}");
            assert_eq!(wt.df_denom, None, "{label}");
        }
    }

    let terms = res.wald_test_terms().unwrap();
    let want_terms = &want["wald_terms"];
    assert_eq!(terms.table.len(), k, "{label} wald_test_terms rows");
    let (stat, pv) = (
        nan_floats(&want_terms["statistic"]),
        nan_floats(&want_terms["pvalue"]),
    );
    for (i, row) in terms.table.iter().enumerate() {
        close(
            &format!("{label} terms statistic {i}"),
            row.statistic,
            stat[i],
        );
        close(&format!("{label} terms pvalue {i}"), row.pvalue, pv[i]);
        assert_eq!(
            row.df_constraint as u64,
            want_terms["df_constraint"][i].as_u64().unwrap()
        );
        assert_eq!(
            row.df_denom,
            want_terms["df_denom"][i].as_f64(),
            "{label} terms df_denom {i}"
        );
    }

    let tt = res.t_test(&identity(k), None, None).unwrap();
    let want_t = &want["t_test_all"];
    close_vec(&format!("{label} t_test sd"), &tt.sd, &want_t["sd"]);
    close_vec(
        &format!("{label} t_test tvalue"),
        &tt.tvalue,
        &want_t["tvalue"],
    );
    close_vec(
        &format!("{label} t_test pvalue"),
        &tt.pvalue,
        &want_t["pvalue"],
    );
    if let Some(df) = want_t["df_denom"].as_f64() {
        assert_eq!(tt.df_denom, df, "{label} t_test df_denom");
    }
}

enum Model {
    Ols(Ols),
    Wls(Wls),
    Gls(Gls),
}

impl Model {
    fn new(f: &Value) -> Self {
        let (y, x) = (vector(f, "y"), matrix(f, "x"));
        match f["model"].as_str().unwrap() {
            "ols" => Model::Ols(Ols::new(y, x).unwrap()),
            "wls" => Model::Wls(Wls::new(y, x, vector(f, "weights")).unwrap()),
            "gls" => Model::Gls(Gls::new(y, x, matrix(f, "sigma")).unwrap()),
            k => panic!("unknown model {k}"),
        }
    }

    fn fit(&self) -> RegressionResults {
        match self {
            Model::Ols(m) => m.fit().unwrap(),
            Model::Wls(m) => m.fit().unwrap(),
            Model::Gls(m) => m.fit().unwrap(),
        }
    }

    fn fit_cluster(&self, g: &Groups, o: &ClusterOptions) -> RegressionResults {
        match (self, g) {
            (Model::Ols(m), Groups::One(a)) => m.fit_cluster(a, o).unwrap(),
            (Model::Wls(m), Groups::One(a)) => m.fit_cluster(a, o).unwrap(),
            (Model::Gls(m), Groups::One(a)) => m.fit_cluster(a, o).unwrap(),
            (Model::Ols(m), Groups::Two(a, b)) => m.fit_cluster_2groups(a, b, o).unwrap(),
            (Model::Wls(m), Groups::Two(a, b)) => m.fit_cluster_2groups(a, b, o).unwrap(),
            (Model::Gls(m), Groups::Two(a, b)) => m.fit_cluster_2groups(a, b, o).unwrap(),
        }
    }
}

enum Groups {
    One(Vec<i64>),
    Two(Vec<i64>, Vec<i64>),
}

impl Groups {
    fn new(f: &Value) -> Self {
        let ints = |v: &Value| -> Vec<i64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect()
        };
        if f.get("groups").is_some() {
            Groups::One(ints(&f["groups"]))
        } else {
            Groups::Two(ints(&f["groups0"]), ints(&f["groups1"]))
        }
    }

    fn get_robustcov(&self, res: &RegressionResults, o: &ClusterOptions) -> RegressionResults {
        match self {
            Groups::One(a) => res.get_robustcov_results_cluster(a, o).unwrap(),
            Groups::Two(a, b) => res.get_robustcov_results_cluster_2groups(a, b, o).unwrap(),
        }
    }
}

fn options(key: &str) -> ClusterOptions {
    ClusterOptions::new()
        .use_correction(key.contains("uc1"))
        .df_correction(key.contains("dc1"))
}

fn run(name: &str) {
    let f = load(name);
    let model = Model::new(&f);
    let groups = Groups::new(&f);
    let plain = model.fit();
    let default = ClusterOptions::new();
    let variants = f["variants"].as_object().unwrap();
    assert!(variants.len() >= 9, "{name}: {} variants", variants.len());
    for (key, want) in variants {
        let label = format!("{name} {key}");
        let got = if key.starts_with("grc_uc") {
            groups.get_robustcov(&plain, &options(key))
        } else if key.starts_with("fit_uc") {
            model.fit_cluster(&groups, &options(key))
        } else {
            match key.as_str() {
                "grc_use_t_false" => groups.get_robustcov(&plain, &default.use_t(false)),
                "fit_use_t_true" => model.fit_cluster(&groups, &default.use_t(true)),
                "chain_hc1_from_grc" => {
                    let r = groups.get_robustcov(&plain, &default);
                    let r = r.get_robustcov_results(CovType::Hc1, None).unwrap();
                    check_chain(&label, &r, want);
                    continue;
                }
                "chain_hc1_from_fit" => {
                    let r = model.fit_cluster(&groups, &default.use_t(true));
                    let r = r.get_robustcov_results(CovType::Hc1, None).unwrap();
                    check_chain(&label, &r, want);
                    continue;
                }
                other => panic!("unknown variant {other}"),
            }
        };
        check(&label, &got, want);
    }
}

/// HC1 derived from a cluster result: its own covariance, and no df_resid_inference.
fn check_chain(label: &str, res: &RegressionResults, want: &Value) {
    assert_eq!(res.cov_type, CovType::Hc1, "{label}");
    assert_eq!(
        res.use_t,
        want["use_t"].as_bool().unwrap(),
        "{label}: use_t"
    );
    assert!(want["df_resid_inference"].is_null(), "{label}: fixture");
    assert_eq!(res.df_resid_inference, None, "{label}");
    close_vec(&format!("{label} bse"), &res.bse, &want["bse"]);
    close_vec(&format!("{label} pvalues"), &res.pvalues, &want["pvalues"]);
    let (lo, hi) = res.conf_int(0.05).unwrap();
    close_vec(&format!("{label} ci lower"), &lo, &want["conf_int_lower"]);
    close_vec(&format!("{label} ci upper"), &hi, &want["conf_int_upper"]);
    close(
        &format!("{label} fvalue"),
        res.fvalue,
        nan_f64(&want["fvalue"]),
    );
    close(
        &format!("{label} f_pvalue"),
        res.f_pvalue,
        nan_f64(&want["f_pvalue"]),
    );
}

#[test]
fn ols_balanced() {
    run("cluster_ols_balanced");
}

#[test]
fn ols_unbalanced_unsorted_labels() {
    run("cluster_ols_unbalanced");
}

#[test]
fn ols_singleton_clusters() {
    run("cluster_ols_singletons");
}

#[test]
fn ols_mixed_cluster_sizes() {
    run("cluster_ols_mixed_sizes");
}

#[test]
fn ols_two_clusters() {
    run("cluster_ols_two_clusters");
}

#[test]
fn ols_three_slopes() {
    run("cluster_ols_three_slopes");
}

#[test]
fn wls_balanced() {
    run("cluster_wls_balanced");
}

#[test]
fn wls_unbalanced() {
    run("cluster_wls_unbalanced");
}

#[test]
fn gls_unbalanced() {
    run("cluster_gls_unbalanced");
}

#[test]
fn ols_no_constant() {
    run("cluster_ols_no_constant");
}

#[test]
fn ols_implicit_constant_has_nan_f() {
    run("cluster_ols_implicit_constant");
}

#[test]
fn ols_constant_only_has_nan_f() {
    run("cluster_ols_constant_only");
}

#[test]
fn ols_rank_deficient() {
    run("cluster_ols_rank_deficient");
}

#[test]
fn two_way_panel() {
    run("cluster2_ols_panel");
}

#[test]
fn two_way_unbalanced() {
    run("cluster2_ols_unbalanced");
}

#[test]
fn two_way_wls() {
    run("cluster2_wls_unbalanced");
}

#[test]
fn two_way_negative_variance_gives_nan_bse() {
    run("cluster2_ols_negative_variance");
    let f = load("cluster2_ols_negative_variance");
    let want = nan_floats(&f["variants"]["grc_uc1_dc1"]["bse"]);
    assert!(want.iter().any(|b| b.is_nan()), "the fixture has a NaN bse");
}

/// A cluster covariance with `use_correction=False` and `df_correction=False` of a model
/// whose design has as many columns as observations (rank deficient): statsmodels returns
/// the numbers, and so do we.
#[test]
fn nobs_equals_columns_without_correction() {
    let f = load("cluster_errors");
    let want = &f["nobs_equals_columns_no_correction"];
    assert!(want["raises"].is_null());
    let res = Ols::new(vector(&f, "y_small"), matrix(&f, "x_small"))
        .unwrap()
        .fit()
        .unwrap();
    let opts = ClusterOptions::new().use_correction(false);
    let cl = res
        .get_robustcov_results_cluster(&[0, 1, 2], &opts)
        .unwrap();
    close_vec("bse", &cl.bse, &want["bse"]);
    assert_eq!(cl.df_resid_inference, want["df_resid_inference"].as_f64());
}

/// Labels of any hashable type give the numbers of the integer labels.
#[test]
fn label_types_do_not_matter() {
    let f = load("cluster_ols_unbalanced");
    let m = Ols::new(vector(&f, "y"), matrix(&f, "x")).unwrap();
    let ints: Vec<i64> = f["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    let o = ClusterOptions::new();
    let base = m.fit_cluster(&ints, &o).unwrap();
    let strings: Vec<String> = ints.iter().map(|g| format!("firm-{g}")).collect();
    let small: Vec<u32> = ints.iter().map(|g| *g as u32).collect();
    let negative: Vec<i32> = ints.iter().map(|g| -(*g as i32)).collect();
    for cl in [
        m.fit_cluster(&strings, &o).unwrap(),
        m.fit_cluster(&small, &o).unwrap(),
        m.fit_cluster(&negative, &o).unwrap(),
    ] {
        assert_eq!(cl.bse, base.bse);
        assert_eq!(cl.cov_params, base.cov_params);
    }
}
