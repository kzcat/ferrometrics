//! Parity tests for `wald_test_terms` and `t_test_pairwise` against statsmodels 0.14.6
//! (`LikelihoodModelResults.wald_test_terms` and `.t_test_pairwise`). Regenerate the fixture
//! with `uv run tools/gen_fixtures.py stats_contrast_terms`.

mod parity_formula_common;

use ferrometrics::formula::{DataFrame, glm, logit, ols, probit};
use ferrometrics::genmod::Family;
use ferrometrics::regression::{CovType, Ols};
use ferrometrics::stats::contrast::{
    MultiCompResult, TTestPairwiseOptions, WaldDistribution, WaldTestTermsOptions,
    WaldTestTermsResults,
};
use ferrometrics::stats::multitest::MultiTestMethod;
use nalgebra::{DMatrix, DVector};
use parity_formula_common::*;
use serde_json::Value;

/// The project default. OLS is closed-form; Logit, Probit (Newton) and the Poisson GLM
/// (IRLS) reach the same estimates as statsmodels to about 1e-9 (`parity_formula_models`
/// checks them at 1e-8), so the tests built on them hold at 1e-7 as well.
const PARITY_TOL: f64 = 1e-7;

fn matrix(v: &Value) -> DMatrix<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(floats).collect();
    let ncols = rows.first().map_or(0, Vec::len);
    DMatrix::from_fn(rows.len(), ncols, |i, j| rows[i][j])
}

fn wald_options(case: &Value) -> WaldTestTermsOptions {
    let mut opts = WaldTestTermsOptions::new().skip_single(case["skip_single"].as_bool().unwrap());
    for c in strings(&case["combine_terms"]) {
        opts = opts.combine_term(c);
    }
    for e in case["extra_constraints"].as_array().unwrap() {
        opts = opts.extra_constraint(e[0].as_str().unwrap(), matrix(&e[1]));
    }
    opts
}

fn check_wald(label: &str, case: &Value, got: ferrometrics::Result<WaldTestTermsResults>) {
    let label = format!(
        "{label}: wald_test_terms(skip_single={}, combine_terms={}, extra={})",
        case["skip_single"], case["combine_terms"], case["extra_constraints"]
    );
    if let Some(e) = case.get("error") {
        assert!(got.is_err(), "{label}: statsmodels raised {e}, got {got:?}");
        return;
    }
    let got = got.unwrap_or_else(|e| panic!("{label}: {e}"));
    let want_dist = match case["distribution"].as_str().unwrap() {
        "F" => WaldDistribution::F,
        "chi2" => WaldDistribution::ChiSquared,
        other => panic!("{other}"),
    };
    assert_eq!(got.distribution, want_dist, "{label}");
    let names: Vec<&str> = got.table.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, strings(&case["names"]), "{label}: names");
    let stat: Vec<f64> = got.table.iter().map(|r| r.statistic).collect();
    let pval: Vec<f64> = got.table.iter().map(|r| r.pvalue).collect();
    check_slice(
        &format!("{label}: statistic"),
        &stat,
        &floats(&case["statistic"]),
        PARITY_TOL,
    );
    check_slice(
        &format!("{label}: pvalue"),
        &pval,
        &floats(&case["pvalue"]),
        PARITY_TOL,
    );
    let df: Vec<u64> = got.table.iter().map(|r| r.df_constraint as u64).collect();
    let want_df: Vec<u64> = case["df_constraint"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(df, want_df, "{label}: df_constraint");
    if case["df_denom"].is_null() {
        assert!(got.table.iter().all(|r| r.df_denom.is_none()), "{label}");
    } else {
        let dd: Vec<f64> = got.table.iter().map(|r| r.df_denom.unwrap()).collect();
        check_slice(
            &format!("{label}: df_denom"),
            &dd,
            &floats(&case["df_denom"]),
            PARITY_TOL,
        );
    }
}

fn pairwise_options(case: &Value) -> TTestPairwiseOptions {
    let methods: Vec<MultiTestMethod> = strings(&case["method"])
        .iter()
        .map(|m| m.parse().unwrap())
        .collect();
    let mut opts = TTestPairwiseOptions::new()
        .method(methods)
        .alpha(case["alpha"].as_f64().unwrap());
    if !case["factor_labels"].is_null() {
        opts = opts.factor_labels(strings(&case["factor_labels"]));
    }
    opts
}

fn check_pairwise(label: &str, case: &Value, got: ferrometrics::Result<MultiCompResult>) {
    let label = format!(
        "{label}: t_test_pairwise({}, method={}, alpha={}, factor_labels={})",
        case["term"], case["method"], case["alpha"], case["factor_labels"]
    );
    if let Some(e) = case.get("error") {
        assert!(got.is_err(), "{label}: statsmodels raised {e}, got {got:?}");
        return;
    }
    let got = got.unwrap_or_else(|e| panic!("{label}: {e}"));
    assert_eq!(
        got.use_t,
        case["use_t"].as_bool().unwrap(),
        "{label}: use_t"
    );
    assert_eq!(
        got.contrast_labels,
        strings(&case["names"]),
        "{label}: names"
    );
    let names: Vec<&str> = got.result_frame.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, strings(&case["names"]), "{label}: row names");
    assert_eq!(got.term, case["term"].as_str().unwrap());
    let col = |f: fn(&ferrometrics::stats::contrast::MultiCompRow) -> f64| -> Vec<f64> {
        got.result_frame.iter().map(f).collect()
    };
    for (n, g) in [
        ("coef", col(|r| r.coef)),
        ("std_err", col(|r| r.std_err)),
        ("tvalue", col(|r| r.tvalue)),
        ("pvalue", col(|r| r.pvalue)),
        ("conf_int_low", col(|r| r.conf_int_low)),
        ("conf_int_upp", col(|r| r.conf_int_upp)),
    ] {
        check_slice(&format!("{label}: {n}"), &g, &floats(&case[n]), PARITY_TOL);
    }
    let want_p = case["pvalue_corrected"].as_array().unwrap();
    let want_r = case["reject"].as_array().unwrap();
    assert_eq!(got.method.len(), want_p.len(), "{label}");
    for (m, (wp, wr)) in want_p.iter().zip(want_r).enumerate() {
        let gp: Vec<f64> = got
            .result_frame
            .iter()
            .map(|r| r.pvalue_corrected[m])
            .collect();
        check_slice(
            &format!("{label}: pvalue-{m}"),
            &gp,
            &floats(wp),
            PARITY_TOL,
        );
        let gr: Vec<bool> = got.result_frame.iter().map(|r| r.reject[m]).collect();
        let wr: Vec<bool> = wr
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(gr, wr, "{label}: reject-{m}");
    }
    for (n, g) in [
        ("contrasts", &got.contrasts),
        ("term_encoding_matrix", &got.term_encoding_matrix),
    ] {
        let w = matrix(&case[n]);
        assert_eq!(g.shape(), w.shape(), "{label}: {n} shape");
        check_slice(
            &format!("{label}: {n}"),
            g.as_slice(),
            w.as_slice(),
            PARITY_TOL,
        );
    }
}

/// The fitted results of one model, with the two methods under test.
trait TermTests {
    fn exog_names(&self) -> &[String];
    fn params(&self) -> &DVector<f64>;
    fn design(&self) -> Option<&ferrometrics::formula::DesignInfo>;
    fn wald(&self, o: &WaldTestTermsOptions) -> ferrometrics::Result<WaldTestTermsResults>;
    fn pairwise(&self, t: &str, o: &TTestPairwiseOptions) -> ferrometrics::Result<MultiCompResult>;
}

macro_rules! term_tests {
    ($t:ty) => {
        impl TermTests for $t {
            fn exog_names(&self) -> &[String] {
                &self.exog_names
            }
            fn params(&self) -> &DVector<f64> {
                &self.params
            }
            fn design(&self) -> Option<&ferrometrics::formula::DesignInfo> {
                self.design_info.as_ref()
            }
            fn wald(&self, o: &WaldTestTermsOptions) -> ferrometrics::Result<WaldTestTermsResults> {
                self.wald_test_terms_with(o)
            }
            fn pairwise(
                &self,
                t: &str,
                o: &TTestPairwiseOptions,
            ) -> ferrometrics::Result<MultiCompResult> {
                self.t_test_pairwise_with(t, o)
            }
        }
    };
}
term_tests!(ferrometrics::regression::RegressionResults);
term_tests!(ferrometrics::discrete::BinaryResults);
term_tests!(ferrometrics::genmod::GlmResults);

fn fit_model(m: &Value, df: &DataFrame) -> Box<dyn TermTests> {
    let formula = m["formula"].as_str().unwrap();
    match (m["kind"].as_str().unwrap(), m["cov_type"].as_str()) {
        ("ols", None) => Box::new(ols(formula, df).unwrap().fit().unwrap()),
        ("ols", Some("HC1")) => Box::new(ols(formula, df).unwrap().fit_cov(CovType::Hc1).unwrap()),
        ("logit", None) => Box::new(logit(formula, df).unwrap().fit().unwrap()),
        ("probit", None) => Box::new(probit(formula, df).unwrap().fit().unwrap()),
        ("poisson", None) => Box::new(glm(formula, df, Family::Poisson).unwrap().fit().unwrap()),
        other => panic!("unexpected model {other:?}"),
    }
}

#[test]
fn formula_models_match_statsmodels() {
    let f = load("stats_contrast_terms");
    let df = frame(&f["data"]);
    let models = f["models"].as_array().unwrap();
    let (mut n_wald, mut n_pair) = (0, 0);
    for m in models {
        let name = m["name"].as_str().unwrap();
        let res = fit_model(m, &df);
        assert_eq!(res.exog_names(), strings(&m["exog_names"]), "{name}");
        check_slice(
            &format!("{name}: params"),
            res.params().as_slice(),
            &floats(&m["params"]),
            PARITY_TOL,
        );
        let design = res
            .design()
            .unwrap_or_else(|| panic!("{name}: no design_info"));
        assert_eq!(
            design.term_names(),
            strings(&m["term_names"]),
            "{name}: term_names"
        );
        let slices: Vec<(usize, usize)> = design
            .term_name_slices()
            .into_iter()
            .map(|(_, r)| (r.start, r.end))
            .collect();
        let want: Vec<(usize, usize)> = m["term_slices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                (
                    s[0].as_u64().unwrap() as usize,
                    s[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        assert_eq!(slices, want, "{name}: term_name_slices");
        for case in m["wald"].as_array().unwrap() {
            check_wald(name, case, res.wald(&wald_options(case)));
            n_wald += 1;
        }
        for case in m["pairwise"].as_array().unwrap() {
            check_pairwise(
                name,
                case,
                res.pairwise(case["term"].as_str().unwrap(), &pairwise_options(case)),
            );
            n_pair += 1;
        }
    }
    assert_eq!(models.len(), 14);
    assert!(
        n_wald > 100 && n_pair > 350,
        "{n_wald} wald, {n_pair} pairwise cases"
    );
}

#[test]
fn every_multipletests_method_is_covered() {
    let f = load("stats_contrast_terms");
    let methods: Vec<MultiTestMethod> = strings(&f["methods"])
        .iter()
        .map(|m| m.parse().unwrap())
        .collect();
    for m in [
        MultiTestMethod::Bonferroni,
        MultiTestMethod::Sidak,
        MultiTestMethod::HolmSidak,
        MultiTestMethod::Holm,
        MultiTestMethod::SimesHochberg,
        MultiTestMethod::Hommel,
        MultiTestMethod::FdrBh,
        MultiTestMethod::FdrBy,
        MultiTestMethod::FdrTsbh,
        MultiTestMethod::FdrTsbky,
        MultiTestMethod::FdrGbs,
    ] {
        assert!(methods.contains(&m), "{m:?} is not in the fixture");
    }
}

#[test]
fn array_model_matches_statsmodels() {
    let f = load("stats_contrast_terms");
    let a = &f["array"];
    let x = matrix(&a["x"]);
    let y = DVector::from_vec(floats(&a["y"]));
    let res = Ols::new(y, x).unwrap().fit().unwrap();
    assert_eq!(res.exog_names, strings(&a["exog_names"]));
    assert!(res.design_info.is_none());
    for case in a["wald"].as_array().unwrap() {
        check_wald("array", case, res.wald_test_terms_with(&wald_options(case)));
    }
    for case in a["pairwise"].as_array().unwrap() {
        check_pairwise(
            "array",
            case,
            res.t_test_pairwise_with(case["term"].as_str().unwrap(), &pairwise_options(case)),
        );
    }
}
