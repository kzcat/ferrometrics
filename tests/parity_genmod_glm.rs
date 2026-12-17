//! Parity tests for `ferrometrics::genmod::Glm` against statsmodels `GLM(...).fit()`.
//! Regenerate fixtures with `uv run tools/gen_fixtures.py genmod_glm`.

use ferrometrics::genmod::{Family, Glm, Link};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    family: String,
    link: String,
    #[serde(default)]
    y: Vec<f64>,
    #[serde(default)]
    successes: Vec<f64>,
    #[serde(default)]
    failures: Vec<f64>,
    #[serde(default)]
    offset: Option<Vec<f64>>,
    x: Vec<Vec<f64>>,
    params: Vec<f64>,
    bse: Vec<f64>,
    tvalues: Vec<f64>,
    pvalues: Vec<f64>,
    conf_int_lower: Vec<f64>,
    conf_int_upper: Vec<f64>,
    cov_params: Vec<Vec<f64>>,
    fittedvalues: Vec<f64>,
    llf: f64,
    llnull: f64,
    aic: f64,
    bic: f64,
    bic_deviance: f64,
    bic_llf: f64,
    deviance: f64,
    null_deviance: f64,
    pearson_chi2: f64,
    scale: f64,
    df_model: f64,
    df_resid: f64,
    nobs: f64,
    converged: bool,
    iterations: usize,
}

/// Relative tolerance for GLM results. Measured agreement is better than 1e-9, so
/// the default of 1e-7 is tightened to 1e-8.
///
/// IRLS stops once the deviance changes by less than 1e-8, so the iterates are only
/// that accurate in principle. statsmodels and this crate follow the same iteration
/// path (same starting values, weights and stopping rule, hence the same iteration
/// counts), but use different SVD/LAPACK routines, so tiny differences remain.
const TOL: f64 = 1e-8;

/// Absolute floor for values that are exactly zero or vanishingly small
/// (e.g. p-values that underflow to 0 in statsmodels).
const ABS: f64 = 1e-12;

fn close(g: f64, w: f64, tol: f64) -> bool {
    approx::relative_eq!(g, w, max_relative = tol, epsilon = ABS)
}

fn check_vec(name: &str, got: &DVector<f64>, want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(close(*g, *w, tol), "{name}[{i}]: got {g}, want {w}");
    }
}

fn check(name: &str, got: f64, want: f64, tol: f64) {
    assert!(close(got, want, tol), "{name}: got {got}, want {want}");
}

fn run(name: &str) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let f: Fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rows = f.x.len();
    let cols = f.x[0].len();
    let x = DMatrix::from_row_iterator(rows, cols, f.x.iter().flatten().copied());

    let family = match f.family.as_str() {
        "gaussian" => Family::Gaussian,
        "binomial" => Family::Binomial,
        "poisson" => Family::Poisson,
        "gamma" => Family::Gamma,
        other => panic!("unknown family {other}"),
    };
    let link = match f.link.as_str() {
        "identity" => Link::Identity,
        "log" => Link::Log,
        "logit" => Link::Logit,
        "probit" => Link::Probit,
        "inverse_power" => Link::InversePower,
        other => panic!("unknown link {other}"),
    };

    let mut model = if f.successes.is_empty() {
        Glm::new(DVector::from_vec(f.y.clone()), x, family).unwrap()
    } else {
        Glm::binomial_counts(
            &DVector::from_vec(f.successes.clone()),
            &DVector::from_vec(f.failures.clone()),
            x,
        )
        .unwrap()
    };
    model = model.link(link).unwrap();
    if let Some(off) = &f.offset {
        model = model.offset(DVector::from_vec(off.clone())).unwrap();
    }
    let res = model.fit().unwrap();

    assert_eq!(res.converged, f.converged, "converged");
    assert_eq!(res.iterations, f.iterations, "iterations");

    check_vec("params", &res.params, &f.params, TOL);
    check_vec("bse", &res.bse, &f.bse, TOL);
    check_vec("tvalues", &res.tvalues, &f.tvalues, TOL);
    check_vec("pvalues", &res.pvalues, &f.pvalues, TOL);
    let (lo, hi) = res.conf_int(0.05).unwrap();
    check_vec("conf_int_lower", &lo, &f.conf_int_lower, TOL);
    check_vec("conf_int_upper", &hi, &f.conf_int_upper, TOL);
    check_vec("fittedvalues", &res.fittedvalues, &f.fittedvalues, TOL);
    for (i, row) in f.cov_params.iter().enumerate() {
        for (j, w) in row.iter().enumerate() {
            let g = res.cov_params[(i, j)];
            // Off-diagonal covariances can be tiny relative to the diagonal.
            let scale = (res.cov_params[(i, i)] * res.cov_params[(j, j)]).sqrt();
            assert!(
                (g - w).abs() <= TOL * scale.max(w.abs()) + ABS,
                "cov_params[{i}][{j}]: got {g}, want {w}"
            );
        }
    }
    for (n, g, w) in [
        ("llf", res.llf, f.llf),
        ("llnull", res.llnull, f.llnull),
        ("aic", res.aic, f.aic),
        ("bic", res.bic, f.bic),
        ("bic_deviance", res.bic_deviance, f.bic_deviance),
        ("bic_llf", res.bic_llf, f.bic_llf),
        ("deviance", res.deviance, f.deviance),
        ("null_deviance", res.null_deviance, f.null_deviance),
        ("pearson_chi2", res.pearson_chi2, f.pearson_chi2),
        ("scale", res.scale, f.scale),
    ] {
        check(n, g, w, TOL);
    }
    for (n, g, w) in [
        ("df_model", res.df_model, f.df_model),
        ("df_resid", res.df_resid, f.df_resid),
        ("nobs", res.nobs, f.nobs),
    ] {
        check(n, g, w, 1e-12);
    }
}

#[test]
fn binomial_logit_star98_counts() {
    run("glm_binomial_star98");
}

#[test]
fn binomial_logit_spector() {
    run("glm_binomial_spector");
}

#[test]
fn binomial_probit_spector() {
    run("glm_binomial_probit_spector");
}

#[test]
fn binomial_logit_no_constant() {
    run("glm_binomial_noconst_synthetic");
}

#[test]
fn gamma_inverse_power_scotland() {
    run("glm_gamma_scotland");
}

#[test]
fn gamma_log_scotland() {
    run("glm_gamma_log_scotland");
}

#[test]
fn gamma_log_synthetic() {
    run("glm_gamma_log_synthetic");
}

#[test]
fn poisson_log() {
    run("glm_poisson_synthetic");
}

#[test]
fn poisson_log_with_offset() {
    run("glm_poisson_offset_synthetic");
}

#[test]
fn gaussian_identity() {
    run("glm_gaussian_synthetic");
}

#[test]
fn gaussian_log() {
    run("glm_gaussian_log_synthetic");
}

#[test]
fn rejects_invalid_link() {
    let x = DMatrix::from_element(3, 1, 1.0);
    let y = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    assert!(
        Glm::new(y, x, Family::Poisson)
            .unwrap()
            .link(Link::Logit)
            .is_err()
    );
}

#[test]
fn rejects_out_of_support_response() {
    let x = DMatrix::from_element(3, 1, 1.0);
    assert!(Glm::new(DVector::from_vec(vec![0.0, 1.0, 2.0]), x, Family::Binomial).is_err());
}
