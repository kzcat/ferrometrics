//! Shared by `parity_stats_contrast_dependent.rs` and `parity_stats_contrast_constraints.rs`:
//! fit the model of a fixture spec (tools/fixtures/stats_contrast_dependent.py, `models()`)
//! with the ferrometrics estimator of the same name, optionally with named columns.
#![allow(dead_code)]

use ferrometrics::discrete::{BinaryResults, Logit, Probit};
use ferrometrics::genmod::{Family, Glm, GlmResults};
use ferrometrics::regression::{Gls, Ols, RegressionResults, Wls};
use ferrometrics::stats::contrast::{TTestResults, WaldOptions, WaldTestResults};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

use crate::parity_hypothesis_common::Tests;
use crate::parity_regression_common::*;

/// One of the three results types.
pub enum Fitted {
    Reg(RegressionResults),
    Glm(GlmResults),
    Binary(BinaryResults),
}

/// Fit the spec `f`; `names` names the columns of the design matrix (statsmodels gets a
/// DataFrame with the same names).
pub fn fit_spec(f: &Value, names: Option<&[String]>) -> Fitted {
    let (y, x) = (vector(f, "y"), matrix(f, "x"));
    let names = names.map(<[String]>::to_vec);
    macro_rules! named {
        ($model:expr) => {{
            let model = $model.unwrap();
            match &names {
                Some(n) => model.with_names("y", n.clone()).unwrap(),
                None => model,
            }
        }};
    }
    match f["model"].as_str().unwrap() {
        "ols" => Fitted::Reg(named!(Ols::new(y, x)).fit().unwrap()),
        "wls" => Fitted::Reg(named!(Wls::new(y, x, vector(f, "weights"))).fit().unwrap()),
        "gls" => Fitted::Reg(named!(Gls::new(y, x, matrix(f, "sigma"))).fit().unwrap()),
        "glm" => {
            let family = match f["family"].as_str().unwrap() {
                "poisson" => Family::Poisson,
                _ => Family::Binomial,
            };
            Fitted::Glm(named!(Glm::new(y, x, family)).fit().unwrap())
        }
        "logit" => Fitted::Binary(named!(Logit::new(y, x)).fit().unwrap()),
        _ => Fitted::Binary(named!(Probit::new(y, x)).fit().unwrap()),
    }
}

macro_rules! each {
    ($self:ident, $m:ident => $e:expr) => {
        match $self {
            Fitted::Reg($m) => $e,
            Fitted::Glm($m) => $e,
            Fitted::Binary($m) => $e,
        }
    };
}

impl Fitted {
    pub fn exog_names(&self) -> &[String] {
        each!(self, m => &m.exog_names)
    }
}

impl Tests for Fitted {
    fn t_test_with(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_t: Option<bool>,
        cov_p: Option<&DMatrix<f64>>,
    ) -> ferrometrics::Result<TTestResults> {
        each!(self, m => m.t_test_with(r, q, use_t, cov_p))
    }
    fn f_test_with(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        cov_p: Option<&DMatrix<f64>>,
        invcov: Option<&DMatrix<f64>>,
    ) -> ferrometrics::Result<WaldTestResults> {
        each!(self, m => m.f_test_with(r, q, cov_p, invcov))
    }
    fn wald_test_with(
        &self,
        r: &DMatrix<f64>,
        q: Option<&DVector<f64>>,
        use_f: Option<bool>,
        options: &WaldOptions,
    ) -> ferrometrics::Result<WaldTestResults> {
        each!(self, m => m.wald_test_with(r, q, use_f, options))
    }
}
