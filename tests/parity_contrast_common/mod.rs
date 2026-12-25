//! Shared by `parity_stats_contrast_dependent.rs` and `parity_stats_contrast_constraints.rs`:
//! fit the model of a fixture spec (tools/fixtures/stats_contrast_dependent.py, `models()`)
//! with the ferrometrics estimator of the same name, optionally with named columns.
#![allow(dead_code)]

use ferrometrics::discrete::{BinaryResults, Logit, Probit};
use ferrometrics::genmod::{Family, Glm, GlmResults};
use ferrometrics::regression::{Gls, Ols, RegressionResults, Wls};
use ferrometrics::stats::contrast::{
    Constraint, ConstraintKey, LinearConstraint, TTestResults, WaldOptions, WaldTestResults,
};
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

/// patsy's `R` and `q` and ours come from the same floating-point operations in the same order,
/// so they are equal. What differs is the fixture: `serde_json` without its `float_roundtrip`
/// feature parses a decimal into a double that can be one unit in the last place off
/// (`1.6666666666666665` read as `1.6666666666666663`). Measured over every value of
/// `contrast_patsy.json`: the largest relative difference is 1.3e-16 (one value, one unit in the last place), so 1e-15
/// leaves room without hiding a real difference in the operations.
const PARSE_TOL: f64 = 1e-15;

/// A float of a constraint fixture: a number, or "nan", "inf" or "-inf".
pub fn dec(v: &Value) -> f64 {
    match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("unexpected string {other}"),
        None => v.as_f64().unwrap(),
    }
}

fn decs(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(dec).collect()
}

/// Rebuild the constraint-like object of `spec_of` in tools/fixtures/stats_contrast_constraints.py.
pub fn constraint_from(spec: &Value) -> Constraint {
    let matrix = |spec: &Value| {
        let shape = spec["shape"].as_array().unwrap();
        let (nr, nc) = (
            shape[0].as_u64().unwrap() as usize,
            shape[1].as_u64().unwrap() as usize,
        );
        let flat: Vec<f64> = spec["r"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(decs)
            .collect();
        assert_eq!(flat.len(), nr * nc);
        DMatrix::from_row_slice(nr, nc, &flat)
    };
    match spec["kind"].as_str().unwrap() {
        "str" => Constraint::Str(spec["value"].as_str().unwrap().to_string()),
        "strs" => Constraint::Strs(
            spec["value"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap().to_string())
                .collect(),
        ),
        "dict" => Constraint::Dict(
            spec["items"]
                .as_array()
                .unwrap()
                .iter()
                .map(|kv| {
                    let key = match kv[0].as_str() {
                        Some(name) => ConstraintKey::Name(name.to_string()),
                        None => ConstraintKey::Index(kv[0].as_i64().unwrap() as isize),
                    };
                    (key, dec(&kv[1]))
                })
                .collect(),
        ),
        "tuple" => {
            let q = DVector::from_vec(decs(&spec["q"]));
            if spec["q_scalar"].as_bool().unwrap() {
                // A scalar q has its own `From` impl.
                return (matrix(spec), q[0]).into();
            }
            (matrix(spec), q).into()
        }
        _ => matrix(spec).into(),
    }
}

/// Compare a `LinearConstraint` with what patsy built: equal, bit for bit apart from the sign
/// of zero (the same floating-point operations in the same order), NaN equal to NaN.
pub fn check_linear_constraint(what: &str, got: &LinearConstraint, want: &Value) {
    let want_r: Vec<Vec<f64>> = want["r"].as_array().unwrap().iter().map(decs).collect();
    let want_q = decs(&want["q"]);
    assert_eq!(got.coefs.nrows(), want_r.len(), "{what}: rows of R");
    assert_eq!(got.constants.len(), want_q.len(), "{what}: length of q");
    let same = |a: f64, b: f64| {
        a == b || (a.is_nan() && b.is_nan()) || ((a - b) / a.abs().max(b.abs())).abs() <= PARSE_TOL
    };
    for (i, row) in want_r.iter().enumerate() {
        assert_eq!(got.coefs.ncols(), row.len(), "{what}: columns of R");
        for (j, w) in row.iter().enumerate() {
            assert!(
                same(got.coefs[(i, j)], *w),
                "{what}: R[{i},{j}] = {} want {w}",
                got.coefs[(i, j)]
            );
        }
        assert!(
            same(got.constants[i], want_q[i]),
            "{what}: q[{i}] = {} want {}",
            got.constants[i],
            want_q[i]
        );
    }
}

impl Fitted {
    pub fn linear_constraint(&self, c: Constraint) -> ferrometrics::Result<LinearConstraint> {
        each!(self, m => m.linear_constraint(c))
    }
    pub fn t_test_constraint(
        &self,
        c: Constraint,
        use_t: Option<bool>,
    ) -> ferrometrics::Result<TTestResults> {
        each!(self, m => m.t_test_constraint(c, use_t))
    }
    pub fn f_test_constraint(&self, c: Constraint) -> ferrometrics::Result<WaldTestResults> {
        each!(self, m => m.f_test_constraint(c))
    }
    pub fn wald_test_constraint(
        &self,
        c: Constraint,
        use_f: Option<bool>,
    ) -> ferrometrics::Result<WaldTestResults> {
        each!(self, m => m.wald_test_constraint(c, use_f))
    }
}
