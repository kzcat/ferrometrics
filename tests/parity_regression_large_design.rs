//! OLS and WLS on designs above the size at which `linalg::svd` switches to the
//! preconditioned Jacobi SVD (`n >= 2 p` and `n p^2 >= 1e6`, issue #20). Fixtures:
//! `uv run tools/gen_fixtures.py regression_large_design`.
//!
//! The designs are rebuilt here from the rule in that module (see its docstring): splitmix64
//! of the row, column and seed, 24-bit values in [-1, 1), and only exact sums and products,
//! so Rust and Python get the same doubles bit for bit (checked against the sum of the bit
//! patterns that the fixture records).
//!
//! Tolerance: the project default 1e-7, except for the ill-conditioned design (condition
//! number 1.6e8), see `ILL_TOL`.

mod parity_regression_common;

use ferrometrics::regression::{Ols, RegressionResults, Wls};
use nalgebra::{DMatrix, DVector};
use parity_regression_common::*;
use serde_json::Value;

/// For `large_ols_ill` (condition number 1.6e8, `cond * eps` = 3.6e-8). Measured against a
/// 60-digit mpmath solution of the normal equations (params and bse, largest relative
/// error): statsmodels 0.14.6 is 1.24e-7 off, ferrometrics 1.7e-8 (the old one-sided
/// Jacobi kernel: 6.4e-8). Rust and statsmodels differ by 1.07e-7 (old kernel: 6.0e-8), so
/// the default 1e-7 is below statsmodels' own error; allow 4 times it.
const ILL_TOL: f64 = 5e-7;

const K1: u64 = 0x9E37_79B9_7F4A_7C15;
const K2: u64 = 0xBF58_476D_1CE4_E5B9;
const K3: u64 = 0x94D0_49BB_1331_11EB;

fn hash(i: u64, j: u64, seed: u64) -> u64 {
    let mut z = i
        .wrapping_mul(K1)
        .wrapping_add(j.wrapping_mul(K2))
        .wrapping_add(seed.wrapping_mul(K3));
    z ^= z >> 30;
    z = z.wrapping_mul(K2);
    z ^= z >> 27;
    z = z.wrapping_mul(K3);
    z ^ (z >> 31)
}

fn u(i: u64, j: u64, seed: u64) -> f64 {
    ((hash(i, j, seed) >> 40) as i64 - (1 << 23)) as f64 / f64::from(1u32 << 23)
}

fn design(f: &Value) -> (DMatrix<f64>, DVector<f64>, DVector<f64>) {
    let kind = f["kind"].as_str().unwrap();
    let n = f["n"].as_u64().unwrap() as usize;
    let p = f["p"].as_u64().unwrap() as usize;
    let seed = f["seed"].as_u64().unwrap();
    let mut x = DMatrix::from_fn(n, p, |i, j| {
        if j == 0 {
            1.0
        } else {
            u(i as u64, j as u64, seed)
        }
    });
    for i in 0..n {
        let r = i as u64;
        if kind == "ill" {
            x[(i, p - 1)] = x[(i, 1)] + 2f64.powi(-26) * u(r, 50, seed);
        }
        if kind == "rankdef" {
            let c = (hash(r, 60, seed) % 5) as usize;
            for k in 0..5 {
                x[(i, 1 + k)] = f64::from(u8::from(c == k));
            }
            x[(i, p - 1)] = 2.0 * x[(i, 6)];
        }
    }
    let y = DVector::from_fn(n, |i, _| {
        u(i as u64, 99, seed) + 3.0 * x[(i, 1)] - 2.0 * x[(i, 2)] + x[(i, 3)]
    });
    let w = DVector::from_fn(n, |i, _| 1.5 + u(i as u64, 98, seed));
    let bits = |v: &mut dyn Iterator<Item = &f64>| {
        v.fold(0u64, |acc, e| acc.wrapping_add(e.to_bits()))
            .to_string()
    };
    assert_eq!(
        bits(&mut x.iter()),
        f["x_bits"].as_str().unwrap(),
        "design rule"
    );
    assert_eq!(bits(&mut y.iter()), f["y_bits"].as_str().unwrap(), "y rule");
    assert_eq!(
        bits(&mut w.iter()),
        f["w_bits"].as_str().unwrap(),
        "weights rule"
    );
    // Above the size at which `linalg::svd` takes the preconditioned path.
    assert!(n >= 2 * p && n * p * p >= 1_000_000, "{n} x {p}");
    (x, y, w)
}

fn fit(name: &str) -> (RegressionResults, Value) {
    let f = load(name);
    let (x, y, w) = design(&f);
    let res = if f["weighted"].as_bool().unwrap() {
        Wls::new(y, x, w).unwrap().fit().unwrap()
    } else {
        Ols::new(y, x).unwrap().fit().unwrap()
    };
    (res, f)
}

/// Largest relative difference over the compared fields, and the comparison itself.
fn check(name: &str, tol: f64) -> f64 {
    let (res, f) = fit(name);
    let rank = f["rank"].as_f64().unwrap();
    assert_eq!(res.df_model + res.k_constant as f64, rank, "{name}: rank");
    let mut worst: f64 = 0.0;
    let mut rel = |got: f64, want: f64| {
        worst = worst.max((got - want).abs() / want.abs().max(1e-300));
    };
    for key in ["params", "bse"] {
        let got = if key == "params" {
            &res.params
        } else {
            &res.bse
        };
        for (g, w) in got.iter().zip(floats(&f[key])) {
            rel(*g, w);
        }
    }
    for (key, got) in [
        ("df_model", res.df_model),
        ("df_resid", res.df_resid),
        ("ssr", res.ssr),
        ("llf", res.llf),
        ("rsquared", res.rsquared),
    ] {
        rel(got, f[key].as_f64().unwrap());
    }
    check_vec("params", &res.params, &floats(&f["params"]), tol);
    check_vec("bse", &res.bse, &floats(&f["bse"]), tol);
    for key in ["df_model", "df_resid", "ssr", "llf", "rsquared"] {
        let got = match key {
            "df_model" => res.df_model,
            "df_resid" => res.df_resid,
            "ssr" => res.ssr,
            "llf" => res.llf,
            _ => res.rsquared,
        };
        assert_close(key, got, f[key].as_f64().unwrap(), tol);
    }
    println!("{name}: largest relative difference {worst:e}");
    worst
}

#[test]
fn well_conditioned_ols() {
    check("large_ols_well", TOL);
}

#[test]
fn ill_conditioned_ols() {
    check("large_ols_ill", ILL_TOL);
}

#[test]
fn rank_deficient_ols_with_dummy_trap_and_duplicate() {
    check("large_ols_rankdef", TOL);
}

#[test]
fn well_conditioned_wls() {
    check("large_wls_well", TOL);
}
