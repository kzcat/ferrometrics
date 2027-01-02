//! Case loading, comparison and reporting shared by the differential handlers.
//!
//! Input format: see `tools/differential/common.py`. All floats are JSON strings
//! (parsed exactly with `str::parse`), expected values are flat dicts.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use ferrometrics::Error;
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

/// Default relative tolerance, as in the parity tests (`tests/parity_*`).
pub const TOL: f64 = 1e-7;
/// Absolute floor, as a fraction of the field's largest expected magnitude. The parity
/// tests use an absolute 1e-12 on O(1) data; random data spans 1e-6..1e6 so the
/// floor is made scale-free.
pub const ABS_FLOOR: f64 = 1e-12;

/// Tolerance for closed-form linear algebra (SVD / QR based) on a design whose
/// condition number (of the singular values above the pinv cut-off) is `cond`:
/// both implementations lose about `cond * eps` digits, but in different places,
/// so allow `COND_FACTOR * cond` (about 225 ulp per unit of condition number; the largest
/// observed R-squared error was 1.1e-14 * cond, at cond 1.3e7) and
/// never less than [`TOL`].
pub fn cond_tol(cond: f64) -> f64 {
    const COND_FACTOR: f64 = 5e-14;
    (COND_FACTOR * cond).max(TOL)
}

/// Tolerance for sandwich covariances (HC0-HC3, HAC) and everything derived from
/// them (bse, t, p, confidence limits, robust F). statsmodels forms `(X'X)^-1`
/// explicitly for HAC (and its HC2/HC3 leverages lose digits the same way), so
/// its error grows like `eps * cond^2`, not `eps * cond`. Checked against a 60 digit
/// mpmath computation (`tools/differential/mpref.py`): for cond 2.9e6 statsmodels' HAC
/// bse is off by 4e-4 while this crate is within 1e-10; for cond 1.2e6 statsmodels'
/// HC3 bse is off by 2.5e-5, ferrometrics by 1e-10. The observed statsmodels error is
/// 1e-17..5e-17 * cond^2. Rust's error is smaller but not zero: residuals `y - X b` of a
/// nearly collinear design carry rounding noise of `eps * |y| / |e|`, which both sides
/// feed into the sandwich (n = 6, cond 8.5e4: Rust 1.6e-7, statsmodels 6e-7 off the true
/// bse). Allow `4e-15 * cond^2` (largest observed ratio of the
/// statsmodels error to `cond^2`: 5e-16, at cond 1.9e6 with lognormal weights).
pub fn cond2_tol(cond: f64) -> f64 {
    cond2_tol_scaled(cond, 1.0)
}

/// [`cond2_tol`] with `scale` on the `cond^2` term only: the floor [`cond_tol`] stays.
pub fn cond2_tol_scaled(cond: f64, scale: f64) -> f64 {
    const COND2_FACTOR: f64 = 4e-15;
    (scale * COND2_FACTOR * cond * cond).max(cond_tol(cond))
}

/// The part of the largest change of `t_i = b_i / se_i` that comes from `se_i` being off by up
/// to `se_abs`, when `b_i` is off by up to `b_abs` at the same time. The largest change is
/// `(|b_i| + b_abs) / (se_i - se_abs) - |b_i| / se_i`, which is `b_abs / se_i` (the caller's
/// term for `b`) plus `(|b_i| + b_abs) se_abs / (se_i (se_i - se_abs))` (returned here). It is
/// infinite (not comparable) when `se_abs >= se_i`; the NaN and infinity classes of the t
/// values are still compared. The `bse` fields pass on a norm-wise absolute floor (by default
/// [`ABS_FLOOR`] times the largest standard error), so a standard error that is rounding noise
/// next to the others passes there, and its t value (and p value) needs the same allowance.
/// Seed 20261221, glm index 59 (binomial, Cauchy link, HAC, n = 9): bse 1.2e-11 next to 0.24,
/// a variance 2.6e-21 times the largest; from the same inputs and pinned versions statsmodels
/// gives t = -7.163751e10 on the CI runner and -7.163641e10 (ferrometrics' value) on another
/// machine. For ordinary coefficients it is about `se_abs / se_i` times `|t_i|`.
pub fn t_abs_from_bse(params: &[f64], bse: &[f64], b_abs: f64, se_abs: f64) -> Vec<f64> {
    params
        .iter()
        .zip(bse)
        .map(|(b, &se)| {
            let num = b.abs() + b_abs;
            if se <= 0.0 || se_abs <= 0.0 || !se.is_finite() || num == 0.0 {
                0.0
            } else if se_abs >= se {
                f64::INFINITY
            } else {
                num * (se_abs / se) / (se - se_abs)
            }
        })
        .collect()
}

/// Largest slope of a two-sided p-value in its t statistic: `2 * phi(0)` = 0.798 for the
/// normal distribution. It bounds the t distributions too: their density at 0 is lower
/// (slope 0.637 for 1 degree of freedom, 0.778 for 10).
pub const P_SLOPE: f64 = 0.8;

#[test]
fn t_abs_from_bse_is_the_exact_bound() {
    let (b_abs, se_abs) = (1e-8, 1e-3);
    let params = [2.0, -0.5, 0.0, 1.0, 1.0, 1.0];
    let bse = [0.5, 0.01, 0.002, 1e-3, 0.0, f64::NAN];
    let got = t_abs_from_bse(&params, &bse, b_abs, se_abs);
    for i in 0..3 {
        let (b, se) = (params[i], bse[i]);
        // the worst case moves b away from zero and se down
        let exact = (b.abs() + b_abs) / (se - se_abs) - b.abs() / se;
        let total = b_abs / se + got[i];
        assert!(
            (total - exact).abs() <= 1e-12 * exact,
            "{i}: {total} vs {exact}"
        );
    }
    assert!(
        got[2] > 0.0,
        "a zero coefficient still moves by b_abs / (se - se_abs)"
    );
    assert!(got[3].is_infinite(), "se_abs >= se: not comparable");
    assert_eq!(&got[4..], &[0.0, 0.0], "no standard error: nothing to add");
    assert_eq!(t_abs_from_bse(&[1.0], &[0.5], 1e-8, 0.0), vec![0.0]);
}

/// Largest magnitude in `vals` (finite entries), used for norm-wise absolute floors.
pub fn max_abs(vals: &[f64]) -> f64 {
    vals.iter()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// A tolerance above [`MAX_TOL`] would not check anything meaningful: the field is
/// skipped (infinite tolerance; NaN/inf classes are still compared) and the case is
/// counted as `relaxed`.
pub fn clamp_tol(t: f64) -> f64 {
    if t > MAX_TOL { f64::INFINITY } else { t }
}

/// Upper end of the condition-number-scaled tolerances. Beyond this the comparison
/// only catches gross errors; such cases are counted as `relaxed`.
pub const MAX_TOL: f64 = 0.05;

#[derive(Debug)]
pub struct Case {
    pub model: String,
    pub seed: i64,
    pub index: i64,
    pub kind: String,
    pub input: Value,
    pub expected: Option<Value>,
    pub sm_error: Option<String>,
    pub divergence: Option<String>,
    pub meta: Value,
    pub line: usize,
}

pub fn parse_f64(v: &Value) -> f64 {
    match v {
        Value::String(s) => s
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("bad float string {s:?}")),
        Value::Number(n) => n.as_f64().unwrap(),
        Value::Null => f64::NAN,
        other => panic!("not a float: {other}"),
    }
}

/// Flatten `x`, `[x]`, `[[x]]`... into a row-major list.
pub fn flatten(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flatten).collect(),
        other => vec![parse_f64(other)],
    }
}

impl Case {
    pub fn get(&self, key: &str) -> &Value {
        &self.input[key]
    }
    pub fn has(&self, key: &str) -> bool {
        !self.input[key].is_null()
    }
    pub fn f64(&self, key: &str) -> f64 {
        parse_f64(self.get(key))
    }
    pub fn opt_f64(&self, key: &str) -> Option<f64> {
        self.has(key).then(|| self.f64(key))
    }
    pub fn usize(&self, key: &str) -> usize {
        self.get(key)
            .as_u64()
            .unwrap_or_else(|| panic!("input.{key} is not an integer")) as usize
    }
    pub fn opt_usize(&self, key: &str) -> Option<usize> {
        self.has(key).then(|| self.usize(key))
    }
    pub fn str(&self, key: &str) -> &str {
        self.get(key)
            .as_str()
            .unwrap_or_else(|| panic!("input.{key} is not a string"))
    }
    pub fn bool(&self, key: &str) -> bool {
        self.get(key).as_bool().unwrap_or(false)
    }
    pub fn opt_bool(&self, key: &str) -> Option<bool> {
        self.get(key).as_bool()
    }
    pub fn vec(&self, key: &str) -> Vec<f64> {
        flatten(self.get(key))
    }
    pub fn dvec(&self, key: &str) -> DVector<f64> {
        DVector::from_vec(self.vec(key))
    }
    pub fn matrix(&self, key: &str) -> DMatrix<f64> {
        matrix_of(self.get(key))
    }
    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta.get(key).filter(|v| !v.is_null()).map(parse_f64)
    }
    pub fn meta_bool(&self, key: &str) -> bool {
        self.meta[key].as_bool().unwrap_or(false)
    }
    pub fn gray(&self) -> bool {
        self.meta_bool("gray")
    }
}

/// Matrix from an array of rows. An empty array gives a 0 x 0 matrix.
pub fn matrix_of(v: &Value) -> DMatrix<f64> {
    let rows: Vec<Vec<f64>> = v
        .as_array()
        .unwrap_or_else(|| panic!("not a matrix: {v}"))
        .iter()
        .map(flatten)
        .collect();
    let nc = rows.first().map_or(0, Vec::len);
    DMatrix::from_row_iterator(rows.len(), nc, rows.into_iter().flatten())
}

/// A named group of numbers computed by Rust, compared with `expected[name]`.
pub struct Field {
    pub name: String,
    pub vals: Vec<f64>,
    pub tol: f64,
    /// Absolute floor; default is `ABS_FLOOR` times the largest expected magnitude.
    pub abs: Option<f64>,
    /// Per-entry absolute floor (overrides `abs`), for quantities that are a sum of
    /// terms with different magnitudes (confidence limits `b -+ t * se`).
    pub abs_each: Option<Vec<f64>>,
}

#[derive(Default)]
pub struct Out {
    pub fields: Vec<Field>,
    /// Extra context printed with a mismatch (for example the iteration count).
    pub notes: Vec<String>,
}

impl Out {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, name: &str, vals: impl IntoIterator<Item = f64>, tol: f64) -> &mut Self {
        self.fields.push(Field {
            name: name.into(),
            vals: vals.into_iter().collect(),
            tol,
            abs: None,
            abs_each: None,
        });
        self
    }
    pub fn with_abs_each(&mut self, abs_each: Vec<f64>) -> &mut Self {
        self.fields.last_mut().unwrap().abs_each = Some(abs_each);
        self
    }
    pub fn push_abs(
        &mut self,
        name: &str,
        vals: impl IntoIterator<Item = f64>,
        tol: f64,
        abs: f64,
    ) -> &mut Self {
        self.push(name, vals, tol);
        self.fields.last_mut().unwrap().abs = Some(abs);
        self
    }
    pub fn scalar(&mut self, name: &str, v: f64, tol: f64) -> &mut Self {
        self.push(name, [v], tol)
    }
    pub fn matrix(&mut self, name: &str, m: &DMatrix<f64>, tol: f64) -> &mut Self {
        // row-major, like the JSON
        let mut v = Vec::with_capacity(m.len());
        for i in 0..m.nrows() {
            for j in 0..m.ncols() {
                v.push(m[(i, j)]);
            }
        }
        self.push(name, v, tol)
    }
}

pub type Handler = fn(&Case) -> Result<Out, Error>;

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub cases: usize,
    pub passed: usize,
    pub mismatches: usize,
    pub rust_err_vs_sm_ok: usize,
    pub sm_error_cases: usize,
    pub sm_error_rust_err: usize,
    pub sm_error_rust_ok: usize,
    pub sm_nonfinite_cases: usize,
    pub sm_nonfinite_rust_err: usize,
    pub documented_divergences: usize,
    pub gray_mismatches: usize,
    pub panics: usize,
    pub relaxed_tol: usize,
}

impl Stats {
    pub fn failures(&self) -> usize {
        self.mismatches + self.rust_err_vs_sm_ok + self.panics
    }
}

enum Verdict {
    Pass {
        relaxed: bool,
    },
    Mismatch(String),
    RustErr(String),
    Panic(String),
    Documented,
    SmErrBothErr,
    SmErrRustOk,
    /// statsmodels non-finite, Rust returned `Err` (rejecting the degenerate fit)
    NonFiniteRustErr,
    Gray(String),
}

fn close(g: f64, e: f64, tol: f64, abs: f64) -> bool {
    if tol.is_infinite() {
        return true; // field skipped, see `clamp_tol`
    }
    if e.is_nan() || g.is_nan() {
        return e.is_nan() && g.is_nan();
    }
    if e.is_infinite() || g.is_infinite() {
        return e == g;
    }
    (g - e).abs() <= abs.max(tol * g.abs().max(e.abs()))
}

fn compare(case: &Case, expected: &Value, out: &Out) -> Result<bool, String> {
    let mut bad = String::new();
    let mut relaxed = false;
    for f in &out.fields {
        let ev = &expected[&f.name];
        if ev.is_null() {
            continue; // not recorded for this case
        }
        let exp = flatten(ev);
        if case.meta["sm_field_errors"][&f.name].is_string() {
            continue; // statsmodels raised for this field: nothing to compare
        }
        if exp.len() != f.vals.len() {
            let _ = writeln!(
                bad,
                "  {}: length {} (rust) vs {} (statsmodels)",
                f.name,
                f.vals.len(),
                exp.len()
            );
            continue;
        }
        let scale = exp
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let abs = f.abs.unwrap_or(ABS_FLOOR * scale);
        // An entry with an infinite absolute floor (`t_abs_from_bse`) is not compared either.
        relaxed |= f.tol.is_infinite()
            || abs.is_infinite()
            || f.abs_each
                .as_ref()
                .is_some_and(|a| a.iter().any(|v| v.is_infinite()));
        let mut shown = 0;
        for (i, (g, e)) in f.vals.iter().zip(&exp).enumerate() {
            let abs_i = f.abs_each.as_ref().map_or(abs, |a| a[i]);
            if !close(*g, *e, f.tol, abs_i) {
                if shown < 3 {
                    let rel = (g - e).abs() / g.abs().max(e.abs());
                    let _ = writeln!(
                        bad,
                        "  {}[{i}]: rust {g:e}, statsmodels {e:e} (rel diff {rel:.2e}, tol {:.1e})",
                        f.name, f.tol
                    );
                }
                shown += 1;
            }
        }
        if shown > 3 {
            let _ = writeln!(bad, "  {}: ... {} bad entries in total", f.name, shown);
        }
    }
    if !bad.is_empty() && std::env::var_os("FERROMETRICS_DIFF_VERBOSE").is_some() {
        for f in &out.fields {
            let exp = flatten(&expected[&f.name]);
            let n = f.vals.len().min(4);
            let _ = writeln!(
                bad,
                "  [verbose] {}: rust {:?} sm {:?}",
                f.name,
                &f.vals[..n],
                &exp[..n.min(exp.len())]
            );
        }
    }
    let _ = case;
    if bad.is_empty() {
        Ok(relaxed)
    } else {
        Err(bad)
    }
}

fn judge(case: &Case, handler: Handler) -> Verdict {
    let res = catch_unwind(AssertUnwindSafe(|| handler(case)));
    let res = match res {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "panic".into());
            return Verdict::Panic(msg);
        }
    };
    match (&case.expected, res) {
        (None, Err(_)) => Verdict::SmErrBothErr,
        (None, Ok(out)) => {
            let nonfinite: Vec<&str> = out
                .fields
                .iter()
                .filter(|f| f.vals.iter().any(|v| !v.is_finite()))
                .map(|f| f.name.as_str())
                .collect();
            if nonfinite.is_empty() {
                Verdict::SmErrRustOk
            } else if case.gray() || case.meta["err_ok"].is_string() {
                Verdict::Gray(format!(
                    "  statsmodels raised ({}) but Rust returned Ok with non-finite {nonfinite:?}\n",
                    case.sm_error.as_deref().unwrap_or("?")
                ))
            } else {
                Verdict::Mismatch(format!(
                    "  statsmodels raised ({}) but Rust returned Ok with non-finite {nonfinite:?}\n",
                    case.sm_error.as_deref().unwrap_or("?")
                ))
            }
        }
        (Some(exp), Err(e)) => {
            if case.gray() {
                Verdict::Gray(format!(
                    "  Rust returned Err({e}) but statsmodels succeeded\n"
                ))
            } else if case.divergence.is_some() || case.meta["err_ok"].is_string() {
                Verdict::Documented
            } else if has_nonfinite(exp) {
                Verdict::NonFiniteRustErr
            } else {
                Verdict::RustErr(format!(
                    "  Rust returned Err({e}) but statsmodels succeeded\n"
                ))
            }
        }
        (Some(exp), Ok(out)) => {
            if let Some(d) = &case.divergence {
                return Verdict::Mismatch(format!(
                    "  documented divergence ({d}) but Rust returned Ok\n"
                ));
            }
            match compare(case, exp, &out) {
                Ok(relaxed) => Verdict::Pass { relaxed },
                Err(m) => {
                    let m = format!("{m}  note: {}\n", out.notes.join("; "));
                    if case.gray() || case.meta["err_ok"].is_string() {
                        Verdict::Gray(m)
                    } else {
                        Verdict::Mismatch(m)
                    }
                }
            }
        }
    }
}

fn has_nonfinite(expected: &Value) -> bool {
    expected.as_object().is_some_and(|o| {
        o.values()
            .any(|v| flatten(v).iter().any(|x| !x.is_finite()))
    })
}

pub fn load_cases(path: &Path) -> Vec<Case> {
    let f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    BufReader::new(f)
        .lines()
        .enumerate()
        .filter_map(|(i, l)| {
            let l = l.unwrap();
            if l.trim().is_empty() {
                return None;
            }
            let v: Value = serde_json::from_str(&l)
                .unwrap_or_else(|e| panic!("{}:{}: {e}", path.display(), i + 1));
            let opt_s = |k: &str| v[k].as_str().map(str::to_string);
            Some(Case {
                model: v["model"].as_str().unwrap().into(),
                seed: v["seed"].as_i64().unwrap(),
                index: v["index"].as_i64().unwrap(),
                kind: v["kind"].as_str().unwrap_or("").into(),
                input: v["input"].clone(),
                expected: (!v["expected"].is_null()).then(|| v["expected"].clone()),
                sm_error: opt_s("sm_error"),
                divergence: opt_s("divergence"),
                meta: v["meta"].clone(),
                line: i + 1,
            })
        })
        .collect()
}

/// Run every `*.jsonl` file in `dir` that has a handler. Returns (summary text,
/// report text, number of failures).
pub fn run_dir(dir: &Path, handlers: &[(&str, Handler)]) -> (String, String, usize) {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("FERROMETRICS_DIFF_DIR {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    files.sort();
    let mut summary = String::new();
    let mut report = String::new();
    let mut total_fail = 0;
    let mut by_model: BTreeMap<String, Stats> = BTreeMap::new();
    let max_print: usize = std::env::var("FERROMETRICS_DIFF_MAX_PRINT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15);
    for path in files {
        let model = path.file_stem().unwrap().to_string_lossy().to_string();
        let Some((_, handler)) = handlers.iter().find(|(m, _)| *m == model) else {
            let _ = writeln!(
                summary,
                "{model}: no handler in tests/differential, skipped"
            );
            continue;
        };
        let mut st = Stats::default();
        let mut printed = 0;
        for case in load_cases(&path) {
            st.cases += 1;
            if case.expected.as_ref().is_some_and(has_nonfinite) {
                st.sm_nonfinite_cases += 1;
            }
            if case.sm_error.is_some() {
                st.sm_error_cases += 1;
            }
            let (kind_label, detail) = match judge(&case, *handler) {
                Verdict::Pass { relaxed } => {
                    st.passed += 1;
                    st.relaxed_tol += usize::from(relaxed);
                    continue;
                }
                Verdict::Documented => {
                    st.documented_divergences += 1;
                    st.passed += 1;
                    continue;
                }
                Verdict::SmErrBothErr => {
                    st.sm_error_rust_err += 1;
                    st.passed += 1;
                    continue;
                }
                Verdict::SmErrRustOk => {
                    st.sm_error_rust_ok += 1;
                    st.passed += 1;
                    continue;
                }
                Verdict::NonFiniteRustErr => {
                    st.sm_nonfinite_rust_err += 1;
                    st.passed += 1;
                    continue;
                }
                Verdict::Gray(m) => {
                    st.gray_mismatches += 1;
                    ("GRAY (non-failing)", m)
                }
                Verdict::Mismatch(m) => {
                    st.mismatches += 1;
                    ("MISMATCH", m)
                }
                Verdict::RustErr(m) => {
                    st.rust_err_vs_sm_ok += 1;
                    ("RUST-ERR", m)
                }
                Verdict::Panic(m) => {
                    st.panics += 1;
                    ("PANIC", format!("  {m}\n"))
                }
            };
            let mut entry = String::new();
            let _ = writeln!(
                entry,
                "{kind_label} {model} kind={} seed={} index={}",
                case.kind, case.seed, case.index
            );
            let _ = writeln!(
                entry,
                "  reproduce: uv run tools/differential/gen.py --seed {} --models {model} --only-index {} --out /tmp/diff-repro",
                case.seed, case.index
            );
            let _ = writeln!(
                entry,
                "  inputs: {}:{}  meta: {}",
                path.display(),
                case.line,
                short_meta(&case.meta)
            );
            entry.push_str(&detail);
            report.push_str(&entry);
            if printed < max_print && kind_label != "GRAY (non-failing)" {
                summary.push_str(&entry);
                printed += 1;
            }
        }
        total_fail += st.failures();
        by_model.insert(model, st);
    }
    let mut table = String::new();
    let _ = writeln!(
        table,
        "\n{:<16} {:>6} {:>6} {:>8} {:>8} {:>8} {:>9} {:>6} {:>6} {:>6}",
        "model",
        "cases",
        "pass",
        "mismatch",
        "rustErr",
        "smError",
        "smNonFin",
        "doc",
        "gray",
        "panic"
    );
    for (m, s) in &by_model {
        let _ = writeln!(
            table,
            "{:<16} {:>6} {:>6} {:>8} {:>8} {:>8} {:>9} {:>6} {:>6} {:>6}",
            m,
            s.cases,
            s.passed,
            s.mismatches,
            s.rust_err_vs_sm_ok,
            s.sm_error_cases,
            s.sm_nonfinite_cases,
            s.documented_divergences,
            s.gray_mismatches,
            s.panics
        );
    }
    let _ = writeln!(
        table,
        "(smError: statsmodels raised, of which Rust Err / Ok: see below; smNonFin: statsmodels returned NaN/inf in some field;\n doc: documented divergence, Rust Err as expected; gray: mismatch on rank-cutoff-ambiguous input, not failing)"
    );
    for (m, s) in &by_model {
        let _ = writeln!(
            table,
            "{m}: smError -> Rust Err {} / Rust Ok (finite) {}; smNonFin -> Rust Err {}; cases with a field skipped for tolerance > 5% (ill-conditioned) {}",
            s.sm_error_rust_err, s.sm_error_rust_ok, s.sm_nonfinite_rust_err, s.relaxed_tol
        );
    }
    summary.push_str(&table);
    report.push_str(&table);
    (summary, report, total_fail)
}

fn short_meta(m: &Value) -> String {
    let s = m.to_string();
    if s.len() > 300 {
        format!("{}...", &s[..300])
    } else {
        s
    }
}
