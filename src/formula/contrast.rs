//! Contrast coding of categorical factors, a port of `patsy.contrasts`.
//!
//! A contrast turns the levels of a categorical factor into columns. Each
//! contrast has a full-rank form (used where the factor must carry its own
//! intercept, `code_with_intercept` in patsy) and a reduced-rank form (used
//! when the intercept or a lower-order term already spans the constant,
//! `code_without_intercept`). `design.rs` decides which form a factor gets.

use nalgebra::DMatrix;

use crate::error::{Error, Result};

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Formula(msg.into()))
}

/// A Python literal that names a level or a contrast argument.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Lit {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    None,
}

impl Lit {
    /// `patsy.contrasts._obj_to_readable_str`: strings as they are, everything
    /// else as Python's `repr`.
    pub(crate) fn label(&self) -> String {
        match self {
            Lit::Str(s) => s.clone(),
            Lit::Int(i) => i.to_string(),
            Lit::Float(v) => format!("{v:?}"),
            Lit::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Lit::None => "None".to_string(),
        }
    }

    /// The value as a level number, for literals that compare equal to numbers.
    pub(crate) fn num(&self) -> Option<Num> {
        match self {
            Lit::Int(i) => Some(Num::Int(*i)),
            Lit::Float(v) => Some(Num::Float(*v)),
            _ => None,
        }
    }

    /// The numeric value, for literals that compare equal to numbers.
    pub(crate) fn number(&self) -> Option<f64> {
        match self {
            Lit::Int(i) => Some(*i as f64),
            Lit::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Python repr, used in error messages.
    fn repr(&self) -> String {
        match self {
            Lit::Str(s) => format!("'{s}'"),
            other => other.label(),
        }
    }
}

/// The value of a numeric level. Integers stay integers because Python compares
/// an `int` with a `float` exactly, and `f64` cannot hold every `i64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Num {
    Int(i64),
    Float(f64),
}

impl Num {
    /// Python `==` between two numbers: exact, without rounding an `int` to a float.
    pub(crate) fn same(self, other: Num) -> bool {
        match (self, other) {
            (Num::Int(a), Num::Int(b)) => a == b,
            (Num::Float(a), Num::Float(b)) => a == b,
            (Num::Int(i), Num::Float(f)) | (Num::Float(f), Num::Int(i)) => {
                // 2^63 is the first float above `i64::MAX`.
                f.fract() == 0.0 && (-(2f64.powi(63))..2f64.powi(63)).contains(&f) && f as i64 == i
            }
        }
    }
}

/// The levels of a categorical factor: display labels, plus the numeric values
/// when the factor was made from numbers (so that `Treatment(2)` can name a
/// level by value, as Python's `2 in levels` does).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Levels<'a> {
    pub labels: &'a [String],
    pub nums: Option<&'a [Num]>,
}

impl Levels<'_> {
    fn len(&self) -> usize {
        self.labels.len()
    }

    /// Whether the level at `i` equals the literal (Python `==`).
    pub(crate) fn matches(&self, i: usize, lit: &Lit) -> bool {
        match (lit, self.nums) {
            (Lit::Str(s), None) => self.labels[i] == *s,
            (Lit::Bool(b), None) => self.labels[i] == if *b { "True" } else { "False" },
            (Lit::Bool(b), Some(n)) => n[i].same(Num::Int(i64::from(*b))),
            (Lit::Int(_) | Lit::Float(_), Some(n)) => lit.num().is_some_and(|l| l.same(n[i])),
            _ => false,
        }
    }

    /// `patsy.contrasts._get_level`: a level given by value, or, for integers
    /// that are not a level, by position (negative counts from the end).
    fn get_level(&self, lit: &Lit) -> Result<usize> {
        if let Some(i) = (0..self.len()).find(|&i| self.matches(i, lit)) {
            return Ok(i);
        }
        if let Lit::Int(i) = lit {
            let n = self.len() as i64;
            let j = if *i < 0 { i + n } else { *i };
            if !(0..n).contains(&j) {
                return err(format!("specified level {i} is out of range"));
            }
            return Ok(j as usize);
        }
        err(format!("specified level {} not found", lit.repr()))
    }

    fn names(&self, prefix: &str, idx: impl IntoIterator<Item = usize>) -> Vec<String> {
        idx.into_iter()
            .map(|i| format!("[{prefix}{}]", self.labels[i]))
            .collect()
    }
}

/// Coding of one categorical factor, as the `contrast` argument of `C()`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Contrast {
    /// `Treatment(reference=None)`: dummy coding against a reference level.
    Treatment(Option<Lit>),
    /// `Sum(omit=None)`: deviation coding, the last level omitted by default.
    Sum(Option<Lit>),
    /// `Helmert`.
    Helmert,
    /// `Poly(scores=None)`: orthogonal polynomials.
    Poly(Option<Vec<f64>>),
    /// `Diff`: backward differences.
    Diff,
}

/// Columns a factor expands into: column suffixes (`[T.b]`, `.Linear`) and the
/// value of each column for every level.
pub(crate) struct ContrastMatrix {
    pub suffixes: Vec<String>,
    /// `columns[c][level]`.
    pub columns: Vec<Vec<f64>>,
}

impl ContrastMatrix {
    fn from_fn(suffixes: Vec<String>, n: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let columns = (0..suffixes.len())
            .map(|c| (0..n).map(|i| f(i, c)).collect())
            .collect();
        Self { suffixes, columns }
    }

    /// Prepend a column of ones named `[mean]`-style by `name`.
    fn with_constant(mut self, name: String, n: usize) -> Self {
        self.suffixes.insert(0, name);
        self.columns.insert(0, vec![1.0; n]);
        self
    }
}

impl Default for Contrast {
    fn default() -> Self {
        Contrast::Treatment(None)
    }
}

impl Contrast {
    /// `code_with_intercept` (`intercept = true`) or `code_without_intercept`.
    pub(crate) fn code(&self, levels: &Levels, intercept: bool) -> Result<ContrastMatrix> {
        let n = levels.len();
        match self {
            Contrast::Treatment(reference) => {
                if intercept {
                    return Ok(ContrastMatrix::from_fn(
                        levels.names("", 0..n),
                        n,
                        |i, c| f64::from(u8::from(i == c)),
                    ));
                }
                let r = match reference {
                    None | Some(Lit::None) => 0,
                    Some(lit) => levels.get_level(lit)?,
                };
                let kept: Vec<usize> = (0..n).filter(|&i| i != r).collect();
                Ok(ContrastMatrix::from_fn(
                    levels.names("T.", kept.iter().copied()),
                    n,
                    |i, c| f64::from(u8::from(i == kept[c])),
                ))
            }
            Contrast::Sum(omit) => {
                let omit_i = match omit {
                    None | Some(Lit::None) => n.wrapping_sub(1),
                    Some(lit) => levels.get_level(lit)?,
                };
                // Row `omit_i` is all -1; the others are an identity with that
                // row removed.
                let kept: Vec<usize> = (0..n).filter(|&i| i != omit_i).collect();
                let m =
                    ContrastMatrix::from_fn(levels.names("S.", kept.iter().copied()), n, |i, c| {
                        if i == omit_i {
                            -1.0
                        } else {
                            f64::from(u8::from(i == kept[c]))
                        }
                    });
                Ok(if intercept {
                    m.with_constant("[mean]".into(), n)
                } else {
                    m
                })
            }
            Contrast::Helmert => {
                // Entry (i, c): -1 on and above the diagonal, c + 1 just below it.
                let m = ContrastMatrix::from_fn(levels.names("H.", 1..n), n, |i, c| {
                    if i <= c {
                        -1.0
                    } else if i == c + 1 {
                        (c + 1) as f64
                    } else {
                        0.0
                    }
                });
                Ok(if intercept {
                    m.with_constant("[H.intercept]".into(), n)
                } else {
                    m
                })
            }
            Contrast::Diff => {
                let nf = n as f64;
                let m = ContrastMatrix::from_fn(
                    levels.names("D.", 0..n.saturating_sub(1)),
                    n,
                    |i, c| {
                        if i <= c {
                            ((c + 1) as f64 - nf) / nf
                        } else {
                            (c + 1) as f64 / nf
                        }
                    },
                );
                Ok(if intercept {
                    // Full rank: the constant, then the differences, named for all levels.
                    let mut m = m;
                    m.suffixes = levels.names("D.", 0..n);
                    m.columns.insert(0, vec![1.0; n]);
                    m
                } else {
                    m
                })
            }
            Contrast::Poly(scores) => poly(levels, scores.as_deref(), intercept),
        }
    }
}

/// Most levels of a `Poly` contrast: it orthogonalises an `n x n` matrix (`O(n^3)`),
/// and powers of the scores overflow long before this size.
const MAX_POLY_LEVELS: usize = 500;

/// `patsy.contrasts.Poly._code_either`.
fn poly(levels: &Levels, scores: Option<&[f64]>, intercept: bool) -> Result<ContrastMatrix> {
    let n = levels.len();
    if n > MAX_POLY_LEVELS {
        return err(format!(
            "a Poly contrast has {n} levels, more than the limit of {MAX_POLY_LEVELS}"
        ));
    }
    let mut scores: Vec<f64> = match scores {
        Some(s) => s.to_vec(),
        None => (0..n).map(|i| i as f64).collect(),
    };
    if scores.len() != n {
        return err(format!(
            "number of levels ({n}) does not match number of scores ({})",
            scores.len()
        ));
    }
    if n == 0 {
        return err("a factor needs at least one level");
    }
    let mean = scores.iter().sum::<f64>() / n as f64;
    for s in &mut scores {
        *s -= mean;
    }
    // Columns are the powers 0..n of the centred scores; orthogonalise them with
    // a QR decomposition and fix the signs so that R has a positive diagonal.
    let raw = DMatrix::from_fn(n, n, |i, j| scores[i].powf(j as f64));
    let qr = raw.qr();
    let (mut q, r) = (qr.q(), qr.r());
    for j in 0..n {
        let d = r[(j, j)];
        let sign = if d > 0.0 {
            1.0
        } else if d < 0.0 {
            -1.0
        } else {
            0.0
        };
        for i in 0..n {
            q[(i, j)] *= sign;
        }
    }
    // patsy divides by the square root of the row sums of squares, broadcast
    // along the last axis (so row j's norm scales column j). For an orthogonal
    // q that factor is 1 up to rounding; it is reproduced for bit-parity.
    let norms: Vec<f64> = (0..n)
        .map(|k| (0..n).map(|j| q[(k, j)] * q[(k, j)]).sum::<f64>().sqrt())
        .collect();
    for j in 0..n {
        for i in 0..n {
            q[(i, j)] /= norms[j];
        }
    }
    for i in 0..n {
        q[(i, 0)] = 1.0;
    }
    let mut names: Vec<String> = [".Constant", ".Linear", ".Quadratic", ".Cubic"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    names.extend((4..n).map(|i| format!("^{i}")));
    names.truncate(n);
    let first = usize::from(!intercept);
    let suffixes: Vec<String> = names[first..].to_vec();
    Ok(ContrastMatrix::from_fn(suffixes, n, |i, c| {
        q[(i, c + first)]
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lv(labels: &[&str]) -> Vec<String> {
        labels.iter().map(|s| s.to_string()).collect()
    }

    fn code(c: &Contrast, labels: &[&str], intercept: bool) -> ContrastMatrix {
        let l = lv(labels);
        c.code(
            &Levels {
                labels: &l,
                nums: None,
            },
            intercept,
        )
        .unwrap()
    }

    #[test]
    fn patsy_doc_examples() {
        let m = code(&Contrast::Sum(None), &["a", "b", "c"], true);
        assert_eq!(m.suffixes, ["[mean]", "[S.a]", "[S.b]"]);
        assert_eq!(m.columns[1], [1.0, 0.0, -1.0]);
        let m = code(&Contrast::Helmert, &["a", "b", "c", "d"], false);
        assert_eq!(m.suffixes, ["[H.b]", "[H.c]", "[H.d]"]);
        assert_eq!(m.columns[0], [-1.0, 1.0, 0.0, 0.0]);
        assert_eq!(m.columns[2], [-1.0, -1.0, -1.0, 3.0]);
        let m = code(&Contrast::Diff, &["a", "b", "c", "d"], false);
        assert_eq!(m.columns[0], [-0.75, 0.25, 0.25, 0.25]);
        let m = code(&Contrast::Poly(None), &["a", "b", "c"], false);
        assert_eq!(m.suffixes, [".Linear", ".Quadratic"]);
        assert!((m.columns[0][2] - 0.5f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn int_and_float_levels_compare_exactly() {
        let two63 = 2f64.powi(63);
        // -2^63 is both an i64 and an f64; 2^63 is only an f64.
        assert!(Num::Int(i64::MIN).same(Num::Float(-two63)));
        assert!(Num::Float(-two63).same(Num::Int(i64::MIN)));
        assert!(!Num::Int(i64::MAX).same(Num::Float(two63)));
        assert!(!Num::Int(i64::MIN).same(Num::Float(-two63 * 2.0)));
        // 2^53 + 1 has no f64 of its own.
        let a = 1_i64 << 53;
        assert!(Num::Int(a).same(Num::Float(a as f64)));
        assert!(!Num::Int(a + 1).same(Num::Float(a as f64)));
        assert!(!Num::Int(1).same(Num::Float(f64::NAN)));
        assert!(!Num::Int(1).same(Num::Float(f64::INFINITY)));
        assert!(!Num::Int(1).same(Num::Float(1.5)));
    }

    #[test]
    fn level_references() {
        let l = lv(&["a", "b", "c"]);
        let lev = Levels {
            labels: &l,
            nums: None,
        };
        assert_eq!(lev.get_level(&Lit::Str("b".into())).unwrap(), 1);
        assert_eq!(lev.get_level(&Lit::Int(-1)).unwrap(), 2);
        assert!(lev.get_level(&Lit::Int(3)).is_err());
        assert!(lev.get_level(&Lit::Str("z".into())).is_err());
        let nums = [Num::Float(2.0), Num::Float(1.0), Num::Int(0)];
        let l = lv(&["2", "1", "0"]);
        let lev = Levels {
            labels: &l,
            nums: Some(&nums),
        };
        // 0 is a level (at position 2), so it is taken by value.
        assert_eq!(lev.get_level(&Lit::Int(0)).unwrap(), 2);
    }
}
