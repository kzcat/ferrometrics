//! Design matrix construction, a port of `patsy.build` and `patsy.redundancy`.
//!
//! The parts that decide column order and coding are:
//!
//! * terms are grouped into buckets by the set of numeric factors they contain
//!   (the bucket without numeric factors comes first, the others in order of
//!   first appearance) and sorted by interaction order inside a bucket;
//! * categorical factors use their contrast (Treatment unless `C(x, contrast)`
//!   says otherwise) in its reduced-rank form, except where a lower-order term
//!   is missing, in which case they get the full-rank form so that the columns
//!   are not redundant (`pick_contrasts_for_term`).
//!
//! The size of what is built is bounded, see [`MAX_CATEGORICAL_FACTORS_IN_TERM`],
//! [`MAX_DESIGN_CELLS`] and [`MAX_DESIGN_COLUMNS`].

use std::collections::HashSet;

use nalgebra::{DMatrix, DVector};

use super::contrast::{Contrast, Levels};
use super::data::DataSource;
use super::parse::{ModelDesc, Term, parse_formula};
use super::pyexpr::Value;
use crate::error::{Error, Result};

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Formula(msg.into()))
}

/// Most categorical factors in one term. A term with `k` categorical factors is
/// split into `2^k` subterms before redundant ones are merged (patsy's
/// `pick_contrasts_for_term`), so the cost grows steeply with `k`.
pub const MAX_CATEGORICAL_FACTORS_IN_TERM: usize = 10;

/// Most cells (rows kept times columns) of a design matrix, about 400 MB of `f64`.
pub const MAX_DESIGN_CELLS: usize = 50_000_000;

/// Most columns of a design matrix.
pub const MAX_DESIGN_COLUMNS: usize = 100_000;

fn too_big<T>(rows: usize, cols: u128) -> Result<T> {
    err(format!(
        "the design matrix would have {rows} rows x {cols} columns = {} cells, above the \
         limits of {MAX_DESIGN_CELLS} cells and {MAX_DESIGN_COLUMNS} columns",
        u128::from(rows as u64) * cols
    ))
}

/// Fail if `rows x cols` is above the design size limits.
fn check_design_size(rows: usize, cols: u128) -> Result<()> {
    if cols > MAX_DESIGN_COLUMNS as u128
        || u128::from(rows as u64) * cols > MAX_DESIGN_CELLS as u128
    {
        return too_big(rows, cols);
    }
    Ok(())
}

/// A factor annotated with whether it is coded with all levels (`true`,
/// patsy's `includes_intercept`) or with Treatment contrasts (`false`).
type EFactor = (usize, bool);

/// A set of expanded factors, kept sorted so that equality is set equality.
type Subterm = Vec<EFactor>;

fn can_absorb(long: &Subterm, short: &Subterm) -> bool {
    long.len() == short.len() + 1 && short.iter().all(|e| long.contains(e))
}

fn absorb(long: &Subterm, short: &Subterm) -> Subterm {
    let extra = long
        .iter()
        .find(|e| !short.contains(e))
        .expect("can_absorb guarantees one extra factor");
    let mut out = short.clone();
    out.push((extra.0, true));
    out.sort_unstable();
    out
}

fn simplify_one(subterms: &mut Vec<Subterm>) -> bool {
    for short_i in 0..subterms.len() {
        for long_i in short_i + 1..subterms.len() {
            if can_absorb(&subterms[long_i], &subterms[short_i]) {
                subterms[long_i] = absorb(&subterms[long_i], &subterms[short_i]);
                subterms.remove(short_i);
                return true;
            }
        }
    }
    false
}

/// Subsets of `0..k` ordered by size, then lexicographically (patsy's
/// `_subsets_sorted`).
fn subsets_sorted(k: usize) -> Vec<Vec<usize>> {
    let mut subsets: Vec<Vec<usize>> = (0..1usize << k)
        .map(|mask| (0..k).filter(|i| mask >> i & 1 == 1).collect())
        .collect();
    subsets.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    subsets
}

/// For each way a term is split into subterms, which categorical factors are
/// coded with all their levels (`true`) or with contrasts (`false`).
fn pick_contrasts_for_term(
    term: &Term,
    is_numeric: &dyn Fn(usize) -> bool,
    used: &mut HashSet<Subterm>,
) -> Result<Vec<Vec<EFactor>>> {
    let cats: Vec<usize> = term.0.iter().copied().filter(|&f| !is_numeric(f)).collect();
    if cats.len() > MAX_CATEGORICAL_FACTORS_IN_TERM {
        return err(format!(
            "a term has {} categorical factors, which needs 2^{} = {} subterms; the limit is \
             {MAX_CATEGORICAL_FACTORS_IN_TERM} categorical factors per term",
            cats.len(),
            cats.len(),
            1u128.checked_shl(cats.len() as u32).unwrap_or(u128::MAX)
        ));
    }
    let mut subterms: Vec<Subterm> = Vec::new();
    for subset in subsets_sorted(cats.len()) {
        let mut st: Subterm = subset.iter().map(|&i| (cats[i], false)).collect();
        st.sort_unstable();
        if !used.contains(&st) {
            subterms.push(st);
        }
    }
    used.extend(subterms.iter().cloned());
    while simplify_one(&mut subterms) {}
    Ok(subterms)
}

/// One block of output columns: a numeric column, or the dummy columns of a
/// categorical factor.
struct FactorColumns {
    names: Vec<String>,
    columns: Vec<Vec<f64>>,
}

fn categorical_columns(
    code: &str,
    codes: &[Option<usize>],
    levels: &Levels,
    contrast: &Contrast,
    rows: &[usize],
    full: bool,
) -> Result<FactorColumns> {
    // The contrast matrix has one row per level and up to as many columns.
    let n_levels = levels.labels.len();
    if n_levels.saturating_mul(n_levels) > MAX_DESIGN_CELLS {
        return err(format!(
            "{code} has {n_levels} levels, so its contrast matrix would have {n_levels} x \
             {n_levels} cells, above the limit of {MAX_DESIGN_CELLS}"
        ));
    }
    check_design_size(rows.len(), n_levels as u128 + 1)?;
    let m = contrast.code(levels, full)?;
    let names = m.suffixes.iter().map(|s| format!("{code}{s}")).collect();
    let columns = m
        .columns
        .iter()
        .map(|col| {
            rows.iter()
                .map(|&r| col[codes[r].expect("kept rows have no missing level")])
                .collect()
        })
        .collect();
    Ok(FactorColumns { names, columns })
}

/// Number of columns of a subterm: the product of the columns of its factors.
fn subterm_width(blocks: &[FactorColumns]) -> u128 {
    blocks
        .iter()
        .map(|b| b.columns.len() as u128)
        .fold(1u128, u128::saturating_mul)
}

/// Columns of one subterm: all combinations of the columns of its factors,
/// with the first factor varying fastest. The caller has checked the size.
fn expand_subterm(blocks: &[FactorColumns], n: usize) -> (Vec<String>, Vec<Vec<f64>>) {
    if blocks.is_empty() {
        return (vec!["Intercept".into()], vec![vec![1.0; n]]);
    }
    let counts: Vec<usize> = blocks.iter().map(|b| b.columns.len()).collect();
    let total: usize = counts.iter().product();
    let mut names = Vec::with_capacity(total);
    let mut cols = Vec::with_capacity(total);
    for i in 0..total {
        let mut rest = i;
        let mut name_parts = Vec::new();
        let mut col = vec![1.0; n];
        for (b, &c) in blocks.iter().zip(&counts) {
            let k = rest % c;
            rest /= c;
            name_parts.push(b.names[k].as_str());
            for (o, v) in col.iter_mut().zip(&b.columns[k]) {
                *o *= v;
            }
        }
        names.push(name_parts.join(":"));
        cols.push(col);
    }
    (names, cols)
}

/// Design matrix of a formula's right-hand side.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DesignMatrix {
    /// The matrix, one row per kept observation.
    pub x: DMatrix<f64>,
    /// Column names, identical to patsy's `design_info.column_names`.
    pub names: Vec<String>,
    /// Indices of the input rows that were kept. Rows with missing values are
    /// dropped, like `missing='drop'` in statsmodels.
    pub rows: Vec<usize>,
}

/// Response vector and design matrix of a two-sided formula
/// (`patsy.dmatrices`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DesignMatrices {
    /// The response, one entry per kept observation.
    pub y: DVector<f64>,
    /// Name of the response (the left-hand side expression).
    pub y_name: String,
    /// The design matrix.
    pub x: DMatrix<f64>,
    /// Column names of `x`.
    pub x_names: Vec<String>,
    /// Indices of the input rows that were kept.
    pub rows: Vec<usize>,
}

pub(crate) struct Built {
    pub y: Option<(String, Vec<f64>)>,
    pub x: DMatrix<f64>,
    pub names: Vec<String>,
    pub rows: Vec<usize>,
    /// The extra per-row arrays passed to `build`, restricted to `rows`.
    pub extra: Vec<Vec<f64>>,
}

fn evaluate<D: DataSource + ?Sized>(
    desc: &ModelDesc,
    data: &D,
    n: usize,
) -> Result<Vec<Option<Value>>> {
    let mut used = vec![false; desc.factors.len()];
    for t in desc.lhs.iter().flatten().chain(&desc.rhs) {
        for &f in &t.0 {
            used[f] = true;
        }
    }
    desc.factors
        .iter()
        .zip(&used)
        .map(|(factor, &used)| {
            if !used {
                return Ok(None);
            }
            let v = factor.expr.eval(data).map_err(|e| match e {
                Error::Formula(m) => Error::Formula(format!("evaluating {}: {m}", factor.code)),
                other => other,
            })?;
            let len = match &v {
                Value::Numeric { data, .. } => data.len(),
                Value::Categorical { codes, .. } => codes.len(),
            };
            if len != n {
                return err(format!(
                    "factor {} has {len} values but the data has {n} rows",
                    factor.code
                ));
            }
            Ok(Some(v))
        })
        .collect()
}

pub(crate) fn build<D: DataSource + ?Sized>(
    formula: &str,
    data: &D,
    want_lhs: bool,
    extra: &[&[f64]],
) -> Result<Built> {
    let desc = parse_formula(formula)?;
    let n = data.height();
    for e in extra {
        if e.len() != n {
            return err(format!(
                "an extra array has {} values but the data has {n} rows",
                e.len()
            ));
        }
    }
    match (&desc.lhs, want_lhs) {
        (None, true) => return err("the formula has no left-hand side ('y ~ ...')"),
        (Some(_), false) => return err("expected a one-sided formula ('~ x')"),
        _ => {}
    }
    let values = evaluate(&desc, data, n)?;
    let value = |f: usize| -> Result<&Value> {
        match values.get(f) {
            Some(Some(v)) => Ok(v),
            _ => err("internal error: a factor of the formula was not evaluated"),
        }
    };

    // Rows with a missing value in any factor (or extra array) are dropped.
    let mut keep = vec![true; n];
    for v in values.iter().flatten() {
        match v {
            Value::Numeric { data, .. } => {
                for (k, x) in keep.iter_mut().zip(data) {
                    *k &= !x.is_nan();
                }
            }
            Value::Categorical { codes, .. } => {
                for (k, c) in keep.iter_mut().zip(codes) {
                    *k &= c.is_some();
                }
            }
        }
    }
    for e in extra {
        for (k, x) in keep.iter_mut().zip(*e) {
            *k &= !x.is_nan();
        }
    }
    let rows: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    let nk = rows.len();

    let y: Option<(String, Vec<f64>)> = match &desc.lhs {
        None => None,
        Some(terms) => {
            let [Term(factors)] = terms.as_slice() else {
                return err("the left-hand side must be a single expression");
            };
            let [f] = factors.as_slice() else {
                return err("the left-hand side must be a single expression");
            };
            match value(*f)? {
                Value::Numeric { data, .. } => Some((
                    desc.factors[*f].code.clone(),
                    rows.iter().map(|&r| data[r]).collect(),
                )),
                Value::Categorical { .. } => {
                    return err(format!(
                        "the response {} is categorical. patsy expands it into one column per \
                         level, which statsmodels' ols, logit and probit reject (\"endog has \
                         evaluated to an array with multiple columns\"); convert it to a numeric \
                         column such as 0/1 first",
                        desc.factors[*f].code
                    ));
                }
            }
        }
    };

    let is_numeric = |f: usize| matches!(value(f), Ok(Value::Numeric { .. }));
    let mut termlist: Vec<Term> = Vec::new();
    if desc.intercept {
        termlist.push(Term(vec![]));
    }
    termlist.extend(desc.rhs.iter().cloned());

    // Bucket terms by the set of numeric factors they contain.
    let mut buckets: Vec<(Vec<usize>, Vec<&Term>)> = Vec::new();
    for term in &termlist {
        let mut key: Vec<usize> = term.0.iter().copied().filter(|&f| is_numeric(f)).collect();
        key.sort_unstable();
        match buckets.iter_mut().find(|(k, _)| *k == key) {
            Some((_, terms)) => terms.push(term),
            None => buckets.push((key, vec![term])),
        }
    }
    if let Some(p) = buckets.iter().position(|(k, _)| k.is_empty()) {
        let b = buckets.remove(p);
        buckets.insert(0, b);
    }

    let mut names = Vec::new();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for (_, mut terms) in buckets {
        terms.sort_by_key(|t| t.0.len());
        let mut used = HashSet::new();
        for term in terms {
            for coding in pick_contrasts_for_term(term, &is_numeric, &mut used)? {
                let mut blocks = Vec::new();
                for &f in &term.0 {
                    let code = desc.factors[f].code.as_str();
                    match value(f)? {
                        Value::Numeric { data, .. } => blocks.push(FactorColumns {
                            names: vec![code.to_string()],
                            columns: vec![rows.iter().map(|&r| data[r]).collect()],
                        }),
                        Value::Categorical {
                            codes,
                            levels,
                            level_nums,
                            contrast,
                        } => {
                            if let Some(&(_, full)) = coding.iter().find(|(g, _)| *g == f) {
                                let lv = Levels {
                                    labels: levels,
                                    nums: level_nums.as_deref(),
                                };
                                blocks.push(categorical_columns(
                                    code, codes, &lv, contrast, &rows, full,
                                )?);
                            }
                        }
                    }
                }
                let width = subterm_width(&blocks);
                check_design_size(nk, columns.len() as u128 + width)?;
                let (n_, c_) = expand_subterm(&blocks, nk);
                names.extend(n_);
                columns.extend(c_);
            }
        }
    }
    if columns.is_empty() {
        return err("the design matrix has no columns");
    }
    let response = y.as_ref().map(|(name, v)| (name.as_str(), v.as_slice()));
    if let Some((name, v)) = response
        && let Some(i) = v.iter().position(|a| !a.is_finite())
    {
        return err(format!(
            "the response {name} is not finite ({}) in row {}",
            v[i], rows[i]
        ));
    }
    if let Some(j) = columns
        .iter()
        .position(|c| c.iter().any(|a| !a.is_finite()))
    {
        let i = columns[j].iter().position(|a| !a.is_finite()).unwrap_or(0);
        return err(format!(
            "the design column {} is not finite ({}) in row {}; patsy would pass this on, but \
             no model can use it",
            names[j],
            columns[j][i],
            rows.get(i).copied().unwrap_or(i)
        ));
    }
    let x = DMatrix::from_fn(nk, columns.len(), |i, j| columns[j][i]);
    let extra = extra
        .iter()
        .map(|e| rows.iter().map(|&r| e[r]).collect())
        .collect();
    Ok(Built {
        y,
        x,
        names,
        rows,
        extra,
    })
}

/// Build the design matrix of a one-sided formula (`patsy.dmatrix`), for
/// example `"~ x1 + C(g)"` or `"x1 + C(g)"`.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, dmatrix};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: patsy.dmatrix("x1 + C(g)", df)
/// let df = DataFrame::from_columns([
///     ("x1", Column::float([1.0, 2.0, 3.0, 4.0])),
///     ("g", Column::categorical(["u", "v", "u", "w"])),
/// ])?;
/// let d = dmatrix("x1 + C(g)", &df)?;
/// assert_eq!(d.names, ["Intercept", "C(g)[T.v]", "C(g)[T.w]", "x1"]);
/// assert_eq!(d.x.shape(), (4, 4));
/// // The first row: intercept 1, not "v", not "w", x1 = 1.
/// assert_eq!(d.x.row(0).iter().copied().collect::<Vec<_>>(), [1.0, 0.0, 0.0, 1.0]);
/// # Ok(())
/// # }
/// ```
pub fn dmatrix<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<DesignMatrix> {
    let b = build(formula, data, false, &[])?;
    Ok(DesignMatrix {
        x: b.x,
        names: b.names,
        rows: b.rows,
    })
}

/// Build the response and design matrix of a two-sided formula
/// (`patsy.dmatrices`), dropping rows with missing values.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, dmatrices};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: y, X = patsy.dmatrices("y ~ C(g)", df)
/// let df = DataFrame::from_columns([
///     ("y", Column::float([1.0, 2.0, 3.0, 5.0])),
///     ("g", Column::categorical(["a", "b", "a", "b"])),
/// ])?;
/// let d = dmatrices("y ~ C(g)", &df)?;
/// assert_eq!(d.y_name, "y");
/// assert_eq!(d.x_names, ["Intercept", "C(g)[T.b]"]);
/// assert_eq!(d.y.len(), 4);
///
/// // Rows with a missing value (NaN) are dropped; `rows` says which were kept.
/// let df = DataFrame::from_columns([
///     ("y", Column::float([1.0, f64::NAN, 3.0, 5.0])),
///     ("g", Column::categorical(["a", "b", "a", "b"])),
/// ])?;
/// let d = dmatrices("y ~ C(g)", &df)?;
/// assert_eq!(d.rows, [0, 2, 3]);
/// # Ok(())
/// # }
/// ```
pub fn dmatrices<D: DataSource + ?Sized>(formula: &str, data: &D) -> Result<DesignMatrices> {
    let b = build(formula, data, true, &[])?;
    let Some((y_name, y)) = b.y else {
        return err("the formula has no left-hand side ('y ~ ...')");
    };
    Ok(DesignMatrices {
        y: DVector::from_vec(y),
        y_name,
        x: b.x,
        x_names: b.names,
        rows: b.rows,
    })
}
