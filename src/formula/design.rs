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

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

use nalgebra::{DMatrix, DVector};

use super::contrast::{Contrast, Levels, Num};
use super::data::DataSource;
use super::parse::{ModelDesc, Term, parse_formula};
use super::pyexpr::{Expr, Memo, Stateful, Value};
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

/// How a factor enters a design: as one numeric column, or as a categorical factor with
/// the levels and the contrast it was fitted with.
#[derive(Debug, Clone, PartialEq)]
enum FactorKind {
    Numeric,
    Categorical {
        levels: Vec<String>,
        level_nums: Option<Vec<Num>>,
        contrast: Contrast,
    },
}

/// What a fitted design remembers of one factor of the formula (patsy's `FactorInfo`).
#[derive(Debug, Clone, PartialEq)]
struct FactorInfo {
    code: String,
    expr: Expr,
    kind: FactorKind,
    /// The states of the stateful transforms in the factor, in evaluation order.
    states: Vec<Stateful>,
}

/// One factor of a subterm: numeric (`full` is `None`) or categorical, coded with all its
/// levels (`Some(true)`) or with its contrast matrix (`Some(false)`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Block {
    factor: usize,
    full: Option<bool>,
}

/// One term of a fitted design: its name, factors, subterms and columns (patsy's `Term`
/// with `design_info.term_codings[term]` and `design_info.term_slices[term]`).
#[derive(Debug, Clone, PartialEq)]
struct TermInfo {
    /// patsy's `term.name()`: the factor codes joined by `:`, `Intercept` for no factor.
    name: String,
    /// The factors of the term, in the order of the formula.
    factors: Vec<usize>,
    /// The subterms of the term in `DesignInfo::subterms`.
    subterms: Range<usize>,
    /// The columns of the term in the design matrix.
    columns: Range<usize>,
}

/// How one categorical main effect is coded, for `t_test_pairwise`.
pub(crate) struct TermCoding {
    /// The level labels of the factor (patsy's `factor_infos[factor].categories`).
    pub levels: Vec<String>,
    /// The contrast matrix of the factor in the term, one row per level and one column per
    /// design column (patsy's `term_codings[term][0].contrast_matrices[factor].matrix`).
    pub contrast: DMatrix<f64>,
    /// The first design column of the term.
    pub start: usize,
}

/// A fitted right-hand-side design, the counterpart of patsy's `DesignInfo`.
///
/// It is what a design has learned from the data it was fitted on: the levels and the
/// contrast of every categorical factor, the mean (and standard deviation) of
/// `center(x)` and `standardize(x)`, and the layout of the columns. It comes with the
/// matrix from [`dmatrix`] (`design_info`) and [`dmatrices`] (`x_design_info`), and
/// [`build_design_matrices`] applies it to new observations.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, build_design_matrices, dmatrix};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: design = patsy.dmatrix("C(g) + center(x)", train)
/// //         patsy.build_design_matrices([design.design_info], new)[0]
/// let train = DataFrame::from_columns([
///     ("g", Column::categorical(["A", "B"])),
///     ("x", Column::float([10.0, 20.0])),
/// ])?;
/// let design = dmatrix("C(g) + center(x)", &train)?;
/// assert_eq!(design.design_info.column_names(), ["Intercept", "C(g)[T.B]", "center(x)"]);
///
/// // One new observation: the level "A" is absent, but the column for "B" is kept, and
/// // x is centred on the mean of the fitted data (15), not on the new batch.
/// let new = DataFrame::from_columns([
///     ("g", Column::categorical(["B"])),
///     ("x", Column::float([20.0])),
/// ])?;
/// let row = build_design_matrices(&design.design_info, &new)?;
/// assert_eq!(row.names, ["Intercept", "C(g)[T.B]", "center(x)"]);
/// assert_eq!(row.x.row(0).iter().copied().collect::<Vec<_>>(), [1.0, 1.0, 5.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DesignInfo {
    /// One entry per factor of the formula; `None` for a factor that only the left-hand
    /// side uses.
    factors: Vec<Option<FactorInfo>>,
    /// The column groups in output order.
    subterms: Vec<Vec<Block>>,
    /// The terms in output order; their subterms and columns are consecutive.
    terms: Vec<TermInfo>,
    column_names: Vec<String>,
}

impl DesignInfo {
    /// The column names of every matrix built from this design, identical to patsy's
    /// `design_info.column_names`.
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    /// Build the design matrix of new observations, see [`build_design_matrices`].
    pub fn build<D: DataSource + ?Sized>(&self, data: &D) -> Result<DesignMatrix> {
        build_design_matrices(self, data)
    }

    /// The names of the terms in the order of their columns, patsy's
    /// `design_info.term_names`: `Intercept` for the intercept, and the factors of a term
    /// joined by `:` in the order of the formula (`C(g)`, `x`, `C(g):x`, `x:C(g)`).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::formula::{Column, DataFrame, dmatrix};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: patsy.dmatrix("x * C(g)", df).design_info.term_names
    /// let df = DataFrame::from_columns([
    ///     ("x", Column::float([1.0, 2.0, 4.0, 7.0])),
    ///     ("g", Column::categorical(["a", "b", "c", "a"])),
    /// ])?;
    /// let d = dmatrix("x * C(g)", &df)?;
    /// // Terms without numeric factors come first, as their columns do.
    /// assert_eq!(d.design_info.term_names(), ["Intercept", "C(g)", "x", "x:C(g)"]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn term_names(&self) -> Vec<&str> {
        self.terms.iter().map(|t| t.name.as_str()).collect()
    }

    /// The columns of each term, patsy's `design_info.term_name_slices`: the term names of
    /// [`DesignInfo::term_names`] with the range of their columns in the design matrix, in
    /// column order. The ranges are consecutive and cover every column.
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::formula::{Column, DataFrame, dmatrix};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: patsy.dmatrix("C(g) + x", df).design_info.term_name_slices
    /// let df = DataFrame::from_columns([
    ///     ("x", Column::float([1.0, 2.0, 4.0, 7.0])),
    ///     ("g", Column::categorical(["a", "b", "c", "a"])),
    /// ])?;
    /// let d = dmatrix("C(g) + x", &df)?;
    /// assert_eq!(
    ///     d.design_info.term_name_slices(),
    ///     [("Intercept", 0..1), ("C(g)", 1..3), ("x", 3..4)]
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn term_name_slices(&self) -> Vec<(&str, Range<usize>)> {
        self.terms
            .iter()
            .map(|t| (t.name.as_str(), t.columns.clone()))
            .collect()
    }

    /// The factors of each term, patsy's `[f.name() for f in term.factors]` for every term of
    /// `design_info.terms`: the term names of [`DesignInfo::term_names`] with the names of
    /// their factors in the order of the formula. The intercept has no factor, and an
    /// interaction lists each of its factors (`x:C(g)` gives `["x", "C(g)"]`).
    ///
    /// `anova_lm` uses it to find the terms that contain another one (type II).
    ///
    /// # Examples
    ///
    /// ```
    /// use ferrometrics::formula::{Column, DataFrame, dmatrix};
    ///
    /// # fn main() -> ferrometrics::Result<()> {
    /// // Python: [(t.name(), [f.name() for f in t.factors])
    /// //          for t in patsy.dmatrix("x * C(g)", df).design_info.terms]
    /// let df = DataFrame::from_columns([
    ///     ("x", Column::float([1.0, 2.0, 4.0, 7.0])),
    ///     ("g", Column::categorical(["a", "b", "c", "a"])),
    /// ])?;
    /// let d = dmatrix("x * C(g)", &df)?;
    /// assert_eq!(
    ///     d.design_info.term_factors(),
    ///     [
    ///         ("Intercept", vec![]),
    ///         ("C(g)", vec!["C(g)"]),
    ///         ("x", vec!["x"]),
    ///         ("x:C(g)", vec!["x", "C(g)"]),
    ///     ]
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn term_factors(&self) -> Vec<(&str, Vec<&str>)> {
        self.terms
            .iter()
            .map(|t| {
                let factors = t
                    .factors
                    .iter()
                    .filter_map(|&f| self.factors.get(f)?.as_ref())
                    .map(|f| f.code.as_str())
                    .collect();
                (t.name.as_str(), factors)
            })
            .collect()
    }

    /// The coding of a term that is one categorical factor, as statsmodels'
    /// `t_test_pairwise` reads it from the design: an `Err` for a name that is not a term,
    /// for an interaction and for a numeric term.
    pub(crate) fn single_factor_coding(&self, term_name: &str) -> Result<TermCoding> {
        let Some(term) = self.terms.iter().find(|t| t.name == term_name) else {
            return Err(Error::InvalidInput(format!(
                "{term_name:?} is not a term of the design (the terms are {:?})",
                self.term_names()
            )));
        };
        let [factor] = term.factors.as_slice() else {
            return Err(Error::InvalidInput(if term.factors.is_empty() {
                format!("the term {term_name:?} has no factor; a categorical term is needed")
            } else {
                format!(
                    "the term {term_name:?} is an interaction; interaction effects are not \
                     supported (statsmodels: \"interaction effects not yet supported\")"
                )
            }));
        };
        let info = match self.factors.get(*factor) {
            Some(Some(info)) => info,
            _ => return err("internal error: a factor of the design is missing"),
        };
        let FactorKind::Categorical {
            levels,
            level_nums,
            contrast,
        } = &info.kind
        else {
            return Err(Error::InvalidInput(format!(
                "the term {term_name:?} is numeric; a categorical term is needed"
            )));
        };
        let full = self
            .subterms
            .get(term.subterms.start)
            .and_then(|st| st.iter().find(|b| b.factor == *factor))
            .and_then(|b| b.full);
        let Some(full) = full else {
            return err("internal error: the term has no coding of its factor");
        };
        let lv = Levels {
            labels: levels,
            nums: level_nums.as_deref(),
        };
        let m = contrast.code(&lv, full)?;
        let contrast = DMatrix::from_fn(levels.len(), m.columns.len(), |i, j| m.columns[j][i]);
        Ok(TermCoding {
            levels: levels.clone(),
            contrast,
            start: term.columns.start,
        })
    }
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
    /// The fitted design, patsy's `design_matrix.design_info`: pass it to
    /// [`build_design_matrices`] to build the rows of new observations with the same
    /// levels, contrasts and transforms. A matrix built that way carries the same design.
    pub design_info: DesignInfo,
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
    /// The fitted design of `x` (patsy's `X.design_info`), see
    /// [`DesignMatrix::design_info`]. It covers the right-hand side only, so the data of
    /// new observations needs no response column.
    pub x_design_info: DesignInfo,
}

pub(crate) struct Built {
    pub y: Option<(String, Vec<f64>)>,
    pub x: DMatrix<f64>,
    pub names: Vec<String>,
    pub rows: Vec<usize>,
    /// The extra per-row arrays passed to `build`, restricted to `rows`.
    pub extra: Vec<Vec<f64>>,
    pub info: DesignInfo,
}

/// The evaluated values of a factor, before the rows with a missing value are dropped.
enum Data<'a> {
    Numeric(Cow<'a, [f64]>),
    /// Index into the levels of the fitted design, `None` for a missing value.
    Categorical(Cow<'a, [Option<usize>]>),
}

fn eval_factor<D: DataSource + ?Sized>(
    code: &str,
    expr: &Expr,
    data: &D,
    n: usize,
    memo: &mut Memo,
) -> Result<Value> {
    let v = expr.eval(data, memo).map_err(|e| match e {
        Error::Formula(m) => Error::Formula(format!("evaluating {code}: {m}")),
        other => other,
    })?;
    let len = match &v {
        Value::Numeric { data, .. } => data.len(),
        Value::Categorical { codes, .. } => codes.len(),
    };
    if len != n {
        return err(format!(
            "factor {code} has {len} values but the data has {n} rows"
        ));
    }
    Ok(v)
}

/// Which of `n` rows have no missing value in any factor.
fn complete_rows(data: &[Option<Data>], n: usize) -> Vec<bool> {
    let mut keep = vec![true; n];
    for d in data.iter().flatten() {
        match d {
            Data::Numeric(v) => {
                for (k, x) in keep.iter_mut().zip(v.iter()) {
                    *k &= !x.is_nan();
                }
            }
            Data::Categorical(codes) => {
                for (k, c) in keep.iter_mut().zip(codes.iter()) {
                    *k &= c.is_some();
                }
            }
        }
    }
    keep
}

/// The column groups of a design in patsy's order: terms bucketed by their numeric
/// factors, sorted by order inside a bucket, each split into the subterms that
/// `pick_contrasts_for_term` codes.
/// The layout also returns, for each term in output order, its factors and the range of its
/// subterms.
type Layout = (Vec<Vec<Block>>, Vec<(Vec<usize>, Range<usize>)>);

fn layout(desc: &ModelDesc, is_numeric: &dyn Fn(usize) -> bool) -> Result<Layout> {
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

    let mut subterms = Vec::new();
    let mut term_ranges = Vec::new();
    for (_, mut terms) in buckets {
        terms.sort_by_key(|t| t.0.len());
        let mut used = HashSet::new();
        for term in terms {
            let first = subterms.len();
            for coding in pick_contrasts_for_term(term, is_numeric, &mut used)? {
                let mut blocks = Vec::new();
                for &f in &term.0 {
                    if is_numeric(f) {
                        blocks.push(Block {
                            factor: f,
                            full: None,
                        });
                    } else if let Some(&(_, full)) = coding.iter().find(|(g, _)| *g == f) {
                        blocks.push(Block {
                            factor: f,
                            full: Some(full),
                        });
                    }
                }
                subterms.push(blocks);
            }
            term_ranges.push((term.0.clone(), first..subterms.len()));
        }
    }
    Ok((subterms, term_ranges))
}

/// The names and columns of a design, and the number of columns of each subterm.
type Assembled = (Vec<String>, Vec<Vec<f64>>, Vec<usize>);

/// Names and columns of the design for the kept `rows`, from the values of the factors.
fn assemble(
    factors: &[Option<FactorInfo>],
    subterms: &[Vec<Block>],
    data: &[Option<Data>],
    rows: &[usize],
) -> Result<Assembled> {
    let nk = rows.len();
    let mut widths = Vec::with_capacity(subterms.len());
    let mut names = Vec::new();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for subterm in subterms {
        let mut blocks = Vec::new();
        for b in subterm {
            let (Some(Some(info)), Some(Some(d))) = (factors.get(b.factor), data.get(b.factor))
            else {
                return err("internal error: a factor of the formula was not evaluated");
            };
            match (&info.kind, d, b.full) {
                (FactorKind::Numeric, Data::Numeric(v), None) => blocks.push(FactorColumns {
                    names: vec![info.code.clone()],
                    columns: vec![rows.iter().map(|&r| v[r]).collect()],
                }),
                (
                    FactorKind::Categorical {
                        levels,
                        level_nums,
                        contrast,
                    },
                    Data::Categorical(codes),
                    Some(full),
                ) => {
                    let lv = Levels {
                        labels: levels,
                        nums: level_nums.as_deref(),
                    };
                    blocks.push(categorical_columns(
                        &info.code, codes, &lv, contrast, rows, full,
                    )?);
                }
                _ => return err("internal error: a factor does not match its coding"),
            }
        }
        let width = subterm_width(&blocks);
        check_design_size(nk, columns.len() as u128 + width)?;
        let (n_, c_) = expand_subterm(&blocks, nk);
        widths.push(n_.len());
        names.extend(n_);
        columns.extend(c_);
    }
    if columns.is_empty() {
        return err("the design matrix has no columns");
    }
    Ok((names, columns, widths))
}

/// The matrix of the columns, after checking that nothing in it is infinite.
fn finish_matrix(names: &[String], columns: &[Vec<f64>], rows: &[usize]) -> Result<DMatrix<f64>> {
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
    Ok(DMatrix::from_fn(rows.len(), columns.len(), |i, j| {
        columns[j][i]
    }))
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
    let mut in_rhs = vec![false; desc.factors.len()];
    for t in &desc.rhs {
        for &f in &t.0 {
            in_rhs[f] = true;
        }
    }
    let mut used = in_rhs.clone();
    for t in desc.lhs.iter().flatten() {
        for &f in &t.0 {
            used[f] = true;
        }
    }
    // Evaluate the factors, which also fits the stateful transforms in them.
    let mut values: Vec<Option<Value>> = Vec::with_capacity(desc.factors.len());
    let mut states: Vec<Vec<Stateful>> = Vec::with_capacity(desc.factors.len());
    for (factor, &used) in desc.factors.iter().zip(&used) {
        if !used {
            values.push(None);
            states.push(Vec::new());
            continue;
        }
        let mut memo = Memo::fit();
        values.push(Some(eval_factor(
            &factor.code,
            &factor.expr,
            data,
            n,
            &mut memo,
        )?));
        states.push(memo.into_states());
    }
    let value = |f: usize| -> Result<&Value> {
        match values.get(f) {
            Some(Some(v)) => Ok(v),
            _ => err("internal error: a factor of the formula was not evaluated"),
        }
    };
    let factor_data: Vec<Option<Data>> = values
        .iter()
        .map(|v| {
            v.as_ref().map(|v| match v {
                Value::Numeric { data, .. } => Data::Numeric(Cow::Borrowed(data)),
                Value::Categorical { codes, .. } => Data::Categorical(Cow::Borrowed(codes)),
            })
        })
        .collect();

    // Rows with a missing value in any factor (or extra array) are dropped.
    let mut keep = complete_rows(&factor_data, n);
    for e in extra {
        for (k, x) in keep.iter_mut().zip(*e) {
            *k &= !x.is_nan();
        }
    }
    let rows: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();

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
    let (subterms, term_ranges) = layout(&desc, &is_numeric)?;
    let factors: Vec<Option<FactorInfo>> = desc
        .factors
        .iter()
        .zip(&values)
        .zip(states)
        .zip(&in_rhs)
        .map(|(((factor, v), states), &in_rhs)| {
            let kind = match v {
                _ if !in_rhs => return None,
                Some(Value::Categorical {
                    levels,
                    level_nums,
                    contrast,
                    ..
                }) => FactorKind::Categorical {
                    levels: levels.clone(),
                    level_nums: level_nums.clone(),
                    contrast: contrast.clone(),
                },
                _ => FactorKind::Numeric,
            };
            Some(FactorInfo {
                code: factor.code.clone(),
                expr: factor.expr.clone(),
                kind,
                states,
            })
        })
        .collect();
    let (names, columns, widths) = assemble(&factors, &subterms, &factor_data, &rows)?;
    let mut terms = Vec::with_capacity(term_ranges.len());
    let mut next_column = 0;
    for (term_factors, range) in term_ranges {
        let width: usize = widths[range.clone()].iter().sum();
        let name = if term_factors.is_empty() {
            "Intercept".to_string()
        } else {
            term_factors
                .iter()
                .map(|&f| desc.factors[f].code.as_str())
                .collect::<Vec<_>>()
                .join(":")
        };
        terms.push(TermInfo {
            name,
            factors: term_factors,
            subterms: range,
            columns: next_column..next_column + width,
        });
        next_column += width;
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
    let x = finish_matrix(&names, &columns, &rows)?;
    let extra = extra
        .iter()
        .map(|e| rows.iter().map(|&r| e[r]).collect())
        .collect();
    let info = DesignInfo {
        factors,
        subterms,
        terms,
        column_names: names.clone(),
    };
    Ok(Built {
        y,
        x,
        names,
        rows,
        extra,
        info,
    })
}

/// The key under which Python's `==` treats two numbers as the same level: an integer
/// and a float that has that integer value are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumKey {
    Int(i64),
    Float(u64),
}

fn num_key(n: Num) -> Option<NumKey> {
    match n {
        Num::Int(i) => Some(NumKey::Int(i)),
        Num::Float(f) if f.is_nan() => None,
        // 2^63 is the first float above `i64::MAX`.
        Num::Float(f) if f.fract() == 0.0 && (-(2f64.powi(63))..2f64.powi(63)).contains(&f) => {
            Some(NumKey::Int(f as i64))
        }
        Num::Float(f) => Some(NumKey::Float(f.to_bits())),
    }
}

/// patsy's `repr` of a few levels for an error message (`SHOW_LEVELS = 4`).
fn show_levels(levels: &[String], numeric: bool) -> String {
    let repr = |l: &String| if numeric { l.clone() } else { format!("'{l}'") };
    let shown: Vec<String> = if levels.len() <= 4 {
        levels.iter().map(repr).collect()
    } else {
        let mut v: Vec<String> = levels[..2].iter().map(repr).collect();
        v.push("...".into());
        v.extend(levels[levels.len() - 2..].iter().map(repr));
        v
    };
    format!("[{}]", shown.join(", "))
}

/// Map the values of a categorical factor in new data onto the levels of the fitted
/// design (patsy's `categorical_to_int`). A value that is not one of the fitted levels
/// is an error; a level that is missing from the new data is not.
fn recode(
    code: &str,
    fitted: (&[String], Option<&[Num]>),
    value: Value,
) -> Result<Vec<Option<usize>>> {
    let (levels, level_nums) = fitted;
    let Value::Categorical {
        codes,
        levels: data_levels,
        level_nums: data_nums,
        bare,
        ..
    } = value
    else {
        return err(format!(
            "{code} is categorical in the fitted design but numeric in the new data"
        ));
    };
    // A data frame column that is a categorical dtype must have the fitted categories,
    // in the fitted order. Values wrapped in `C()` are matched one by one instead.
    if let Some(cats) = bare
        && cats != levels
    {
        return err(format!(
            "{code}: mismatching levels: expected {}, got {}",
            show_levels(levels, false),
            show_levels(&cats, false)
        ));
    }
    let mut seen = vec![false; data_levels.len()];
    for c in codes.iter().flatten() {
        seen[*c] = true;
    }
    let target: Vec<Option<usize>> = match (data_nums.as_deref(), level_nums) {
        (Some(dn), Some(fnum)) => {
            let index: HashMap<NumKey, usize> = fnum
                .iter()
                .enumerate()
                .filter_map(|(i, &n)| num_key(n).map(|k| (k, i)))
                .collect();
            dn.iter()
                .map(|&n| num_key(n).and_then(|k| index.get(&k).copied()))
                .collect()
        }
        (None, None) => {
            let index: HashMap<&str, usize> = levels
                .iter()
                .enumerate()
                .map(|(i, l)| (l.as_str(), i))
                .collect();
            data_levels
                .iter()
                .map(|l| index.get(l.as_str()).copied())
                .collect()
        }
        // Numbers against strings never match, as in Python.
        _ => vec![None; data_levels.len()],
    };
    codes
        .into_iter()
        .map(|c| match c {
            None => Ok(None),
            Some(i) => match target[i] {
                Some(t) => Ok(Some(t)),
                None => err(format!(
                    "{code}: Error converting data to categorical: observation with value {} \
                     does not match any of the expected levels (expected: {})",
                    if data_nums.is_some() {
                        data_levels[i].clone()
                    } else {
                        format!("'{}'", data_levels[i])
                    },
                    show_levels(levels, level_nums.is_some())
                )),
            },
        })
        .collect()
}

/// Build the design matrix of new observations from a fitted design, as
/// `patsy.build_design_matrices([design_info], data)` does.
///
/// The fitted design decides everything that depends on the data it was fitted on:
///
/// * `center(x)` subtracts, and `standardize(x)` (and `scale(x)`) subtract and divide
///   by, the mean and standard deviation of the fitted data, not of `data`;
/// * a categorical factor has the levels of the fitted data, in that order, and its
///   contrast: a level that is missing from `data` still has its column (all zero), and
///   the reference level of a Treatment coding stays the one of the fitted data;
/// * a value of `data` that is not one of the fitted levels is an `Err`
///   (patsy raises "observation with value ... does not match any of the expected
///   levels"). So is a data frame column of a categorical dtype
///   (`Column::Categorical` with explicit `levels`) whose levels differ from the fitted
///   ones, as in patsy; a string column may contain any subset of them;
/// * functions without state (`np.log`, `I(...)`, products) are evaluated on `data`.
///
/// Rows with a missing value (`NaN`, `None`) in any factor of the design are dropped, and
/// [`DesignMatrix::rows`] says which rows of `data` were kept, as for [`dmatrix`]. As
/// there, an infinite value in the result is an `Err`. `data` needs the columns of the
/// right-hand side only, not the response.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame, build_design_matrices, dmatrix};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: d = patsy.dmatrix("C(g) + standardize(x)", train)
/// //         patsy.build_design_matrices([d.design_info], new)
/// let train = DataFrame::from_columns([
///     ("g", Column::categorical(["a", "b", "c", "a"])),
///     ("x", Column::float([1.0, 2.0, 3.0, 6.0])),
/// ])?;
/// let d = dmatrix("C(g) + standardize(x)", &train)?;
///
/// // A batch without the level "b" and with a missing x: the second row is dropped.
/// let new = DataFrame::from_columns([
///     ("g", Column::categorical(["c", "a", "a"])),
///     ("x", Column::float([3.0, f64::NAN, 4.0])),
/// ])?;
/// let m = build_design_matrices(&d.design_info, &new)?;
/// assert_eq!(m.names, d.names);
/// assert_eq!(m.rows, [0, 2]);
/// // x = 3 is standardized with the mean 3 and standard deviation sqrt(3.5) of `train`.
/// assert_eq!(m.x[(0, 3)], 0.0);
///
/// // A level the fitted design has not seen is an error.
/// let unseen = DataFrame::from_columns([
///     ("g", Column::categorical(["z"])),
///     ("x", Column::float([1.0])),
/// ])?;
/// assert!(build_design_matrices(&d.design_info, &unseen).is_err());
/// # Ok(())
/// # }
/// ```
pub fn build_design_matrices<D: DataSource + ?Sized>(
    info: &DesignInfo,
    data: &D,
) -> Result<DesignMatrix> {
    let n = data.height();
    let mut factor_data: Vec<Option<Data>> = Vec::with_capacity(info.factors.len());
    for factor in &info.factors {
        let Some(f) = factor else {
            factor_data.push(None);
            continue;
        };
        let mut memo = Memo::apply(&f.states);
        let value = eval_factor(&f.code, &f.expr, data, n, &mut memo)?;
        memo.finish()?;
        factor_data.push(Some(match (&f.kind, value) {
            (FactorKind::Numeric, Value::Numeric { data, .. }) => Data::Numeric(Cow::Owned(data)),
            (FactorKind::Numeric, Value::Categorical { .. }) => {
                return err(format!(
                    "{} is numeric in the fitted design but categorical in the new data",
                    f.code
                ));
            }
            (
                FactorKind::Categorical {
                    levels, level_nums, ..
                },
                value,
            ) => Data::Categorical(Cow::Owned(recode(
                &f.code,
                (levels, level_nums.as_deref()),
                value,
            )?)),
        }));
    }
    let keep = complete_rows(&factor_data, n);
    let rows: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    let (names, columns, _) = assemble(&info.factors, &info.subterms, &factor_data, &rows)?;
    if names != info.column_names {
        return err("internal error: the columns differ from those of the fitted design");
    }
    let x = finish_matrix(&names, &columns, &rows)?;
    Ok(DesignMatrix {
        x,
        names,
        rows,
        design_info: info.clone(),
    })
}

/// Build the design matrix of a one-sided formula (`patsy.dmatrix`), for
/// example `"~ x1 + C(g)"` or `"x1 + C(g)"`.
///
/// The result carries its fitted design in [`DesignMatrix::design_info`], which
/// [`build_design_matrices`] applies to new observations.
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
        design_info: b.info,
    })
}

/// Build the response and design matrix of a two-sided formula
/// (`patsy.dmatrices`), dropping rows with missing values.
///
/// The fitted design of the right-hand side is in
/// [`DesignMatrices::x_design_info`], for [`build_design_matrices`].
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
        x_design_info: b.info,
    })
}
