//! Marginal effects of Logit and Probit, after `statsmodels.discrete.discrete_margins`.
//!
//! [`BinaryResults::get_margeff`](super::BinaryResults::get_margeff) ports
//! `BinaryResults.get_margeff(at, method, atexog, dummy, count)` of statsmodels 0.14.6 and
//! returns a [`DiscreteMargins`]: the effects of every non-constant column of the design,
//! their standard errors by the delta method, z statistics, p-values and confidence
//! intervals.

use std::fmt;
use std::str::FromStr;

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{Continuous, ContinuousCDF, Normal};

use super::binary::Kind;
use crate::error::{Error, Result};

/// Where the marginal effects are evaluated: the `at` argument of statsmodels'
/// `get_margeff`.
///
/// Parse the statsmodels strings with [`str::parse`]; like statsmodels, the case is ignored
/// (`"Mean"` is [`MargeffAt::Mean`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MargeffAt {
    /// `'overall'`: the average of the marginal effects at each observation (the default).
    #[default]
    Overall,
    /// `'mean'`: the marginal effects at the mean of each column.
    Mean,
    /// `'median'`: the marginal effects at the median of each column.
    Median,
    /// `'zero'`: the marginal effects with every non-constant column at zero and every
    /// constant column at one.
    Zero,
    /// `'all'`: the marginal effects at each observation, one row each. statsmodels has no
    /// inference for them; use
    /// [`BinaryResults::get_margeff_all`](super::BinaryResults::get_margeff_all).
    All,
}

impl MargeffAt {
    /// The statsmodels string: `"overall"`, `"mean"`, `"median"`, `"zero"` or `"all"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Overall => "overall",
            Self::Mean => "mean",
            Self::Median => "median",
            Self::Zero => "zero",
            Self::All => "all",
        }
    }
}

impl fmt::Display for MargeffAt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MargeffAt {
    type Err = Error;

    /// statsmodels' `_check_margeff_args`: `Err` for a string other than the five options.
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "overall" => Ok(Self::Overall),
            "mean" => Ok(Self::Mean),
            "median" => Ok(Self::Median),
            "zero" => Ok(Self::Zero),
            "all" => Ok(Self::All),
            _ => Err(Error::InvalidInput(format!(
                "{s} not a valid option for `at`."
            ))),
        }
    }
}

/// What the marginal effects measure: the `method` argument of statsmodels' `get_margeff`.
///
/// Parse the statsmodels strings with [`str::parse`]; the case is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MargeffMethod {
    /// `'dydx'`: `dy/dx`, the derivative of the probability (the default).
    #[default]
    Dydx,
    /// `'eyex'`: the elasticity `d(ln y)/d(ln x)`.
    Eyex,
    /// `'dyex'`: the semi-elasticity `dy/d(ln x)`.
    Dyex,
    /// `'eydx'`: the semi-elasticity `d(ln y)/dx`.
    Eydx,
}

impl MargeffMethod {
    /// The statsmodels string: `"dydx"`, `"eyex"`, `"dyex"` or `"eydx"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dydx => "dydx",
            Self::Eyex => "eyex",
            Self::Dyex => "dyex",
            Self::Eydx => "eydx",
        }
    }

    /// The column label of statsmodels' `summary_frame`: `"dy/dx"`, `"d(lny)/d(lnx)"`,
    /// `"dy/d(lnx)"` or `"d(lny)/dx"`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dydx => "dy/dx",
            Self::Eyex => "d(lny)/d(lnx)",
            Self::Dyex => "dy/d(lnx)",
            Self::Eydx => "d(lny)/dx",
        }
    }

    /// `'ey' in method`: the effect is on `ln y`.
    fn ey(self) -> bool {
        matches!(self, Self::Eyex | Self::Eydx)
    }

    /// `'ex' in method`: the effect is of `ln x`.
    fn ex(self) -> bool {
        matches!(self, Self::Eyex | Self::Dyex)
    }
}

impl fmt::Display for MargeffMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MargeffMethod {
    type Err = Error;

    /// statsmodels' `_check_margeff_args`: `Err` for a string other than the four options.
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "dydx" => Ok(Self::Dydx),
            "eyex" => Ok(Self::Eyex),
            "dyex" => Ok(Self::Dyex),
            "eydx" => Ok(Self::Eydx),
            _ => Err(Error::InvalidInput(format!(
                "method is not understood.  Got {s}"
            ))),
        }
    }
}

/// The exogenous values at which the effects are evaluated: the `atexog` argument of
/// statsmodels' `get_margeff`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AtExog {
    /// A dictionary `{column: value}`: each listed column of the design is replaced by the
    /// value, one number for every observation (a vector of length 1) or one per observation
    /// (a vector of length `nobs`). `at` is then applied to the changed design. Columns are
    /// zero-based; statsmodels' negative indices are not supported.
    Columns(Vec<(usize, DVector<f64>)>),
    /// A 2-d array that replaces the design: one column per column of the design and any
    /// number of rows (at least one). `at` is then applied to it, so `Overall` averages the
    /// effects over its rows. statsmodels' 1-d array is not supported (statsmodels fails on
    /// it); pass one row.
    Array(DMatrix<f64>),
}

/// Options of [`BinaryResults::get_margeff`](super::BinaryResults::get_margeff), the
/// arguments of statsmodels' `get_margeff(at, method, atexog, dummy, count)`.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct MargeffOptions {
    /// `at`, default [`MargeffAt::Overall`].
    pub at: MargeffAt,
    /// `method`, default [`MargeffMethod::Dydx`].
    pub method: MargeffMethod,
    /// `atexog`, default `None` (the design of the model).
    pub atexog: Option<AtExog>,
    /// `dummy`: treat every column with only the values 0 and 1 (both present) as binary, with
    /// the effect the change of the prediction from 0 to 1. Default `false`. As in
    /// statsmodels it needs `method` `Dydx` or `Eydx` and `at` `Overall`, `Mean` or `All`;
    /// a design without a binary column leaves the effects unchanged.
    pub dummy: bool,
    /// `count`: treat every column of non-negative integers (not constant and not binary) as
    /// a count, with the effect half the change of the prediction from `x - 1` to `x + 1`.
    /// Default `false`. The same restrictions on `method` and `at` as `dummy`.
    pub count: bool,
}

impl MargeffOptions {
    /// The defaults of statsmodels: `at='overall'`, `method='dydx'`, no `atexog`, no
    /// `dummy` or `count`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `at`.
    pub fn at(mut self, at: MargeffAt) -> Self {
        self.at = at;
        self
    }

    /// Set `method`.
    pub fn method(mut self, method: MargeffMethod) -> Self {
        self.method = method;
        self
    }

    /// Set `atexog`.
    pub fn atexog(mut self, atexog: AtExog) -> Self {
        self.atexog = Some(atexog);
        self
    }

    /// Set `dummy`.
    pub fn dummy(mut self, dummy: bool) -> Self {
        self.dummy = dummy;
        self
    }

    /// Set `count`.
    pub fn count(mut self, count: bool) -> Self {
        self.count = count;
        self
    }
}

/// Marginal effects with their inference, statsmodels' `DiscreteMargins` after
/// `get_margeff`. One entry per non-constant column of the design, in the order of the
/// columns.
///
/// `tvalues` and `pvalues` are NaN only where both the effect and `margeff_se` are 0 (z is
/// 0/0), as in statsmodels: for example every `Eyex` and `Dyex` effect at
/// [`MargeffAt::Zero`]. A nonzero effect with a zero standard error (statsmodels: an
/// infinite z) comes only from a degenerate `cov_params` and is `Err`, so no other field
/// is NaN or infinite.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DiscreteMargins {
    /// `margeff`: the marginal effects.
    pub margeff: DVector<f64>,
    /// `margeff_se`: their standard errors, by the delta method.
    pub margeff_se: DVector<f64>,
    /// `margeff_cov`: the covariance of the effects, `J V J'` with `V` the covariance of the
    /// parameters and `J` the derivative of the effects with respect to the parameters.
    pub margeff_cov: DMatrix<f64>,
    /// `tvalues`: `margeff / margeff_se`, z statistics.
    pub tvalues: DVector<f64>,
    /// `pvalues`: two-sided p-values from the standard normal distribution.
    pub pvalues: DVector<f64>,
    /// The names of the effects: the `exog_names` of the non-constant columns (the index of
    /// statsmodels' `summary_frame`).
    pub names: Vec<String>,
    /// `margeff_options['at']`.
    pub at: MargeffAt,
    /// `margeff_options['method']`.
    pub method: MargeffMethod,
    /// `dummy_idx`: the columns of the design (zero-based, the constant included in the
    /// count) treated as binary, `None` without `dummy` or when there is none.
    pub dummy_idx: Option<Vec<usize>>,
    /// `count_idx`: the columns treated as counts, `None` without `count` or when there is
    /// none.
    pub count_idx: Option<Vec<usize>>,
}

/// One row of [`DiscreteMargins::summary_frame`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MargeffRow {
    /// The name of the column (the index of the frame).
    pub name: String,
    /// The effect, the column named by [`MargeffMethod::label`] (`dy/dx`, ...).
    pub effect: f64,
    /// `Std. Err.`.
    pub std_err: f64,
    /// `z`.
    pub z: f64,
    /// `Pr(>|z|)`.
    pub pvalue: f64,
    /// `Conf. Int. Low`.
    pub conf_int_low: f64,
    /// `Cont. Int. Hi.` (spelled so in statsmodels).
    pub conf_int_hi: f64,
}

impl DiscreteMargins {
    /// Confidence intervals of the effects, like `conf_int(alpha)`: `margeff -+ q margeff_se`
    /// with `q` the `1 - alpha / 2` quantile of the standard normal. Returns
    /// `(lower, upper)`. `alpha` must be strictly between 0 and 1; `margeff_se` edited to
    /// another length than `margeff` is `Err`.
    pub fn conf_int(&self, alpha: f64) -> Result<(DVector<f64>, DVector<f64>)> {
        crate::validate::check_alpha(alpha)?;
        check_len(self.margeff.len(), self.margeff_se.len())?;
        let q = std_normal().inverse_cdf(1.0 - alpha / 2.0);
        let half = &self.margeff_se * q;
        Ok((&self.margeff - &half, &self.margeff + &half))
    }

    /// statsmodels' `summary_frame(alpha)`: one row per effect with the effect, its standard
    /// error, z, p-value and confidence interval. The column of the effect is named by
    /// [`MargeffMethod::label`] of [`method`](Self::method).
    ///
    /// A constant-only model gives an empty table (statsmodels fails to build the frame).
    /// `names`, `margeff_se`, `tvalues` or `pvalues` edited to another length than
    /// `margeff` is `Err`.
    pub fn summary_frame(&self, alpha: f64) -> Result<Vec<MargeffRow>> {
        let (lo, hi) = self.conf_int(alpha)?;
        let k = self.margeff.len();
        check_len(k, self.names.len())?;
        check_len(k, self.tvalues.len())?;
        check_len(k, self.pvalues.len())?;
        Ok((0..self.margeff.len())
            .map(|i| MargeffRow {
                name: self.names[i].clone(),
                effect: self.margeff[i],
                std_err: self.margeff_se[i],
                z: self.tvalues[i],
                pvalue: self.pvalues[i],
                conf_int_low: lo[i],
                conf_int_hi: hi[i],
            })
            .collect())
    }
}

/// The result fields are public: a vector edited to another length than `margeff` is `Err`.
fn check_len(expected: usize, got: usize) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(Error::DimensionMismatch {
            y: expected,
            x: got,
        })
    }
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal parameters are valid")
}

/// The pieces of a fitted binary model that the margins need.
pub(crate) struct MarginsInput<'a> {
    pub kind: Kind,
    pub exog: &'a DMatrix<f64>,
    pub params: &'a DVector<f64>,
    pub cov_params: &'a DMatrix<f64>,
    pub exog_names: &'a [String],
}

/// `cdf(z)`, `pdf(z)` and the derivative of the pdf, as `Logit.cdf` / `Logit.pdf` and
/// `Probit.cdf` / `Probit.pdf` of statsmodels.
fn dist(kind: Kind, normal: &Normal, z: f64) -> (f64, f64, f64) {
    match kind {
        Kind::Logit => {
            // statsmodels: 1/(1+exp(-X)) and exp(-X)/(1+exp(-X))**2. The pdf is computed from
            // the side where the exponential cannot overflow (statsmodels' form is NaN for
            // X below about -710; elsewhere the two agree to rounding).
            let cdf = 1.0 / (1.0 + (-z).exp());
            let e = (-z.abs()).exp();
            let pdf = e / ((1.0 + e) * (1.0 + e));
            (cdf, pdf, pdf * (1.0 - 2.0 * cdf))
        }
        Kind::Probit => {
            let pdf = normal.pdf(z);
            (normal.cdf(z), pdf, -z * pdf)
        }
    }
}

/// Constant columns, `exog.var(0) == 0` in statsmodels.
///
/// Divergence: a column is constant here when all its values are equal. numpy's variance
/// can be a rounding residue above 0 for equal values that are not exact in binary (a column
/// of 0.1 of some lengths), which statsmodels then treats as a regressor.
fn constant_columns(x: &DMatrix<f64>) -> Vec<bool> {
    x.column_iter()
        .map(|c| c.iter().all(|v| *v == c[0]))
        .collect()
}

/// statsmodels' `_isdummy`: columns whose minimum is 0, maximum is 1 and values integers.
fn dummy_columns(x: &DMatrix<f64>) -> Vec<usize> {
    (0..x.ncols())
        .filter(|&j| {
            let c = x.column(j);
            c.min() == 0.0 && c.max() == 1.0 && c.iter().all(|v| v % 1.0 == 0.0)
        })
        .collect()
}

/// statsmodels' `_iscount`: non-constant columns of non-negative integers that are not
/// dummies.
fn count_columns(x: &DMatrix<f64>, constant: &[bool], dummies: &[usize]) -> Vec<usize> {
    (0..x.ncols())
        .filter(|&j| {
            let c = x.column(j);
            !constant[j] && c.iter().all(|v| v % 1.0 == 0.0 && *v >= 0.0) && !dummies.contains(&j)
        })
        .collect()
}

/// `np.median` of one column: the middle value, or the mean of the two middle values.
fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.collect();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// statsmodels' `_get_margeff_exog`: the design at which the effects are evaluated.
fn margeff_exog(
    exog: &DMatrix<f64>,
    at: MargeffAt,
    atexog: Option<&AtExog>,
    constant: &[bool],
) -> Result<DMatrix<f64>> {
    let (n, k) = exog.shape();
    let mut x = exog.clone();
    match atexog {
        None => {}
        Some(AtExog::Columns(cols)) => {
            for (key, value) in cols {
                if *key >= k {
                    return Err(Error::InvalidInput(format!(
                        "atexog: index {key} is out of bounds for axis 1 with size {k}"
                    )));
                }
                crate::validate::check_finite("atexog", value.as_slice())?;
                match value.len() {
                    1 => x.column_mut(*key).fill(value[0]),
                    len if len == n => x.set_column(*key, value),
                    len => {
                        return Err(Error::InvalidInput(format!(
                            "atexog: the value of column {key} has {len} entries; \
                             it needs 1 or nobs = {n}"
                        )));
                    }
                }
            }
        }
        Some(AtExog::Array(a)) => {
            if a.ncols() != k {
                return Err(Error::InvalidInput(
                    "atexog does not have the same number of variables as exog".into(),
                ));
            }
            if a.nrows() == 0 {
                return Err(Error::InvalidInput("atexog has no rows".into()));
            }
            crate::validate::check_finite("atexog", a.as_slice())?;
            x = a.clone();
        }
    }
    Ok(match at {
        MargeffAt::Mean => DMatrix::from_fn(1, k, |_, j| x.column(j).mean()),
        MargeffAt::Median => DMatrix::from_fn(1, k, |_, j| median(x.column(j).iter().copied())),
        MargeffAt::Zero => DMatrix::from_fn(1, k, |_, j| if constant[j] { 1.0 } else { 0.0 }),
        MargeffAt::Overall | MargeffAt::All => x,
    })
}

/// Per observation of `x`: the prediction `F(x b)`, the value used in the discrete
/// effects (`F` or `ln F` for an `ey` method), and `dF/db` (or `d ln F/db`), the row of
/// statsmodels' `_derivative_predict`.
fn predict_and_gradient(
    kind: Kind,
    normal: &Normal,
    params: &DVector<f64>,
    x: &DMatrix<f64>,
    ey: bool,
) -> (DVector<f64>, DMatrix<f64>) {
    let xb = x * params;
    let (n, k) = x.shape();
    let mut value = DVector::zeros(n);
    let mut grad = DMatrix::zeros(n, k);
    for i in 0..n {
        let (cdf, pdf, _) = dist(kind, normal, xb[i]);
        value[i] = if ey { cdf.ln() } else { cdf };
        let scale = if ey { pdf / cdf } else { pdf };
        for l in 0..k {
            grad[(i, l)] = scale * x[(i, l)];
        }
    }
    (value, grad)
}

fn column_means(m: &DMatrix<f64>) -> DVector<f64> {
    DVector::from_fn(m.ncols(), |j, _| m.column(j).mean())
}

/// The effects (one row per row of `x`, one column per column of the design) and, unless
/// `at` is `All`, their derivative with respect to the parameters (one row per effect).
fn effects_and_jacobian(
    m: &MarginsInput<'_>,
    x: &DMatrix<f64>,
    method: MargeffMethod,
    at: MargeffAt,
    dummy_idx: Option<&[usize]>,
    count_idx: Option<&[usize]>,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let normal = std_normal();
    let b = m.params;
    let (n, k) = x.shape();
    let xb = x * b;
    let (ey, ex) = (method.ey(), method.ex());
    // `_derivative_exog`: f(xb) b_j, times x_j for `ex`, divided by F(xb) for `ey`.
    let mut effects = DMatrix::zeros(n, k);
    // statsmodels differentiates `_derivative_exog` with complex steps (`approx_fprime_cs`),
    // which is exact to rounding for these smooth functions, so the Jacobian is analytic:
    // d(f b_j)/db_l = f' x_l b_j + f [j == l]; d(1/F)/db_l = -f x_l / F^2.
    let mut jac = DMatrix::zeros(k, k);
    let rows = if at == MargeffAt::All { 0 } else { n };
    for i in 0..n {
        let (cdf, pdf, dpdf) = dist(m.kind, &normal, xb[i]);
        for j in 0..k {
            let mut e = pdf * b[j];
            if ex {
                e *= x[(i, j)];
            }
            if ey {
                e /= cdf;
            }
            effects[(i, j)] = e;
        }
        if i >= rows {
            continue;
        }
        for j in 0..k {
            for l in 0..k {
                let delta = if j == l { pdf } else { 0.0 };
                let mut d = dpdf * x[(i, l)] * b[j] + delta;
                if ey {
                    d = d / cdf - pdf * b[j] * pdf * x[(i, l)] / (cdf * cdf);
                }
                if ex {
                    d *= x[(i, j)];
                }
                jac[(j, l)] += d;
            }
        }
    }
    if rows > 0 {
        jac /= rows as f64;
    }

    // `_get_count_effects` and `_margeff_cov_params_count`: half the change from x - 1 to x + 1.
    for &c in count_idx.unwrap_or(&[]) {
        let mut x0 = x.clone();
        x0.column_mut(c).add_scalar_mut(-1.0);
        let (v0, g0) = predict_and_gradient(m.kind, &normal, b, &x0, ey);
        x0.column_mut(c).add_scalar_mut(2.0);
        let (v1, g1) = predict_and_gradient(m.kind, &normal, b, &x0, ey);
        effects.set_column(c, &((v1 - v0) / 2.0));
        if rows > 0 {
            jac.set_row(c, &(column_means(&(g1 - g0)) / 2.0).transpose());
        }
    }
    // `_get_dummy_effects` and `_margeff_cov_params_dummy`: the change from 0 to 1.
    for &d in dummy_idx.unwrap_or(&[]) {
        let mut x0 = x.clone();
        x0.column_mut(d).fill(0.0);
        let (v0, g0) = predict_and_gradient(m.kind, &normal, b, &x0, ey);
        x0.column_mut(d).fill(1.0);
        let (v1, g1) = predict_and_gradient(m.kind, &normal, b, &x0, ey);
        effects.set_column(d, &(v1 - v0));
        if rows > 0 {
            jac.set_row(d, &column_means(&(g1 - g0)).transpose());
        }
    }
    (effects, jac)
}

/// The checks, the evaluation design and the discrete columns shared by both entry points.
struct Prepared {
    x: DMatrix<f64>,
    effects_idx: Vec<usize>,
    dummy_idx: Option<Vec<usize>>,
    count_idx: Option<Vec<usize>>,
}

fn prepare(m: &MarginsInput<'_>, opts: &MargeffOptions) -> Result<Prepared> {
    let k = m.exog.ncols();
    // The result fields are public: check that they still fit the design.
    if m.params.len() != k || m.cov_params.shape() != (k, k) || m.exog_names.len() != k {
        return Err(Error::InvalidInput(format!(
            "params, cov_params and exog_names must match the {k} columns of the design"
        )));
    }
    crate::validate::check_finite("params", m.params.as_slice())?;
    crate::validate::check_finite("cov_params", m.cov_params.as_slice())?;
    if opts.dummy || opts.count {
        // `_check_discrete_args`.
        if opts.method.ex() {
            return Err(Error::InvalidInput(format!(
                "{} not allowed for discrete variables",
                opts.method
            )));
        }
        if matches!(opts.at, MargeffAt::Median | MargeffAt::Zero) {
            return Err(Error::InvalidInput(format!(
                "{} not allowed for discrete variables",
                opts.at
            )));
        }
    }
    let constant = constant_columns(m.exog);
    let dummies = dummy_columns(m.exog);
    let non_empty = |v: Vec<usize>| if v.is_empty() { None } else { Some(v) };
    let count_idx = if opts.count {
        non_empty(count_columns(m.exog, &constant, &dummies))
    } else {
        None
    };
    let dummy_idx = if opts.dummy { non_empty(dummies) } else { None };
    let x = margeff_exog(m.exog, opts.at, opts.atexog.as_ref(), &constant)?;
    let effects_idx = (0..k).filter(|&j| !constant[j]).collect();
    Ok(Prepared {
        x,
        effects_idx,
        dummy_idx,
        count_idx,
    })
}

fn non_finite() -> Error {
    Error::LinAlg(
        "the marginal effects are not finite (a predicted probability of 0 or 1 at the \
         evaluation point?)"
            .into(),
    )
}

pub(crate) fn get_margeff(m: &MarginsInput<'_>, opts: &MargeffOptions) -> Result<DiscreteMargins> {
    if opts.at == MargeffAt::All {
        return Err(Error::InvalidInput(
            "Only margeff are available when `at` is 'all'; use get_margeff_all".into(),
        ));
    }
    let p = prepare(m, opts)?;
    let (effects, jac) = effects_and_jacobian(
        m,
        &p.x,
        opts.method,
        opts.at,
        p.dummy_idx.as_deref(),
        p.count_idx.as_deref(),
    );
    // `_effects_at`: the mean over the observations, or the one row.
    let all_effects = if opts.at == MargeffAt::Overall {
        column_means(&effects)
    } else {
        effects.row(0).transpose()
    };
    let cov_all = &jac * m.cov_params * jac.transpose();
    let idx = &p.effects_idx;
    let margeff = DVector::from_fn(idx.len(), |i, _| all_effects[idx[i]]);
    let margeff_cov = DMatrix::from_fn(idx.len(), idx.len(), |i, j| cov_all[(idx[i], idx[j])]);
    let margeff_se = margeff_cov.diagonal().map(f64::sqrt);
    if margeff
        .iter()
        .chain(margeff_se.iter())
        .chain(margeff_cov.iter())
        .any(|v| !v.is_finite())
    {
        return Err(non_finite());
    }
    // A zero standard error of a nonzero effect would give an infinite z. A fitted model
    // cannot reach it (a positive definite cov_params gives a nonzero Jacobian row for every
    // nonzero effect); it means an edited, degenerate cov_params.
    if margeff
        .iter()
        .zip(margeff_se.iter())
        .any(|(e, se)| *se == 0.0 && *e != 0.0)
    {
        return Err(Error::LinAlg(
            "a marginal effect is nonzero with a zero standard error \
             (cov_params is degenerate)"
                .into(),
        ));
    }
    let tvalues = margeff.component_div(&margeff_se);
    let normal = std_normal();
    let pvalues = tvalues.map(|z| 2.0 * normal.cdf(-z.abs()));
    Ok(DiscreteMargins {
        margeff,
        margeff_se,
        margeff_cov,
        tvalues,
        pvalues,
        names: idx.iter().map(|&j| m.exog_names[j].clone()).collect(),
        at: opts.at,
        method: opts.method,
        dummy_idx: p.dummy_idx,
        count_idx: p.count_idx,
    })
}

pub(crate) fn get_margeff_all(m: &MarginsInput<'_>, opts: &MargeffOptions) -> Result<DMatrix<f64>> {
    if opts.at != MargeffAt::All {
        return Err(Error::InvalidInput(format!(
            "get_margeff_all needs `at` = 'all', got '{}'; use get_margeff",
            opts.at
        )));
    }
    let p = prepare(m, opts)?;
    let (effects, _) = effects_and_jacobian(
        m,
        &p.x,
        opts.method,
        opts.at,
        p.dummy_idx.as_deref(),
        p.count_idx.as_deref(),
    );
    let idx = &p.effects_idx;
    let out = DMatrix::from_fn(effects.nrows(), idx.len(), |i, j| effects[(i, idx[j])]);
    if out.iter().any(|v| !v.is_finite()) {
        return Err(non_finite());
    }
    Ok(out)
}
