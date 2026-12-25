//! Tests per formula term: `wald_test_terms` and `t_test_pairwise` of statsmodels'
//! `LikelihoodModelResults` (`statsmodels/base/model.py`, `statsmodels/stats/contrast.py`,
//! 0.14.6). The results types call these with their `params`, `cov_params` and design.

use std::collections::HashMap;

use nalgebra::{DMatrix, DVector};

use super::contrast::{Inference, WaldDistribution, WaldOptions, t_test, wald_test};
use super::multitest::{MultiTestMethod, multipletests};
use crate::error::{Error, Result};
use crate::formula::DesignInfo;

/// Options of `wald_test_terms` (statsmodels' `skip_single`, `extra_constraints` and
/// `combine_terms`; `scalar` has no counterpart, the statistics are numbers).
///
/// Start from [`WaldTestTermsOptions::new`] (all off, as in statsmodels) and use the
/// builder methods.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct WaldTestTermsOptions {
    /// `skip_single`: leave out the terms that have a single column. A combined test
    /// (`combine_terms`) still takes its columns.
    pub skip_single: bool,
    /// `extra_constraints`: more joint tests, each a row label and a restriction matrix `R`
    /// (one column per parameter, `q = 0`), added after the terms and the combined tests.
    pub extra_constraints: Vec<(String, DMatrix<f64>)>,
    /// `combine_terms`: for each string, one joint test of all the terms whose name
    /// contains it (a substring match, so `"g"` combines `C(g)` and `C(g):x`), added after
    /// the terms. Without a formula design the string is matched against the parameter
    /// names. A string that matches nothing is an `Err` (statsmodels: "need at least one
    /// array to concatenate").
    pub combine_terms: Vec<String>,
}

impl WaldTestTermsOptions {
    /// No skipped terms, no extra or combined tests.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `skip_single`.
    pub fn skip_single(mut self, skip_single: bool) -> Self {
        self.skip_single = skip_single;
        self
    }

    /// Add one entry to `extra_constraints`.
    pub fn extra_constraint(mut self, name: impl Into<String>, r_matrix: DMatrix<f64>) -> Self {
        self.extra_constraints.push((name.into(), r_matrix));
        self
    }

    /// Add one entry to `combine_terms`.
    pub fn combine_term(mut self, name: impl Into<String>) -> Self {
        self.combine_terms.push(name.into());
        self
    }
}

/// One row of [`WaldTestTermsResults::table`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct WaldTestTermsRow {
    /// The term name, the `combine_terms` string or the `extra_constraints` label (the
    /// index of statsmodels' `table`).
    pub name: String,
    /// `statistic`: the F statistic (`F` distribution) or the chi-squared statistic.
    pub statistic: f64,
    /// `pvalue`.
    pub pvalue: f64,
    /// `df_constraint`: the number of rows of the restriction matrix, as in statsmodels
    /// (even where the test itself uses a lower rank, see
    /// [`WaldTestResults::df_num`](super::contrast::WaldTestResults::df_num)).
    pub df_constraint: usize,
    /// `df_denom`: the residual degrees of freedom for the F distribution, `None` for the
    /// chi-squared distribution (statsmodels has no such column then).
    pub df_denom: Option<f64>,
}

/// Result of `wald_test_terms`, statsmodels' `WaldTestResults` with a `table`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct WaldTestTermsResults {
    /// `F` when the results use the t distribution (`use_t`), else chi-squared.
    pub distribution: WaldDistribution,
    /// One row per test: the terms in the order of their columns, then the
    /// `combine_terms` tests, then the `extra_constraints`.
    pub table: Vec<WaldTestTermsRow>,
}

/// Options of `t_test_pairwise` (statsmodels' `method`, `alpha` and `factor_labels`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TTestPairwiseOptions {
    /// `method`: the corrections of [`multipletests`], one pair of columns each. The
    /// default is `[HolmSidak]`, statsmodels' `method="hs"`. An empty list gives no
    /// corrected columns. A method listed twice gives two equal entries (statsmodels keeps
    /// one column).
    pub method: Vec<MultiTestMethod>,
    /// `alpha`: the family-wise level of the reject decisions, default 0.05. It does not
    /// change the confidence interval, which is always 95% as in statsmodels.
    pub alpha: f64,
    /// `factor_labels`: labels of the levels for the row names, one per level of the
    /// factor; `None` uses the levels of the design.
    pub factor_labels: Option<Vec<String>>,
}

impl Default for TTestPairwiseOptions {
    fn default() -> Self {
        Self {
            method: vec![MultiTestMethod::HolmSidak],
            alpha: 0.05,
            factor_labels: None,
        }
    }
}

impl TTestPairwiseOptions {
    /// The defaults of statsmodels: `method="hs"`, `alpha=0.05`, no `factor_labels`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the corrections (`method`, a list in statsmodels).
    pub fn method(mut self, method: Vec<MultiTestMethod>) -> Self {
        self.method = method;
        self
    }

    /// Set `alpha`.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set `factor_labels`.
    pub fn factor_labels(mut self, labels: Vec<String>) -> Self {
        self.factor_labels = Some(labels);
        self
    }
}

/// One row of [`MultiCompResult::result_frame`]: the comparison of two levels.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MultiCompRow {
    /// The row label, `"<level j>-<level i>"` for levels `i < j` (`"b-a"`).
    pub name: String,
    /// `coef`: the estimated difference between the effects of level `j` and level `i`.
    pub coef: f64,
    /// `std err`.
    pub std_err: f64,
    /// `t` (or `z` when the results use the normal distribution).
    pub tvalue: f64,
    /// `P>|t|` (or `P>|z|`): the uncorrected two-sided p-value.
    pub pvalue: f64,
    /// `Conf. Int. Low`: the lower bound of the 95% confidence interval.
    pub conf_int_low: f64,
    /// `Conf. Int. Upp.`: the upper bound.
    pub conf_int_upp: f64,
    /// `pvalue-<method>`: the corrected p-value for each entry of
    /// [`MultiCompResult::method`], in that order.
    pub pvalue_corrected: Vec<f64>,
    /// `reject-<method>`: the reject decision at `alpha` for each method.
    pub reject: Vec<bool>,
}

/// Result of `t_test_pairwise`, statsmodels' `MultiCompResult`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MultiCompResult {
    /// `result_frame`: one row per pair of levels `i < j`, in the order
    /// `(0, 1), (0, 2), ..., (1, 2), ...`.
    pub result_frame: Vec<MultiCompRow>,
    /// The corrections, in the order of the entries of `pvalue_corrected` and `reject`.
    pub method: Vec<MultiTestMethod>,
    /// Whether `tvalue` and `pvalue` use the t distribution (`t`, `P>|t|`) or the normal.
    pub use_t: bool,
    /// `contrasts`: the restriction matrix of the t tests, one row per pair and one column
    /// per parameter.
    pub contrasts: DMatrix<f64>,
    /// `contrast_labels`: the row names.
    pub contrast_labels: Vec<String>,
    /// `term`: the name of the tested term.
    pub term: String,
    /// `term_encoding_matrix`: the contrast matrix of the factor in the design, one row per
    /// level and one column per column of the term.
    pub term_encoding_matrix: DMatrix<f64>,
}

pub(crate) fn wald_test_terms(
    m: &Inference<'_>,
    design: Option<&DesignInfo>,
    exog_names: &[String],
    opts: &WaldTestTermsOptions,
) -> Result<WaldTestTermsResults> {
    let k = m.params.len();
    // The results have public fields: check that the design matches the parameters.
    let terms: Vec<(String, std::ops::Range<usize>)> = match design {
        Some(d) => {
            check_design(d, exog_names, k)?;
            d.term_name_slices()
                .into_iter()
                .map(|(n, r)| (n.to_string(), r))
                .collect()
        }
        None => {
            if exog_names.len() != k {
                return Err(Error::InvalidInput(format!(
                    "there are {} exog names but the results have {k} parameters",
                    exog_names.len()
                )));
            }
            exog_names
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), i..i + 1))
                .collect()
        }
    };
    // statsmodels: a term is matched once per entry of `combine_terms`, so a string given
    // twice collects its columns twice.
    let mut combined: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut constraints: Vec<(String, DMatrix<f64>)> = Vec::new();
    for (name, cols) in &terms {
        for cname in &opts.combine_terms {
            if name.contains(cname.as_str()) {
                combined
                    .entry(cname.as_str())
                    .or_default()
                    .extend(cols.clone());
            }
        }
        // Without a design every parameter is a single column, and statsmodels skips all.
        if opts.skip_single && (cols.len() == 1 || design.is_none()) {
            continue;
        }
        constraints.push((name.clone(), selection(k, cols.clone())));
    }
    for cname in &opts.combine_terms {
        let Some(cols) = combined.get(cname.as_str()) else {
            return Err(Error::InvalidInput(format!(
                "combine_terms: {cname:?} is not part of any term name{}",
                if design.is_some() {
                    ""
                } else {
                    " (parameter name, the model has no formula design)"
                }
            )));
        };
        constraints.push((cname.clone(), selection(k, cols.iter().copied())));
    }
    constraints.extend(opts.extra_constraints.iter().cloned());

    let mut table = Vec::with_capacity(constraints.len());
    for (name, r) in constraints {
        let wt = wald_test(m, &r, None, None, &WaldOptions::new()).map_err(|e| match e {
            Error::InvalidInput(msg) => Error::InvalidInput(format!("{name}: {msg}")),
            other => other,
        })?;
        table.push(WaldTestTermsRow {
            name,
            statistic: wt.statistic,
            pvalue: wt.pvalue,
            df_constraint: r.nrows(),
            df_denom: wt.df_denom,
        });
    }
    Ok(WaldTestTermsResults {
        distribution: if m.use_t {
            WaldDistribution::F
        } else {
            WaldDistribution::ChiSquared
        },
        table,
    })
}

/// The results have public fields: check that the design is the one of the parameters.
fn check_design(design: &DesignInfo, exog_names: &[String], k: usize) -> Result<()> {
    if design.column_names().len() != k || design.column_names() != exog_names {
        return Err(Error::InvalidInput(format!(
            "design_info does not match the results: its {} columns are not the {k} parameters \
             named in exog_names",
            design.column_names().len()
        )));
    }
    Ok(())
}

/// The rows of the `k x k` identity matrix for `cols`.
fn selection(k: usize, cols: impl IntoIterator<Item = usize>) -> DMatrix<f64> {
    let cols: Vec<usize> = cols.into_iter().collect();
    DMatrix::from_fn(cols.len(), k, |i, j| f64::from(u8::from(cols[i] == j)))
}

pub(crate) fn t_test_pairwise(
    m: &Inference<'_>,
    design: Option<&DesignInfo>,
    exog_names: &[String],
    term_name: &str,
    opts: &TTestPairwiseOptions,
) -> Result<MultiCompResult> {
    crate::validate::check_alpha(opts.alpha)?;
    let Some(design) = design else {
        return Err(Error::InvalidInput(
            "t_test_pairwise needs a model built from a formula (the results have no \
             design_info)"
                .into(),
        ));
    };
    let k_params = m.params.len();
    check_design(design, exog_names, k_params)?;
    let coding = design.single_factor_coding(term_name)?;
    let k_level = coding.levels.len();
    let labels_src = match &opts.factor_labels {
        None => coding.levels.clone(),
        Some(l) if l.len() == k_level => l.clone(),
        Some(l) => {
            return Err(Error::InvalidInput(format!(
                "factor_labels has the wrong length, should be {k_level} (got {})",
                l.len()
            )));
        }
    };
    if k_level < 2 {
        return Err(Error::InvalidInput(format!(
            "the term {term_name:?} has {k_level} level; pairwise comparisons need two"
        )));
    }
    // statsmodels: `-contrast_allpairs(k_level)` (row `(i, j)` is `e_j - e_i` for `i < j`),
    // times the encoding matrix, embedded at the first column of the term.
    let pairs: Vec<(usize, usize)> = (0..k_level)
        .flat_map(|i| (i + 1..k_level).map(move |j| (i, j)))
        .collect();
    let cm = &coding.contrast;
    let width = cm.ncols();
    let mut contrasts = DMatrix::zeros(pairs.len(), k_params);
    for (row, &(i, j)) in pairs.iter().enumerate() {
        for c in 0..width {
            contrasts[(row, coding.start + c)] = cm[(j, c)] - cm[(i, c)];
        }
    }
    let labels: Vec<String> = pairs
        .iter()
        .map(|&(i, j)| format!("{}-{}", labels_src[j], labels_src[i]))
        .collect();
    let tt = t_test(m, &contrasts, None, None, None)?;
    // `summary_frame()` of the t test, with its default alpha of 0.05.
    let (low, upp) = tt.conf_int(0.05)?;
    let mut corrected: Vec<(DVector<f64>, Vec<bool>)> = Vec::with_capacity(opts.method.len());
    for &meth in &opts.method {
        let mt = multipletests(&tt.pvalue, opts.alpha, meth, false, false)?;
        corrected.push((mt.pvals_corrected, mt.reject));
    }
    let result_frame = labels
        .iter()
        .enumerate()
        .map(|(r, name)| MultiCompRow {
            name: name.clone(),
            coef: tt.effect[r],
            std_err: tt.sd[r],
            tvalue: tt.tvalue[r],
            pvalue: tt.pvalue[r],
            conf_int_low: low[r],
            conf_int_upp: upp[r],
            pvalue_corrected: corrected.iter().map(|(p, _)| p[r]).collect(),
            reject: corrected.iter().map(|(_, rej)| rej[r]).collect(),
        })
        .collect();
    Ok(MultiCompResult {
        result_frame,
        method: opts.method.clone(),
        use_t: tt.use_t,
        contrasts,
        contrast_labels: labels,
        term: term_name.to_string(),
        term_encoding_matrix: coding.contrast,
    })
}
