//! OLS on the Longley data from a CSV file, with an R-style formula.
//!
//! ```sh
//! cargo run --example ols_longley
//! ```
//!
//! The same model in Python, whose output is in
//! `examples/data/longley_statsmodels_summary.txt`:
//!
//! ```python
//! import statsmodels.api as sm, statsmodels.formula.api as smf
//! df = sm.datasets.longley.load_pandas().data
//! print(smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=df).fit().summary())
//! ```
//!
//! Longley (1967) is a classic test of numerical accuracy: the design has a
//! condition number of 4.9e9. The data are public domain.

#[path = "support/csv.rs"]
mod csv;

use ferrometrics::formula::{self, Column, DataFrame};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let columns = csv::read_numeric_csv(&csv::data_path("longley.csv"))?;
    let df = DataFrame::from_columns(
        columns
            .into_iter()
            .map(|(name, values)| (name, Column::float(values))),
    )?;

    let res = formula::ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", &df)?.fit()?;
    println!("{}", res.summary());

    // Individual results, named as in statsmodels.
    let year = res.exog_names.iter().position(|n| n == "YEAR").unwrap();
    println!(
        "YEAR: coef {:.4}, std err {:.3}, p-value {:.4}",
        res.params[year], res.bse[year], res.pvalues[year]
    );
    Ok(())
}
