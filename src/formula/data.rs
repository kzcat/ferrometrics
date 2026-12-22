//! Data sources for formulas: a small column store that works without Polars.

use std::borrow::Cow;

use crate::error::{Error, Result};

/// One column of a data set.
///
/// The variant decides how a formula treats the column, as with pandas dtypes in
/// patsy: numeric columns enter the design matrix as they are, and
/// [`Column::Categorical`] columns are expanded into dummy variables (Treatment
/// coding).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Column {
    /// Floating point values. `NaN` marks a missing value.
    Float(Vec<f64>),
    /// Integers (no missing values). Behaves like `Float` as a numeric regressor, except
    /// that `+`, `-`, `*`, `**` and unary `-` between integer operands stay integer and wrap
    /// around on overflow, as numpy's `int64` does, and that an integer raised to a negative
    /// integer power is an error, as in numpy. An integer literal in a formula is a Python
    /// `int` (any size up to 127 bits): it must fit `int64` to meet an `int64` column, and
    /// a literal-only subexpression such as `4000000000 * 4000000000` is exact. `C(x)` keeps
    /// the integers themselves as levels (so values above 2^53 stay distinct) and names them
    /// `2` rather than `2.0`, as pandas integer columns do.
    Int(Vec<i64>),
    /// Strings (or any labelled factor). `None` marks a missing value.
    Categorical {
        /// One label per row.
        values: Vec<Option<String>>,
        /// Level order. `None` means the sorted distinct values, which is what
        /// patsy does for string columns. Pass the order explicitly to mimic a
        /// pandas `Categorical` with ordered categories.
        levels: Option<Vec<String>>,
    },
}

impl Column {
    /// A numeric column from floats; use `f64::NAN` for missing values.
    pub fn float(values: impl IntoIterator<Item = f64>) -> Self {
        Column::Float(values.into_iter().collect())
    }

    /// An integer column.
    pub fn int(values: impl IntoIterator<Item = i64>) -> Self {
        Column::Int(values.into_iter().collect())
    }

    /// A string column whose levels are the sorted distinct values.
    pub fn categorical<S: Into<String>>(values: impl IntoIterator<Item = S>) -> Self {
        Column::Categorical {
            values: values.into_iter().map(|s| Some(s.into())).collect(),
            levels: None,
        }
    }

    /// A string column with missing values (`None`).
    pub fn categorical_opt<S: Into<String>>(values: impl IntoIterator<Item = Option<S>>) -> Self {
        Column::Categorical {
            values: values.into_iter().map(|s| s.map(Into::into)).collect(),
            levels: None,
        }
    }

    /// A string column with an explicit level order. The first level is the
    /// reference level of Treatment coding.
    pub fn categorical_with_levels<S: Into<String>, L: Into<String>>(
        values: impl IntoIterator<Item = S>,
        levels: impl IntoIterator<Item = L>,
    ) -> Self {
        Column::Categorical {
            values: values.into_iter().map(|s| Some(s.into())).collect(),
            levels: Some(levels.into_iter().map(Into::into).collect()),
        }
    }

    /// A boolean column. patsy treats booleans as categorical with levels
    /// `False` and `True`, so the labels are `"False"` and `"True"`.
    pub fn from_bools(values: impl IntoIterator<Item = bool>) -> Self {
        Column::Categorical {
            values: values
                .into_iter()
                .map(|b| Some(if b { "True" } else { "False" }.to_string()))
                .collect(),
            levels: Some(vec!["False".into(), "True".into()]),
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        match self {
            Column::Float(v) => v.len(),
            Column::Int(v) => v.len(),
            Column::Categorical { values, .. } => values.len(),
        }
    }

    /// Whether the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Anything a formula can read columns from.
///
/// Implemented by [`DataFrame`] and, with the `polars` cargo feature, by
/// `polars::prelude::DataFrame`.
pub trait DataSource {
    /// Number of rows.
    fn height(&self) -> usize;

    /// The column called `name`, or `None` if there is none.
    fn column(&self, name: &str) -> Result<Option<Cow<'_, Column>>>;
}

/// A minimal column-oriented data frame: named columns of equal length.
///
/// # Examples
///
/// ```
/// use ferrometrics::formula::{Column, DataFrame};
///
/// # fn main() -> ferrometrics::Result<()> {
/// // Python: pd.DataFrame({"y": [1.0, 2.0, 4.0], "g": ["a", "b", "a"]})
/// let mut df = DataFrame::new();
/// df.push("y", Column::float([1.0, 2.0, 4.0]))?;
/// df.push("g", Column::categorical(["a", "b", "a"]))?;
/// assert_eq!(df.height(), 3);
/// assert_eq!(df.names(), ["y", "g"]);
///
/// // Columns must have the same length and distinct names.
/// assert!(df.push("z", Column::float([1.0])).is_err());
/// assert!(df.push("y", Column::float([1.0, 2.0, 3.0])).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DataFrame {
    names: Vec<String>,
    columns: Vec<Column>,
}

impl DataFrame {
    /// An empty data frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build from `(name, column)` pairs.
    pub fn from_columns<S: Into<String>>(
        columns: impl IntoIterator<Item = (S, Column)>,
    ) -> Result<Self> {
        let mut df = Self::new();
        for (name, col) in columns {
            df.push(name, col)?;
        }
        Ok(df)
    }

    /// Append a column. Fails if the name is taken or the length differs from
    /// the existing columns.
    pub fn push(&mut self, name: impl Into<String>, column: Column) -> Result<&mut Self> {
        let name = name.into();
        if self.names.contains(&name) {
            return Err(Error::InvalidInput(format!("duplicate column {name:?}")));
        }
        if !self.columns.is_empty() && column.len() != self.height() {
            return Err(Error::InvalidInput(format!(
                "column {name:?} has {} rows but the data frame has {}",
                column.len(),
                self.height()
            )));
        }
        self.names.push(name);
        self.columns.push(column);
        Ok(self)
    }

    /// Number of rows (0 for a frame without columns).
    pub fn height(&self) -> usize {
        self.columns.first().map_or(0, Column::len)
    }

    /// Column names in insertion order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Look up a column by name.
    pub fn get(&self, name: &str) -> Option<&Column> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.columns[i])
    }
}

impl DataSource for DataFrame {
    fn height(&self) -> usize {
        DataFrame::height(self)
    }

    fn column(&self, name: &str) -> Result<Option<Cow<'_, Column>>> {
        Ok(self.get(name).map(Cow::Borrowed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_frame_validates_columns() {
        let mut df = DataFrame::new();
        df.push("a", Column::float([1.0, 2.0])).unwrap();
        assert!(df.push("a", Column::float([1.0, 2.0])).is_err());
        assert!(df.push("b", Column::float([1.0])).is_err());
        df.push("g", Column::categorical(["x", "y"])).unwrap();
        assert_eq!(df.height(), 2);
        assert_eq!(df.names(), ["a", "g"]);
        assert!(df.get("zzz").is_none());
    }
}
