//! `polars::prelude::DataFrame` as a formula data source (cargo feature `polars`).
//!
//! Column mapping:
//!
//! | Polars dtype | Formula column |
//! |---|---|
//! | `Float32`, `Float64` | [`Column::Float`], null is `NaN` |
//! | integers without nulls | [`Column::Int`] |
//! | integers with nulls | [`Column::Float`] with `NaN`, like pandas |
//! | `Boolean` | categorical with levels `False`, `True` |
//! | `String` | categorical, sorted levels |
//! | `Categorical` | categorical, sorted levels |
//! | `Enum` | categorical, in the order of the enum categories |

use std::borrow::Cow;

use polars::prelude::{DataFrame, DataType, PolarsError, Series};

use super::data::{Column, DataSource};
use crate::error::{Error, Result};

fn pl(e: PolarsError) -> Error {
    Error::InvalidInput(format!("polars: {e}"))
}

fn strings(s: &Series) -> Result<Vec<Option<String>>> {
    let s = s.cast(&DataType::String).map_err(pl)?;
    Ok(s.str()
        .map_err(pl)?
        .iter()
        .map(|v| v.map(str::to_string))
        .collect())
}

fn to_floats(s: &Series) -> Result<Vec<f64>> {
    let s = s.cast(&DataType::Float64).map_err(pl)?;
    Ok(s.f64()
        .map_err(pl)?
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect())
}

fn convert(s: &Series) -> Result<Column> {
    let dtype = s.dtype();
    if dtype.is_float() {
        return Ok(Column::Float(to_floats(s)?));
    }
    if dtype.is_integer() {
        // UInt64 values beyond i64 become null in the cast and fall back to floats.
        if s.null_count() == 0
            && let Ok(i) = s.cast(&DataType::Int64)
            && i.null_count() == 0
        {
            let ca = i.i64().map_err(pl)?;
            return Ok(Column::Int(ca.iter().flatten().collect()));
        }
        return Ok(Column::Float(to_floats(s)?));
    }
    match dtype {
        DataType::Boolean => {
            let ca = s.bool().map_err(pl)?;
            Ok(Column::Categorical {
                values: ca
                    .iter()
                    .map(|v| v.map(|b| if b { "True" } else { "False" }.to_string()))
                    .collect(),
                levels: Some(vec!["False".into(), "True".into()]),
            })
        }
        DataType::String | DataType::Categorical(..) => Ok(Column::Categorical {
            values: strings(s)?,
            levels: None,
        }),
        DataType::Enum(categories, _) => Ok(Column::Categorical {
            values: strings(s)?,
            levels: Some(
                categories
                    .categories()
                    .values_iter()
                    .map(str::to_string)
                    .collect(),
            ),
        }),
        other => Err(Error::InvalidInput(format!(
            "polars column of type {other:?} cannot be used in a formula"
        ))),
    }
}

impl DataSource for DataFrame {
    fn height(&self) -> usize {
        DataFrame::height(self)
    }

    fn column(&self, name: &str) -> Result<Option<Cow<'_, Column>>> {
        match DataFrame::column(self, name) {
            Ok(col) => Ok(Some(Cow::Owned(convert(col.as_materialized_series())?))),
            Err(_) => Ok(None),
        }
    }
}
