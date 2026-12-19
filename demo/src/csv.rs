//! A small CSV reader: a header row, comma separators and no quoting.
//!
//! Column types follow `pandas.read_csv` defaults, because the statsmodels side
//! of the page reads the same text with pandas and both engines must see the
//! same data: integers without missing values become integer columns (so
//! `C(x)` names the levels `2`, not `2.0`), other numbers become floats with
//! `NaN` for the pandas missing-value markers, `True`/`False` columns become
//! booleans, and everything else is a string (categorical) column.

use ferrometrics::formula::{Column, DataFrame};

/// The strings `pandas.read_csv` reads as missing by default.
const MISSING: [&str; 19] = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

/// The values of one column, typed as pandas would type them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Values {
    Int(Vec<i64>),
    Float(Vec<f64>),
    Bool(Vec<bool>),
    Text(Vec<Option<String>>),
}

impl Values {
    /// Type name shown on the page.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Values::Int(_) => "int",
            Values::Float(_) => "float",
            Values::Bool(_) => "bool",
            Values::Text(_) => "text",
        }
    }

    /// Number of missing values.
    pub(crate) fn missing(&self) -> usize {
        match self {
            Values::Int(_) | Values::Bool(_) => 0,
            Values::Float(v) => v.iter().filter(|x| x.is_nan()).count(),
            Values::Text(v) => v.iter().filter(|x| x.is_none()).count(),
        }
    }
}

/// A parsed CSV file.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Table {
    pub(crate) names: Vec<String>,
    pub(crate) columns: Vec<Values>,
    pub(crate) rows: usize,
}

impl Table {
    /// The table as a formula data frame.
    pub(crate) fn to_frame(&self) -> Result<DataFrame, String> {
        let columns = self.names.iter().zip(&self.columns).map(|(name, values)| {
            let column = match values {
                Values::Int(v) => Column::int(v.iter().copied()),
                Values::Float(v) => Column::float(v.iter().copied()),
                Values::Bool(v) => Column::from_bools(v.iter().copied()),
                Values::Text(v) => Column::categorical_opt(v.iter().cloned()),
            };
            (name.clone(), column)
        });
        DataFrame::from_columns(columns).map_err(|e| e.to_string())
    }

    /// A numeric column as floats (`NaN` for missing values).
    pub(crate) fn numeric(&self, name: &str) -> Result<Vec<f64>, String> {
        let i = self
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("there is no column named {name:?}"))?;
        match &self.columns[i] {
            // i64 to f64 is exact up to 2^53, far beyond any value a user types.
            Values::Int(v) => Ok(v.iter().map(|&x| x as f64).collect()),
            Values::Float(v) => Ok(v.clone()),
            other => Err(format!(
                "column {name:?} is not numeric (it was read as {})",
                other.kind()
            )),
        }
    }
}

/// Parse CSV text with a header row.
pub(crate) fn parse(text: &str) -> Result<Table, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if let Some(i) = text.lines().position(|l| l.contains('"')) {
        return Err(format!(
            "line {}: quoted fields are not supported by this page's simple CSV reader",
            i + 1
        ));
    }
    // pandas skips blank lines too (skip_blank_lines=True).
    let mut lines = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty());
    let (_, header) = lines.next().ok_or("the data is empty")?;
    let names: Vec<String> = header.split(',').map(|s| s.trim().to_string()).collect();
    for (i, name) in names.iter().enumerate() {
        if name.is_empty() {
            return Err(format!("column {} of the header has no name", i + 1));
        }
        if names[..i].contains(name) {
            return Err(format!("the column name {name:?} appears twice"));
        }
    }

    let mut raw: Vec<Vec<&str>> = vec![Vec::new(); names.len()];
    for (i, line) in lines {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() != names.len() {
            return Err(format!(
                "line {}: {} fields, but the header has {}",
                i + 1,
                fields.len(),
                names.len()
            ));
        }
        for (column, field) in raw.iter_mut().zip(fields) {
            column.push(field);
        }
    }
    let rows = raw[0].len();
    if rows == 0 {
        return Err("the data has a header row but no data rows".into());
    }
    Ok(Table {
        names,
        columns: raw.iter().map(|values| infer(values)).collect(),
        rows,
    })
}

fn is_missing(value: &str) -> bool {
    MISSING.contains(&value)
}

fn parse_bool(value: &str) -> Option<bool> {
    match value {
        "True" | "TRUE" | "true" => Some(true),
        "False" | "FALSE" | "false" => Some(false),
        _ => None,
    }
}

/// Type a column the way pandas does.
fn infer(values: &[&str]) -> Values {
    let any_missing = values.iter().any(|v| is_missing(v));
    if !any_missing && let Some(ints) = values.iter().map(|v| v.parse::<i64>().ok()).collect() {
        return Values::Int(ints);
    }
    let floats: Option<Vec<f64>> = values
        .iter()
        .map(|v| {
            if is_missing(v) {
                Some(f64::NAN)
            } else {
                v.parse::<f64>().ok()
            }
        })
        .collect();
    if let Some(floats) = floats {
        return Values::Float(floats);
    }
    if !any_missing && let Some(bools) = values.iter().map(|v| parse_bool(v)).collect() {
        return Values::Bool(bools);
    }
    Values::Text(
        values
            .iter()
            .map(|v| (!is_missing(v)).then(|| v.to_string()))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_follow_pandas() {
        let t = parse("i,f,m,b,s\n1,1.5,1,True,a\n2,2,NA,false,b\n3,1e3,,TRUE,\n").unwrap();
        assert_eq!(t.rows, 3);
        assert_eq!(t.columns[0], Values::Int(vec![1, 2, 3]));
        assert_eq!(t.columns[1], Values::Float(vec![1.5, 2.0, 1000.0]));
        let Values::Float(m) = &t.columns[2] else {
            panic!("a numeric column with missing values is float");
        };
        assert_eq!(m[0], 1.0);
        assert!(m[1].is_nan() && m[2].is_nan());
        assert_eq!(t.columns[3], Values::Bool(vec![true, false, true]));
        assert_eq!(
            t.columns[4],
            Values::Text(vec![Some("a".into()), Some("b".into()), None])
        );
        assert_eq!(t.columns[2].missing(), 2);
        assert_eq!(t.columns[4].kind(), "text");
    }

    #[test]
    fn trims_and_skips_blank_lines() {
        let t = parse("\u{feff}x , y\r\n\r\n 1, a \r\n2 ,b\r\n\n").unwrap();
        assert_eq!(t.names, ["x", "y"]);
        assert_eq!(t.columns[0], Values::Int(vec![1, 2]));
        assert_eq!(
            t.columns[1],
            Values::Text(vec![Some("a".into()), Some("b".into())])
        );
    }

    #[test]
    fn rejects_what_it_cannot_read() {
        let err = |text: &str| parse(text).unwrap_err();
        assert!(err("").contains("empty"));
        assert!(err("x,y\n").contains("no data rows"));
        assert!(err("x,y\n1,2,3\n").contains("line 2: 3 fields"));
        assert!(err("x,\n1,2\n").contains("no name"));
        assert!(err("x,x\n1,2\n").contains("appears twice"));
        assert!(err("x,y\n1,\"a,b\"\n").contains("quoted fields"));
    }

    #[test]
    fn numeric_columns() {
        let t = parse("x,y,s\n1,0.5,a\n2,NaN,b\n").unwrap();
        assert_eq!(t.numeric("x").unwrap(), [1.0, 2.0]);
        assert!(t.numeric("y").unwrap()[1].is_nan());
        assert!(t.numeric("s").unwrap_err().contains("not numeric"));
        assert!(t.numeric("z").unwrap_err().contains("no column"));
        assert_eq!(t.to_frame().unwrap().height(), 2);
    }
}
