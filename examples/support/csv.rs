//! A minimal CSV reader for the examples: a header row, then comma-separated
//! numbers. Real code would use the `csv` crate or Polars (feature `polars`).

use std::collections::BTreeMap;

/// Columns of a numeric CSV file, by header name.
pub fn read_numeric_csv(path: &str) -> Result<BTreeMap<String, Vec<f64>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines
        .next()
        .ok_or_else(|| format!("{path}: empty file"))?
        .split(',')
        .map(|h| h.trim().to_string())
        .collect();
    let mut columns: BTreeMap<String, Vec<f64>> =
        header.iter().map(|h| (h.clone(), Vec::new())).collect();
    for (row, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() != header.len() {
            return Err(format!(
                "{path}: row {} has {} fields",
                row + 2,
                fields.len()
            ));
        }
        for (name, field) in header.iter().zip(fields) {
            let v = field
                .trim()
                .parse::<f64>()
                .map_err(|e| format!("{path}: row {}, column {name}: {e}", row + 2))?;
            columns.get_mut(name).unwrap().push(v);
        }
    }
    Ok(columns)
}

/// Path of a file in `examples/data`, independent of the working directory.
pub fn data_path(file: &str) -> String {
    format!("{}/examples/data/{file}", env!("CARGO_MANIFEST_DIR"))
}
