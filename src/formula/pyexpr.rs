//! The Python-flavoured expressions inside a formula: `x`, `np.log(x + 1)`, `C(g)`.
//!
//! patsy hands every operand of a formula to Python's `eval`. Here a small
//! subset is evaluated directly: column names, numbers, `+ - * / **`,
//! parentheses, `np.log`, `np.exp`, `np.sqrt`, `I(...)` and `C(...)`.

use std::collections::HashMap;

use super::data::{Column, DataSource};
use crate::error::{Error, Result};

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Formula(msg.into()))
}

/// A Python token (only the kinds that matter for patsy's spacing rules).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Tok {
    Name(String),
    Number(String),
    Str(String),
    Op(String),
}

impl Tok {
    pub(crate) fn text(&self) -> &str {
        match self {
            Tok::Name(s) | Tok::Number(s) | Tok::Str(s) | Tok::Op(s) => s,
        }
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self, Tok::Op(s) if s == op)
    }
}

/// Split `code` into Python tokens.
pub(crate) fn tokenize(code: &str) -> Result<Vec<Tok>> {
    const TWO: [&str; 9] = ["**", "//", "==", "!=", "<=", ">=", "<<", ">>", "->"];
    let chars: Vec<char> = code.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            toks.push(Tok::Name(chars[start..i].iter().collect()));
        } else if c.is_ascii_digit()
            || (c == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit))
        {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                let mut j = i + 1;
                if j < chars.len() && (chars[j] == '+' || chars[j] == '-') {
                    j += 1;
                }
                if j < chars.len() && chars[j].is_ascii_digit() {
                    while j < chars.len() && chars[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            toks.push(Tok::Number(chars[start..i].iter().collect()));
        } else if c == '"' || c == '\'' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != c {
                if chars[i] == '\\' {
                    i += 1;
                }
                i += 1;
            }
            if i >= chars.len() {
                return err(format!("unterminated string in {code:?}"));
            }
            i += 1;
            toks.push(Tok::Str(chars[start..i].iter().collect()));
        } else if "~+-*/:()[]{},.=%&|^<>!@".contains(c) {
            let two: String = chars[i..chars.len().min(i + 2)].iter().collect();
            if TWO.contains(&two.as_str()) {
                toks.push(Tok::Op(two));
                i += 2;
            } else {
                toks.push(Tok::Op(c.to_string()));
                i += 1;
            }
        } else {
            return err(format!("unexpected character {c:?} in {code:?}"));
        }
    }
    Ok(toks)
}

const SPACE_BOTH: [&str; 19] = [
    "+", "-", "*", "/", "%", "&", "^", "|", "<", ">", "==", "<>", "!=", "<=", ">=", "<<", ">>",
    "**", "//",
];

/// Port of `patsy.tokens.pretty_untokenize`: the canonical spelling of a
/// Python expression, which patsy uses as the name of a factor.
pub(crate) fn pretty_untokenize(toks: &[Tok]) -> String {
    let mut text = String::new();
    let mut prev_was_space_delim = false;
    let mut prev_wants_space = false;
    let mut prev_was_open_paren_or_comma = false;
    let mut prev_was_object_like = false;
    let mut brackets: Vec<&str> = Vec::new();
    for tok in toks {
        match tok {
            Tok::Name(s) | Tok::Number(s) | Tok::Str(s) => {
                if prev_wants_space || prev_was_space_delim {
                    text.push(' ');
                }
                text.push_str(s);
                prev_wants_space = false;
                prev_was_space_delim = true;
            }
            Tok::Op(s) => {
                let s = s.as_str();
                if matches!(s, "(" | "[" | "{") {
                    brackets.push(s);
                } else if !brackets.is_empty() && matches!(s, ")" | "]" | "}") {
                    brackets.pop();
                }
                let mut before = SPACE_BOTH.contains(&s) || s == "!" || s == "~";
                let mut after = SPACE_BOTH.contains(&s) || s == "," || s == ":";
                if s == ":" && brackets.last() == Some(&"[") {
                    after = false;
                }
                if (s == "*" || s == "**") && prev_was_open_paren_or_comma {
                    before = false;
                    after = false;
                }
                if s == "=" && brackets.is_empty() {
                    before = true;
                    after = true;
                }
                if (s == "+" || s == "-") && !prev_was_object_like {
                    before = false;
                    after = false;
                }
                if prev_wants_space || before {
                    text.push(' ');
                }
                text.push_str(s);
                prev_wants_space = after;
                prev_was_space_delim = false;
            }
        }
        prev_was_object_like =
            matches!(tok, Tok::Name(_) | Tok::Number(_) | Tok::Str(_)) || tok.is_op(")");
        prev_was_open_paren_or_comma = tok.is_op("(") || tok.is_op(",");
    }
    text
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Parsed Python expression.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Expr {
    Number { value: f64, is_int: bool },
    Name(String),
    Neg(Box<Expr>),
    Pos(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

struct P<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl P<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if self.peek().is_some_and(|t| t.is_op(op)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expr(&mut self) -> Result<Expr> {
        let mut lhs = self.term()?;
        loop {
            let op = if self.eat_op("+") {
                BinOp::Add
            } else if self.eat_op("-") {
                BinOp::Sub
            } else {
                return Ok(lhs);
            };
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(self.term()?));
        }
    }

    fn term(&mut self) -> Result<Expr> {
        let mut lhs = self.unary()?;
        loop {
            let op = if self.eat_op("*") {
                BinOp::Mul
            } else if self.eat_op("/") {
                BinOp::Div
            } else {
                return Ok(lhs);
            };
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(self.unary()?));
        }
    }

    fn unary(&mut self) -> Result<Expr> {
        if self.eat_op("-") {
            Ok(Expr::Neg(Box::new(self.unary()?)))
        } else if self.eat_op("+") {
            Ok(Expr::Pos(Box::new(self.unary()?)))
        } else {
            self.power()
        }
    }

    fn power(&mut self) -> Result<Expr> {
        let base = self.atom()?;
        if self.eat_op("**") {
            // Right associative, and the exponent may carry a unary sign.
            let exp = self.unary()?;
            Ok(Expr::Bin(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn atom(&mut self) -> Result<Expr> {
        let Some(tok) = self.peek().cloned() else {
            return err("unexpected end of expression");
        };
        self.pos += 1;
        match tok {
            Tok::Number(s) => {
                let value: f64 = s
                    .parse()
                    .map_err(|_| Error::Formula(format!("bad number {s:?}")))?;
                Ok(Expr::Number {
                    value,
                    is_int: s.chars().all(|c| c.is_ascii_digit()),
                })
            }
            Tok::Name(first) => {
                let mut name = first;
                while self.peek().is_some_and(|t| t.is_op(".")) {
                    match self.toks.get(self.pos + 1) {
                        Some(Tok::Name(n)) => {
                            name = format!("{name}.{n}");
                            self.pos += 2;
                        }
                        _ => return err("expected a name after '.'"),
                    }
                }
                if self.eat_op("(") {
                    let mut args = Vec::new();
                    if !self.eat_op(")") {
                        loop {
                            args.push(self.expr()?);
                            if self.eat_op(")") {
                                break;
                            }
                            if !self.eat_op(",") {
                                return err(format!("expected ',' or ')' in call to {name}"));
                            }
                        }
                    }
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Name(name))
                }
            }
            Tok::Op(o) if o == "(" => {
                let e = self.expr()?;
                if !self.eat_op(")") {
                    return err("expected ')'");
                }
                Ok(e)
            }
            other => err(format!(
                "unsupported token {:?} in expression",
                other.text()
            )),
        }
    }
}

/// Parse a token list as one Python expression.
pub(crate) fn parse_expr(toks: &[Tok]) -> Result<Expr> {
    let mut p = P { toks, pos: 0 };
    let e = p.expr()?;
    if p.pos != toks.len() {
        return err(format!(
            "unsupported syntax near {:?} in {:?}",
            toks[p.pos].text(),
            pretty_untokenize(toks)
        ));
    }
    Ok(e)
}

/// The value of an evaluated factor, before missing rows are dropped.
#[derive(Debug, Clone)]
pub(crate) enum Value {
    Numeric {
        data: Vec<f64>,
        /// Came from an integer column (affects level names under `C()`).
        int: bool,
    },
    Categorical {
        /// Index into `levels`, `None` for a missing value.
        codes: Vec<Option<usize>>,
        levels: Vec<String>,
    },
}

impl Value {
    fn numeric(data: Vec<f64>) -> Self {
        Value::Numeric { data, int: false }
    }

    fn from_column(col: &Column) -> Result<Self> {
        Ok(match col {
            Column::Float(v) => Value::Numeric {
                data: v.clone(),
                int: false,
            },
            Column::Int(v) => Value::Numeric {
                data: v.iter().map(|&x| x as f64).collect(),
                int: true,
            },
            Column::Categorical { values, levels } => {
                let levels = match levels {
                    Some(l) => l.clone(),
                    None => {
                        let mut l: Vec<String> = values.iter().flatten().cloned().collect();
                        l.sort();
                        l.dedup();
                        l
                    }
                };
                let index: HashMap<&str, usize> = levels
                    .iter()
                    .enumerate()
                    .map(|(i, l)| (l.as_str(), i))
                    .collect();
                let codes = values
                    .iter()
                    .map(|v| match v {
                        None => Ok(None),
                        Some(s) => index.get(s.as_str()).copied().map(Some).ok_or_else(|| {
                            Error::Formula(format!("value {s:?} is not one of the levels"))
                        }),
                    })
                    .collect::<Result<_>>()?;
                Value::Categorical { codes, levels }
            }
        })
    }

    /// `C(x)`: make a factor categorical. Numeric values become levels in
    /// numeric order, named like Python prints them.
    fn into_categorical(self) -> Self {
        match self {
            Value::Numeric { data, int } => {
                let mut distinct: Vec<f64> = data.iter().copied().filter(|v| !v.is_nan()).collect();
                distinct.sort_by(f64::total_cmp);
                distinct.dedup();
                let name = |v: f64| {
                    if int {
                        format!("{}", v as i64)
                    } else {
                        format!("{v:?}")
                    }
                };
                let levels: Vec<String> = distinct.iter().map(|&v| name(v)).collect();
                let codes = data
                    .iter()
                    .map(|v| {
                        if v.is_nan() {
                            None
                        } else {
                            distinct.iter().position(|d| d == v)
                        }
                    })
                    .collect();
                Value::Categorical { codes, levels }
            }
            cat => cat,
        }
    }

    fn into_numeric(self, what: &str) -> Result<(Vec<f64>, bool)> {
        match self {
            Value::Numeric { data, int } => Ok((data, int)),
            Value::Categorical { .. } => err(format!(
                "{what} needs numeric data but got a categorical column"
            )),
        }
    }
}

fn zip_with(a: Vec<f64>, b: Vec<f64>, f: impl Fn(f64, f64) -> f64) -> Result<Vec<f64>> {
    if a.len() == 1 && b.len() != 1 {
        return Ok(b.iter().map(|&y| f(a[0], y)).collect());
    }
    if b.len() == 1 {
        return Ok(a.iter().map(|&x| f(x, b[0])).collect());
    }
    if a.len() != b.len() {
        return err("operands have different lengths");
    }
    Ok(a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect())
}

impl Expr {
    /// Evaluate against `data`. Scalars (from numeric literals) have length 1
    /// until they meet a column.
    pub(crate) fn eval<D: DataSource + ?Sized>(&self, data: &D) -> Result<Value> {
        match self {
            Expr::Number { value, is_int } => Ok(Value::Numeric {
                data: vec![*value],
                int: *is_int,
            }),
            Expr::Name(name) => match data.column(name)? {
                Some(col) => Value::from_column(&col),
                None => err(format!("name {name:?} is not defined in the data")),
            },
            Expr::Pos(e) => e.eval(data),
            Expr::Neg(e) => {
                let (v, int) = e.eval(data)?.into_numeric("unary '-'")?;
                Ok(Value::Numeric {
                    data: v.iter().map(|x| -x).collect(),
                    int,
                })
            }
            Expr::Bin(op, a, b) => {
                let (x, _) = a.eval(data)?.into_numeric("arithmetic")?;
                let (y, _) = b.eval(data)?.into_numeric("arithmetic")?;
                let f: fn(f64, f64) -> f64 = match op {
                    BinOp::Add => |a, b| a + b,
                    BinOp::Sub => |a, b| a - b,
                    BinOp::Mul => |a, b| a * b,
                    BinOp::Div => |a, b| a / b,
                    BinOp::Pow => f64::powf,
                };
                Ok(Value::numeric(zip_with(x, y, f)?))
            }
            Expr::Call(func, args) => {
                let [arg] = args.as_slice() else {
                    return err(format!(
                        "{func}() takes exactly one argument here (got {})",
                        args.len()
                    ));
                };
                let v = arg.eval(data)?;
                let math = |name: &str, f: fn(f64) -> f64, v: Value| -> Result<Value> {
                    let (d, _) = v.into_numeric(name)?;
                    Ok(Value::numeric(d.into_iter().map(f).collect()))
                };
                match func.as_str() {
                    "np.log" => math("np.log", f64::ln, v),
                    "np.exp" => math("np.exp", f64::exp, v),
                    "np.sqrt" => math("np.sqrt", f64::sqrt, v),
                    "I" => Ok(v),
                    "C" => Ok(v.into_categorical()),
                    other => err(format!(
                        "function {other:?} is not supported (supported: np.log, np.exp, \
                         np.sqrt, I, C)"
                    )),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(code: &str) -> String {
        pretty_untokenize(&tokenize(code).unwrap())
    }

    #[test]
    fn spacing_matches_patsy() {
        assert_eq!(norm("np.log( x )"), "np.log(x)");
        assert_eq!(norm("np.log(x+1)"), "np.log(x + 1)");
        assert_eq!(norm("np . log(x , y)"), "np.log(x, y)");
        assert_eq!(norm("I(x**2)"), "I(x ** 2)");
        assert_eq!(norm("np.exp(-x)"), "np.exp(-x)");
        assert_eq!(norm("np.exp(a - -x)"), "np.exp(a - -x)");
    }
}
