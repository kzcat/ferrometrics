//! The Python-flavoured expressions inside a formula: `x`, `np.log(x + 1)`, `C(g)`.
//!
//! patsy hands every operand of a formula to Python's `eval`. Here a small
//! subset is evaluated directly: column names, numbers, `+ - * / **`,
//! parentheses, `np.log`, `np.exp`, `np.sqrt`, `I(...)`, `C(...)` with contrasts and
//! levels, the stateful transforms `center`, `standardize` and `scale`, and `Q(...)`.
//!
//! Arithmetic follows what Python and NumPy do with the operands, not one number type:
//! a literal, or an expression of literals only, is a Python `int` or `float` (an `int`
//! is exact, up to 127 bits here; `/` gives a correctly rounded `float`; dividing by zero
//! or `0 ** -1` raises); an `int64` column is an `int64` array (`+ - * **` and unary `-`
//! wrap around, an exponent below zero raises, and a Python `int` that does not fit
//! `int64` raises `OverflowError`, except in a division); anything else is `float64`.

use std::cmp::Ordering;
use std::collections::HashMap;

use super::contrast::{Contrast, Levels, Lit, Num};
use super::data::{Column, DataSource};
use crate::error::{Error, Result};

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Formula(msg.into()))
}

/// Deepest nesting of parentheses, brackets, calls and unary signs inside one
/// operand. Deeper input is rejected so that parsing and evaluation cannot
/// overflow the stack.
pub(crate) const MAX_EXPR_DEPTH: usize = 64;

/// Most syntax nodes (numbers, names, strings, operators and calls) in one
/// operand, for the same reason.
pub(crate) const MAX_EXPR_NODES: usize = 1_000;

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
    Number {
        value: f64,
        is_int: bool,
        /// The exact value of an integer token, which `value` cannot hold above 2^53.
        /// `None` for a float token or an integer that does not fit in an `i128`.
        exact: Option<i128>,
    },
    Name(String),
    /// A string literal (quotes removed, escapes decoded).
    Str(String),
    /// A list display `[a, b]`.
    List(Vec<Expr>),
    Neg(Box<Expr>),
    Pos(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    /// `f(positional..., keyword=value...)`.
    Call(String, Vec<Expr>, Vec<(String, Expr)>),
}

/// Decode the text of a Python string token (`'a b'`, `"x"`).
fn decode_str(tok: &str) -> String {
    let inner = &tok[1..tok.len() - 1];
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(o) => out.push(o),
            None => out.push('\\'),
        }
    }
    out
}

struct P<'a> {
    toks: &'a [Tok],
    pos: usize,
    /// Current nesting depth, see [`MAX_EXPR_DEPTH`].
    depth: usize,
    /// Nodes created so far, see [`MAX_EXPR_NODES`].
    nodes: usize,
}

impl P<'_> {
    /// Count a new syntax node.
    fn node(&mut self) -> Result<()> {
        self.nodes += 1;
        if self.nodes > MAX_EXPR_NODES {
            return err(format!(
                "the expression has more than {MAX_EXPR_NODES} elements"
            ));
        }
        Ok(())
    }

    /// Go one level deeper, run `f`, and come back.
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.depth += 1;
        if self.depth > MAX_EXPR_DEPTH {
            return err(format!(
                "the expression is nested more than {MAX_EXPR_DEPTH} levels deep"
            ));
        }
        let out = f(self);
        self.depth -= 1;
        out
    }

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
        self.nested(Self::expr_inner)
    }

    fn expr_inner(&mut self) -> Result<Expr> {
        let mut lhs = self.term()?;
        loop {
            let op = if self.eat_op("+") {
                BinOp::Add
            } else if self.eat_op("-") {
                BinOp::Sub
            } else {
                return Ok(lhs);
            };
            self.node()?;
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
            self.node()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(self.unary()?));
        }
    }

    fn unary(&mut self) -> Result<Expr> {
        self.nested(|p| {
            if p.eat_op("-") {
                p.node()?;
                Ok(Expr::Neg(Box::new(p.unary()?)))
            } else if p.eat_op("+") {
                p.node()?;
                Ok(Expr::Pos(Box::new(p.unary()?)))
            } else {
                p.power()
            }
        })
    }

    fn power(&mut self) -> Result<Expr> {
        let base = self.atom()?;
        if self.eat_op("**") {
            // Right associative, and the exponent may carry a unary sign.
            self.node()?;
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
        self.node()?;
        match tok {
            Tok::Number(s) => {
                let value: f64 = s
                    .parse()
                    .map_err(|_| Error::Formula(format!("bad number {s:?}")))?;
                let is_int = s.chars().all(|c| c.is_ascii_digit());
                Ok(Expr::Number {
                    value,
                    is_int,
                    exact: if is_int { s.parse().ok() } else { None },
                })
            }
            Tok::Str(s) => Ok(Expr::Str(decode_str(&s))),
            Tok::Op(o) if o == "[" => {
                let mut items = Vec::new();
                if !self.eat_op("]") {
                    loop {
                        items.push(self.expr()?);
                        if self.eat_op("]") {
                            break;
                        }
                        if !self.eat_op(",") {
                            return err("expected ',' or ']' in a list");
                        }
                        if self.eat_op("]") {
                            break;
                        }
                    }
                }
                Ok(Expr::List(items))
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
                    let mut kwargs: Vec<(String, Expr)> = Vec::new();
                    if !self.eat_op(")") {
                        loop {
                            let keyword =
                                match (self.toks.get(self.pos), self.toks.get(self.pos + 1)) {
                                    (Some(Tok::Name(k)), Some(t)) if t.is_op("=") => {
                                        Some(k.clone())
                                    }
                                    _ => None,
                                };
                            if let Some(k) = keyword {
                                self.pos += 2;
                                if kwargs.iter().any(|(n, _)| *n == k) {
                                    return err(format!(
                                        "keyword argument repeated: {k} in call to {name}"
                                    ));
                                }
                                kwargs.push((k, self.expr()?));
                            } else {
                                if !kwargs.is_empty() {
                                    return err("positional argument follows keyword argument");
                                }
                                args.push(self.expr()?);
                            }
                            if self.eat_op(")") {
                                break;
                            }
                            if !self.eat_op(",") {
                                return err(format!("expected ',' or ')' in call to {name}"));
                            }
                            if self.eat_op(")") {
                                break;
                            }
                        }
                    }
                    Ok(Expr::Call(name, args, kwargs))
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
    let mut p = P {
        toks,
        pos: 0,
        depth: 0,
        nodes: 0,
    };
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
        /// The integers themselves when `data` came from an integer column, so that
        /// `C()` can tell apart values that round to the same `f64` (above 2^53).
        exact: Option<Vec<i64>>,
    },
    Categorical {
        /// Index into `levels`, `None` for a missing value.
        codes: Vec<Option<usize>>,
        levels: Vec<String>,
        /// Numeric value of each level when the factor was made from numbers,
        /// so that a contrast can name a level by value (`Treatment(2)`).
        level_nums: Option<Vec<Num>>,
        /// How the factor is coded: Treatment unless `C(x, contrast)` says otherwise.
        contrast: Contrast,
        /// The categories of the data frame column when the factor is that column as it is,
        /// a pandas `Categorical` in patsy's terms (an explicit level order); `None` once
        /// `C()` has wrapped it, or when the levels were found from the values. patsy
        /// compares the categories of such a column with the levels of a fitted design.
        bare: Option<Vec<String>>,
    },
}

impl Value {
    fn numeric(data: Vec<f64>) -> Self {
        Value::Numeric {
            data,
            int: false,
            exact: None,
        }
    }

    fn from_column(col: &Column) -> Result<Self> {
        Ok(match col {
            Column::Float(v) => Value::numeric(v.clone()),
            Column::Int(v) => Value::Numeric {
                data: v.iter().map(|&x| x as f64).collect(),
                int: true,
                exact: Some(v.clone()),
            },
            Column::Categorical { values, levels } => {
                let explicit = levels.is_some();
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
                Value::Categorical {
                    codes,
                    bare: explicit.then(|| levels.clone()),
                    levels,
                    level_nums: None,
                    contrast: Contrast::default(),
                }
            }
        })
    }

    /// `C(x, contrast, levels)`: make a factor categorical. Numeric values
    /// become levels in numeric order, named like Python prints them. Explicit
    /// `levels` fix the level order (and may add unused levels); an observation
    /// that is not one of them is an error, as in patsy.
    fn into_categorical(
        self,
        contrast: Option<Contrast>,
        levels: Option<Vec<Lit>>,
    ) -> Result<Self> {
        let (codes, old_labels, old_nums, old_contrast) = match self {
            Value::Numeric {
                exact: Some(ints), ..
            } => {
                // Integer data keeps its identity: `f64` cannot tell apart the
                // integers above 2^53, but Python's `int64` levels can.
                let mut distinct = ints.clone();
                distinct.sort_unstable();
                distinct.dedup();
                let labels: Vec<String> = distinct.iter().map(i64::to_string).collect();
                let codes: Vec<Option<usize>> = ints
                    .iter()
                    .map(|v| distinct.binary_search(v).ok())
                    .collect();
                let nums = distinct.iter().map(|&v| Num::Int(v)).collect();
                (codes, labels, Some(nums), Contrast::default())
            }
            Value::Numeric { data, int, .. } => {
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
                let labels: Vec<String> = distinct.iter().map(|&v| name(v)).collect();
                let codes: Vec<Option<usize>> = data
                    .iter()
                    .map(|v| {
                        if v.is_nan() {
                            None
                        } else {
                            // `distinct` is sorted and has no NaN.
                            distinct
                                .binary_search_by(|d| d.partial_cmp(v).unwrap_or(Ordering::Equal))
                                .ok()
                        }
                    })
                    .collect();
                let nums = distinct.iter().map(|&v| Num::Float(v)).collect();
                (codes, labels, Some(nums), Contrast::default())
            }
            Value::Categorical {
                codes,
                levels,
                level_nums,
                contrast,
                ..
            } => (codes, levels, level_nums, contrast),
        };
        let contrast = contrast.unwrap_or(old_contrast);
        let Some(lits) = levels else {
            return Ok(Value::Categorical {
                codes,
                levels: old_labels,
                level_nums: old_nums,
                contrast,
                bare: None,
            });
        };
        if lits.iter().any(|l| matches!(l, Lit::None)) {
            return err("None is not a valid level");
        }
        let new_nums = if lits.iter().all(|l| l.number().is_some()) {
            Some(lits.iter().filter_map(Lit::num).collect::<Vec<Num>>())
        } else if lits.iter().all(|l| l.number().is_none()) {
            None
        } else {
            return err("the levels must be all numbers or all strings");
        };
        let old = Levels {
            labels: &old_labels,
            nums: old_nums.as_deref(),
        };
        let remap: Vec<Option<usize>> = (0..old_labels.len())
            .map(|o| lits.iter().position(|l| old.matches(o, l)))
            .collect();
        let new_codes = codes
            .iter()
            .map(|c| match c {
                None => Ok(None),
                Some(o) => match remap[*o] {
                    Some(n) => Ok(Some(n)),
                    None => err(format!(
                        "Error converting data to categorical: observation with value {:?} \
                         does not match any of the expected levels",
                        old_labels[*o]
                    )),
                },
            })
            .collect::<Result<_>>()?;
        Ok(Value::Categorical {
            codes: new_codes,
            levels: lits.iter().map(Lit::label).collect(),
            level_nums: new_nums,
            contrast,
            bare: None,
        })
    }

    fn into_numeric(self, what: &str) -> Result<(Vec<f64>, bool)> {
        match self {
            Value::Numeric { data, int, .. } => Ok((data, int)),
            Value::Categorical { .. } => err(format!(
                "{what} needs numeric data but got a categorical column"
            )),
        }
    }
}

fn zip_with<T: Copy>(a: Vec<T>, b: Vec<T>, f: impl Fn(T, T) -> T) -> Result<Vec<T>> {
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

/// An integer literal, possibly negated, as an exact `i64` (`-i64::MIN`'s digits
/// do not fit, so the sign is applied before the conversion).
fn int_literal(e: &Expr) -> Result<Lit> {
    let (negate, number) = match e {
        Expr::Neg(inner) => (true, &**inner),
        other => (false, other),
    };
    let Expr::Number { exact: Some(v), .. } = number else {
        return err("integer literal is too large");
    };
    let v = if negate { -*v } else { *v };
    i64::try_from(v)
        .map(Lit::Int)
        .map_err(|_| Error::Formula(format!("integer literal {v} does not fit in 64 bits")))
}

/// Python literal in a call argument: numbers, strings, `True`, `False`, `None`.
fn literal(e: &Expr) -> Result<Lit> {
    match e {
        Expr::Number {
            value,
            is_int: false,
            ..
        } => Ok(Lit::Float(*value)),
        Expr::Number { .. } => int_literal(e),
        Expr::Str(s) => Ok(Lit::Str(s.clone())),
        Expr::Pos(e) => literal(e),
        Expr::Neg(inner) => match &**inner {
            // `-9223372036854775808` is an `i64` although its digits are not.
            Expr::Number { is_int: true, .. } => int_literal(e),
            _ => match literal(inner)? {
                Lit::Int(i) => Ok(Lit::Int(-i)),
                Lit::Float(v) => Ok(Lit::Float(-v)),
                _ => err("unary '-' needs a number"),
            },
        },
        Expr::Name(n) if n == "True" => Ok(Lit::Bool(true)),
        Expr::Name(n) if n == "False" => Ok(Lit::Bool(false)),
        Expr::Name(n) if n == "None" => Ok(Lit::None),
        _ => err("expected a literal (number, string, True, False or None)"),
    }
}

fn literal_list(e: &Expr) -> Result<Vec<Lit>> {
    match e {
        Expr::List(items) => items.iter().map(literal).collect(),
        _ => err("expected a list of literals such as ['a', 'b']"),
    }
}

/// Bind call arguments to parameter names, like Python: positional first, then
/// keywords. Returns one slot per parameter.
fn bind<'e>(
    func: &str,
    args: &'e [Expr],
    kwargs: &'e [(String, Expr)],
    params: &[&str],
) -> Result<Vec<Option<&'e Expr>>> {
    if args.len() > params.len() {
        return err(format!(
            "{func}() takes at most {} arguments ({} given)",
            params.len(),
            args.len()
        ));
    }
    let mut slots: Vec<Option<&Expr>> = vec![None; params.len()];
    for (slot, a) in slots.iter_mut().zip(args) {
        *slot = Some(a);
    }
    for (k, v) in kwargs {
        let Some(i) = params.iter().position(|p| p == k) else {
            return err(format!("{func}() got an unexpected keyword argument {k:?}"));
        };
        if slots[i].is_some() {
            return err(format!("{func}() got multiple values for argument {k:?}"));
        }
        slots[i] = Some(v);
    }
    Ok(slots)
}

/// The contrast named by a `C()` argument: `Sum`, `Treatment('b')`, ...
fn contrast_from(e: &Expr) -> Result<Option<Contrast>> {
    let (name, args, kwargs): (&str, &[Expr], &[(String, Expr)]) = match e {
        Expr::Name(n) if n == "None" => return Ok(None),
        Expr::Name(n) => (n, &[], &[]),
        Expr::Call(n, a, k) => (n, a, k),
        _ => return err("unsupported contrast: use Treatment, Sum, Helmert, Poly or Diff"),
    };
    let short = name
        .strip_prefix("patsy.contrasts.")
        .or_else(|| name.strip_prefix("patsy."))
        .unwrap_or(name);
    let opt_lit = |slot: Option<&Expr>| -> Result<Option<Lit>> {
        slot.map(literal).transpose().map(|l| match l {
            Some(Lit::None) => None,
            other => other,
        })
    };
    Ok(Some(match short {
        "Treatment" => Contrast::Treatment(opt_lit(bind(short, args, kwargs, &["reference"])?[0])?),
        "Sum" => Contrast::Sum(opt_lit(bind(short, args, kwargs, &["omit"])?[0])?),
        "Helmert" | "Diff" => {
            bind(short, args, kwargs, &[])?;
            if short == "Helmert" {
                Contrast::Helmert
            } else {
                Contrast::Diff
            }
        }
        "Poly" => {
            let scores = match bind(short, args, kwargs, &["scores"])?[0] {
                None => None,
                Some(Expr::Name(n)) if n == "None" => None,
                Some(e) => Some(
                    literal_list(e)?
                        .iter()
                        .map(|l| {
                            l.number()
                                .ok_or_else(|| Error::Formula("Poly scores must be numbers".into()))
                        })
                        .collect::<Result<Vec<f64>>>()?,
                ),
            };
            Contrast::Poly(scores)
        }
        other => {
            return err(format!(
                "contrast {other:?} is not supported (supported: Treatment, Sum, Helmert, \
                 Poly, Diff)"
            ));
        }
    }))
}

/// What a stateful transform (`center`, `standardize`) learned from the data it was
/// fitted on, which patsy keeps in its `memorize_*` state and applies again to new data.
#[derive(Debug, Clone)]
pub(crate) enum Stateful {
    /// `patsy.state.Center`: the mean of the whole column.
    Center { mean: f64 },
    /// `patsy.state.Standardize`: the count, the mean and the sum of squared deviations
    /// of Welford's online update. The standard deviation is taken from them when the
    /// transform is applied, because it depends on the call's `ddof`.
    Standardize { n: f64, mean: f64, m2: f64 },
}

/// Two states are equal when their numbers are the same bit for bit, so that a state
/// learned from a column with a missing value (a `NaN` mean) equals itself and a design
/// equals its own copy.
impl PartialEq for Stateful {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Stateful::Center { mean: a }, Stateful::Center { mean: b }) => {
                a.to_bits() == b.to_bits()
            }
            (
                Stateful::Standardize { n, mean, m2 },
                Stateful::Standardize {
                    n: n2,
                    mean: mean2,
                    m2: m22,
                },
            ) => {
                n.to_bits() == n2.to_bits()
                    && mean.to_bits() == mean2.to_bits()
                    && m2.to_bits() == m22.to_bits()
            }
            _ => false,
        }
    }
}

/// The states of the stateful transforms of one factor, in the order the expression
/// evaluates them (an argument before the call that uses it).
///
/// The same expression is evaluated twice in the life of a design. While the design is
/// fitted, every `center(...)` and `standardize(...)` call learns its state from its
/// argument; when new rows are built from the fitted design, the call reads the state
/// that was learned.
pub(crate) enum Memo<'a> {
    /// Learn states and record them.
    Fit(Vec<Stateful>),
    /// Use the recorded states, and the position of the next one.
    Apply(&'a [Stateful], usize),
}

impl<'a> Memo<'a> {
    pub(crate) fn fit() -> Self {
        Memo::Fit(Vec::new())
    }

    pub(crate) fn apply(states: &'a [Stateful]) -> Self {
        Memo::Apply(states, 0)
    }

    /// The learned states of a fit.
    pub(crate) fn into_states(self) -> Vec<Stateful> {
        match self {
            Memo::Fit(states) => states,
            Memo::Apply(..) => Vec::new(),
        }
    }

    /// Fail unless an application used every recorded state.
    pub(crate) fn finish(&self) -> Result<()> {
        match self {
            Memo::Apply(states, used) if *used != states.len() => {
                err("internal error: a stateful transform was not evaluated")
            }
            _ => Ok(()),
        }
    }

    /// The state of the call being evaluated: learn it with `learn` in a fit, read the
    /// next recorded one when applying.
    fn state(&mut self, learn: impl FnOnce() -> Stateful) -> Result<Stateful> {
        match self {
            Memo::Fit(states) => {
                let s = learn();
                states.push(s.clone());
                Ok(s)
            }
            Memo::Apply(states, next) => {
                let s = states.get(*next).cloned();
                *next += 1;
                s.map_or_else(
                    || err("internal error: a stateful transform has no recorded state"),
                    Ok,
                )
            }
        }
    }
}

/// `patsy.builtins.center`: subtract the mean of the whole column.
///
/// Like patsy, the mean is taken over every row of the data, including rows that
/// are dropped later for a missing value elsewhere; a `NaN` in the column makes
/// every row `NaN`. Applied to new data, the mean is the one of the fitted data.
fn center(x: &[f64], memo: &mut Memo) -> Result<Vec<f64>> {
    let state = memo.state(|| Stateful::Center {
        mean: x.iter().sum::<f64>() / x.len() as f64,
    })?;
    let Stateful::Center { mean } = state else {
        return err("internal error: the recorded state is not that of center()");
    };
    Ok(x.iter().map(|v| v - mean).collect())
}

/// `patsy.builtins.standardize(x, center=True, rescale=True, ddof=0)`, with
/// patsy's online (Welford) update for the mean and sum of squares. Applied to new
/// data, the mean and the standard deviation are those of the fitted data.
fn standardize(
    x: &[f64],
    center: bool,
    rescale: bool,
    ddof: f64,
    memo: &mut Memo,
) -> Result<Vec<f64>> {
    let state = memo.state(|| {
        let (mut n, mut mean, mut m2) = (0.0f64, 0.0f64, 0.0f64);
        for &v in x {
            n += 1.0;
            let delta = v - mean;
            mean += delta / n;
            m2 += delta * (v - mean);
        }
        Stateful::Standardize { n, mean, m2 }
    })?;
    let Stateful::Standardize { n, mean, m2 } = state else {
        return err("internal error: the recorded state is not that of standardize()");
    };
    let sd = (m2 / (n - ddof)).sqrt();
    Ok(x.iter()
        .map(|&v| {
            let mut v = v;
            if center {
                v -= mean;
            }
            if rescale {
                v /= sd;
            }
            v
        })
        .collect())
}

fn flag(e: Option<&Expr>, default: bool, name: &str) -> Result<bool> {
    match e.map(literal).transpose()? {
        None => Ok(default),
        Some(Lit::Bool(b)) => Ok(b),
        Some(Lit::Int(i)) => Ok(i != 0),
        Some(_) => err(format!("{name} must be True or False")),
    }
}

/// A Python number that is not an array: a numeric literal or an expression made of
/// literals only. patsy evaluates it with Python's own arithmetic, which differs from
/// NumPy's on an `int64` array: an `int` has no fixed width and a division by zero
/// raises.
#[derive(Debug, Clone, Copy)]
enum Scalar {
    /// A Python `int`. Held in an `i128`: a result beyond 127 bits is an error here,
    /// where Python would carry on with a longer integer.
    Int(i128),
    Float(f64),
}

impl Scalar {
    fn as_f64(self) -> f64 {
        match self {
            // `as` rounds to nearest even, like Python's `float(int)`.
            Scalar::Int(v) => v as f64,
            Scalar::Float(v) => v,
        }
    }

    /// The scalar as a one-element value, which broadcasts against a column.
    fn into_value(self) -> Value {
        match self {
            Scalar::Int(v) => Value::Numeric {
                data: vec![v as f64],
                int: true,
                exact: i64::try_from(v).ok().map(|v| vec![v]),
            },
            Scalar::Float(v) => Value::numeric(vec![v]),
        }
    }
}

/// What an expression evaluates to: a Python number or a column.
enum Evaluated {
    Scalar(Scalar),
    Value(Value),
}

impl Evaluated {
    fn into_value(self) -> Value {
        match self {
            Evaluated::Scalar(s) => s.into_value(),
            Evaluated::Value(v) => v,
        }
    }
}

/// The message of the `OverflowError` NumPy raises for a Python `int` that does not
/// fit in an `int64` when it meets an `int64` array.
const INT_TOO_LARGE: &str = "Python int too large to convert to C long";

fn int_overflow<T>() -> Result<T> {
    err("Python integer arithmetic needs more than 127 bits, which is not supported")
}

/// Correctly rounded `a / b` for two Python integers (`int.__truediv__`), `b != 0`.
fn int_true_div(a: i128, b: i128) -> f64 {
    debug_assert!(b != 0, "the caller rejects a zero divisor");
    let neg = (a < 0) != (b < 0);
    let (a, b) = (a.unsigned_abs(), b.unsigned_abs());
    let value = if a < (1 << 53) && b < (1 << 53) {
        // Both operands are exact in an `f64`, so one division rounds once.
        a as f64 / b as f64
    } else {
        // Schoolbook binary division: the integer quotient, then fraction bits
        // until at least 54 significant bits are known, then one rounding.
        let (mut q, mut r) = (0u128, 0u128);
        for i in (0..128 - a.leading_zeros()).rev() {
            r = (r << 1) | ((a >> i) & 1);
            q <<= 1;
            if r >= b {
                r -= b;
                q |= 1;
            }
        }
        let mut exp = 0i32;
        while q.leading_zeros() > 128 - 64 && exp > -1100 {
            r <<= 1;
            q <<= 1;
            if r >= b {
                r -= b;
                q |= 1;
            }
            exp -= 1;
        }
        let sticky = r != 0;
        let bits = 128 - q.leading_zeros() as i32;
        let (mut m, mut e) = (q, exp);
        if bits > 53 {
            let drop = (bits - 53) as u32;
            let low = q & ((1u128 << drop) - 1);
            let half = 1u128 << (drop - 1);
            m = q >> drop;
            e += drop as i32;
            if low > half || (low == half && (sticky || m & 1 == 1)) {
                m += 1;
            }
        }
        // `m` has at most 54 bits and is exact in an `f64`; scaling by 2^e is exact.
        m as f64 * 2f64.powi(e)
    };
    if neg { -value } else { value }
}

/// Python's `a ** b` for two `int`s: an exact `int` for a non-negative exponent, a
/// `float` for a negative one, `ZeroDivisionError` for `0 ** -n`.
fn int_pow(a: i128, b: i128) -> Result<Scalar> {
    if b < 0 {
        if a == 0 {
            return err("0.0 cannot be raised to a negative power");
        }
        return Ok(Scalar::Float((a as f64).powf(b as f64)));
    }
    match a {
        0 | 1 => return Ok(Scalar::Int(if b == 0 { 1 } else { a })),
        -1 => return Ok(Scalar::Int(if b % 2 == 0 { 1 } else { -1 })),
        _ => {}
    }
    u32::try_from(b)
        .ok()
        .and_then(|b| a.checked_pow(b))
        .map_or_else(int_overflow, |v| Ok(Scalar::Int(v)))
}

/// Python's `float ** float`, where the cases that raise or turn complex are errors.
fn float_pow(a: f64, b: f64) -> Result<Scalar> {
    if a == 0.0 && b < 0.0 {
        return err("0.0 cannot be raised to a negative power");
    }
    if a < 0.0 && b.is_finite() && b.fract() != 0.0 {
        return err(
            "a negative number to a fractional power is complex, which a formula cannot use",
        );
    }
    let v = a.powf(b);
    if v.is_infinite() && a.is_finite() && b.is_finite() {
        return err("Numerical result out of range");
    }
    Ok(Scalar::Float(v))
}

/// Arithmetic between two Python numbers.
fn scalar_op(op: BinOp, a: Scalar, b: Scalar) -> Result<Scalar> {
    if let (Scalar::Int(x), Scalar::Int(y)) = (a, b) {
        return match op {
            BinOp::Add => x
                .checked_add(y)
                .map_or_else(int_overflow, |v| Ok(Scalar::Int(v))),
            BinOp::Sub => x
                .checked_sub(y)
                .map_or_else(int_overflow, |v| Ok(Scalar::Int(v))),
            BinOp::Mul => x
                .checked_mul(y)
                .map_or_else(int_overflow, |v| Ok(Scalar::Int(v))),
            BinOp::Div if y == 0 => err("division by zero"),
            BinOp::Div => Ok(Scalar::Float(int_true_div(x, y))),
            BinOp::Pow => int_pow(x, y),
        };
    }
    let (x, y) = (a.as_f64(), b.as_f64());
    match op {
        BinOp::Add => Ok(Scalar::Float(x + y)),
        BinOp::Sub => Ok(Scalar::Float(x - y)),
        BinOp::Mul => Ok(Scalar::Float(x * y)),
        BinOp::Div if y == 0.0 => err("float division by zero"),
        BinOp::Div => Ok(Scalar::Float(x / y)),
        BinOp::Pow => float_pow(x, y),
    }
}

/// `base ** exp` on `int64` with wrapping, like NumPy's integer power loop.
fn wrapping_pow(mut base: i64, mut exp: u64) -> i64 {
    let mut acc = 1i64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.wrapping_mul(base);
        }
        exp >>= 1;
        if exp > 0 {
            base = base.wrapping_mul(base);
        }
    }
    acc
}

/// One side of an arithmetic operator, sorted by how NumPy types it.
enum Operand {
    /// An `int64` array, or a Python `int` that is converted to `int64` when it meets one.
    Ints(Vec<i64>),
    /// A Python `int` beyond `int64`; it still converts to `float64`.
    BigInt(i128),
    Floats(Vec<f64>),
}

fn operand(e: Evaluated) -> Result<Operand> {
    Ok(match e {
        Evaluated::Scalar(Scalar::Int(v)) => match i64::try_from(v) {
            Ok(v) => Operand::Ints(vec![v]),
            Err(_) => Operand::BigInt(v),
        },
        Evaluated::Scalar(Scalar::Float(v)) => Operand::Floats(vec![v]),
        Evaluated::Value(Value::Numeric {
            exact: Some(ints), ..
        }) => Operand::Ints(ints),
        Evaluated::Value(v) => Operand::Floats(v.into_numeric("arithmetic")?.0),
    })
}

fn floats(o: Operand) -> Vec<f64> {
    match o {
        Operand::Ints(v) => v.into_iter().map(|v| v as f64).collect(),
        Operand::BigInt(v) => vec![v as f64],
        Operand::Floats(v) => v,
    }
}

/// `a op b` where at least one side is a column.
///
/// NumPy's rules, as patsy sees them: two integer operands (`int64` arrays, or a
/// Python `int` that fits `int64`) give an `int64` result that wraps on overflow, and an
/// exponent below zero is an error. A Python `int` beyond `int64` raises
/// `OverflowError` against an `int64` array, except in a division. Everything else
/// is `float64`.
fn array_op(op: BinOp, a: Evaluated, b: Evaluated) -> Result<Value> {
    let (a, b) = (operand(a)?, operand(b)?);
    let one_big = matches!(
        (&a, &b),
        (Operand::BigInt(_), Operand::Ints(_)) | (Operand::Ints(_), Operand::BigInt(_))
    );
    if one_big && op != BinOp::Div {
        return err(INT_TOO_LARGE);
    }
    match (op, a, b) {
        (BinOp::Div, a, b) => Ok(Value::numeric(zip_with(floats(a), floats(b), |x, y| {
            x / y
        })?)),
        (op, Operand::Ints(x), Operand::Ints(y)) => {
            let ints = match op {
                BinOp::Add => zip_with(x, y, i64::wrapping_add)?,
                BinOp::Sub => zip_with(x, y, i64::wrapping_sub)?,
                BinOp::Mul => zip_with(x, y, i64::wrapping_mul)?,
                _ => {
                    if y.iter().any(|&e| e < 0) {
                        return err("Integers to negative integer powers are not allowed.");
                    }
                    zip_with(x, y, |b, e| wrapping_pow(b, e.unsigned_abs()))?
                }
            };
            Ok(Value::Numeric {
                // The float copy is what a numeric regressor sees: the integer that
                // the wrapped arithmetic produced.
                data: ints.iter().map(|&v| v as f64).collect(),
                int: true,
                exact: Some(ints),
            })
        }
        (op, a, b) => {
            let f: fn(f64, f64) -> f64 = match op {
                BinOp::Add => |a, b| a + b,
                BinOp::Sub => |a, b| a - b,
                BinOp::Mul => |a, b| a * b,
                _ => f64::powf,
            };
            Ok(Value::numeric(zip_with(floats(a), floats(b), f)?))
        }
    }
}

impl Expr {
    /// Evaluate against `data`. A numeric literal has length 1 until it meets a column.
    pub(crate) fn eval<D: DataSource + ?Sized>(&self, data: &D, memo: &mut Memo) -> Result<Value> {
        self.eval_scalar_or_value(data, memo)
            .map(Evaluated::into_value)
    }

    fn eval_scalar_or_value<D: DataSource + ?Sized>(
        &self,
        data: &D,
        memo: &mut Memo,
    ) -> Result<Evaluated> {
        match self {
            Expr::Number {
                value,
                is_int: true,
                exact,
            } => match exact {
                Some(v) => Ok(Evaluated::Scalar(Scalar::Int(*v))),
                None => err(format!(
                    "the integer literal {value:e} needs more than 127 bits, which is not supported"
                )),
            },
            Expr::Number { value, .. } => Ok(Evaluated::Scalar(Scalar::Float(*value))),
            Expr::Name(name) => match data.column(name)? {
                Some(col) => Value::from_column(&col).map(Evaluated::Value),
                None => err(format!("name {name:?} is not defined in the data")),
            },
            Expr::Str(_) | Expr::List(_) => {
                err("a string or list cannot be used as a factor on its own")
            }
            Expr::Pos(e) => e.eval_scalar_or_value(data, memo),
            Expr::Neg(e) => match e.eval_scalar_or_value(data, memo)? {
                Evaluated::Scalar(Scalar::Int(v)) => match v.checked_neg() {
                    Some(v) => Ok(Evaluated::Scalar(Scalar::Int(v))),
                    None => int_overflow(),
                },
                Evaluated::Scalar(Scalar::Float(v)) => Ok(Evaluated::Scalar(Scalar::Float(-v))),
                Evaluated::Value(Value::Numeric {
                    exact: Some(ints), ..
                }) => {
                    // `-i64::MIN` wraps, as in numpy, and the float copy follows.
                    let ints: Vec<i64> = ints.iter().map(|x| x.wrapping_neg()).collect();
                    Ok(Evaluated::Value(Value::Numeric {
                        data: ints.iter().map(|&v| v as f64).collect(),
                        int: true,
                        exact: Some(ints),
                    }))
                }
                Evaluated::Value(value) => {
                    let (v, int) = value.into_numeric("unary '-'")?;
                    Ok(Evaluated::Value(Value::Numeric {
                        data: v.iter().map(|x| -x).collect(),
                        int,
                        exact: None,
                    }))
                }
            },
            Expr::Bin(op, a, b) => {
                let va = a.eval_scalar_or_value(data, memo)?;
                let vb = b.eval_scalar_or_value(data, memo)?;
                match (va, vb) {
                    (Evaluated::Scalar(x), Evaluated::Scalar(y)) => {
                        scalar_op(*op, x, y).map(Evaluated::Scalar)
                    }
                    (va, vb) => array_op(*op, va, vb).map(Evaluated::Value),
                }
            }
            Expr::Call(func, args, kwargs) => eval_call(func, args, kwargs, data, memo),
        }
    }
}

fn eval_call<D: DataSource + ?Sized>(
    func: &str,
    args: &[Expr],
    kwargs: &[(String, Expr)],
    data: &D,
    memo: &mut Memo,
) -> Result<Evaluated> {
    let value = |v: Result<Value>| v.map(Evaluated::Value);
    match func {
        "C" => {
            let slots = bind(func, args, kwargs, &["data", "contrast", "levels"])?;
            let Some(inner) = slots[0] else {
                return err("C() needs the data to make categorical");
            };
            let contrast = slots[1].map(contrast_from).transpose()?.flatten();
            let levels = match slots[2] {
                None => None,
                Some(Expr::Name(n)) if n == "None" => None,
                Some(e) => Some(literal_list(e)?),
            };
            value(inner.eval(data, memo)?.into_categorical(contrast, levels))
        }
        "Q" => {
            let slots = bind(func, args, kwargs, &["name"])?;
            let Some(Expr::Str(name)) = slots[0] else {
                return err("Q() takes the name of a variable as a string");
            };
            match data.column(name)? {
                Some(col) => value(Value::from_column(&col)),
                None => err(format!("no data named {name:?} found")),
            }
        }
        "center" => {
            let slots = bind(func, args, kwargs, &["x"])?;
            let Some(x) = slots[0] else {
                return err("center() needs data");
            };
            let (x, _) = x.eval(data, memo)?.into_numeric("center()")?;
            Ok(Evaluated::Value(Value::numeric(center(&x, memo)?)))
        }
        "standardize" | "scale" => {
            let slots = bind(func, args, kwargs, &["x", "center", "rescale", "ddof"])?;
            let Some(x) = slots[0] else {
                return err(format!("{func}() needs data"));
            };
            let (x, _) = x.eval(data, memo)?.into_numeric(func)?;
            let ddof = match slots[3].map(literal).transpose()? {
                None => 0.0,
                Some(l) => l
                    .number()
                    .ok_or_else(|| Error::Formula("ddof must be a number".into()))?,
            };
            Ok(Evaluated::Value(Value::numeric(standardize(
                &x,
                flag(slots[1], true, "center")?,
                flag(slots[2], true, "rescale")?,
                ddof,
                memo,
            )?)))
        }
        "np.log" | "np.exp" | "np.sqrt" | "I" => {
            if !kwargs.is_empty() {
                return err(format!("{func}() takes no keyword arguments here"));
            }
            let [arg] = args else {
                return err(format!(
                    "{func}() takes exactly one argument here (got {})",
                    args.len()
                ));
            };
            if func == "I" {
                // `I(x)` hands back what it is given, a Python number included.
                return arg.eval_scalar_or_value(data, memo);
            }
            let v = arg.eval(data, memo)?;
            let math = |name: &str, f: fn(f64) -> f64, v: Value| -> Result<Value> {
                let (d, _) = v.into_numeric(name)?;
                Ok(Value::numeric(d.into_iter().map(f).collect()))
            };
            value(match func {
                "np.log" => math("np.log", f64::ln, v),
                "np.exp" => math("np.exp", f64::exp, v),
                _ => math("np.sqrt", f64::sqrt, v),
            })
        }
        other => err(format!(
            "function {other:?} is not supported (supported: np.log, np.exp, np.sqrt, I, C, Q, \
             center, standardize, scale)"
        )),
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

    /// `int / int` is correctly rounded, whatever the size (Python 3.11's `a / b`, as
    /// hexadecimal floats).
    #[test]
    fn int_true_division_is_correctly_rounded() {
        fn hex(s: &str) -> f64 {
            let (neg, s) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
            let (m, e) = s.strip_prefix("0x").unwrap().split_once('p').unwrap();
            let (int, frac) = m.split_once('.').unwrap();
            let mut v = u64::from_str_radix(int, 16).unwrap() as f64;
            let mut scale = 1.0 / 16.0;
            for c in frac.chars() {
                v += f64::from(c.to_digit(16).unwrap()) * scale;
                scale /= 16.0;
            }
            let v = v * 2f64.powi(e.parse().unwrap());
            if neg { -v } else { v }
        }
        let table: [(i128, i128, &str); 17] = [
            (1000000000000000000000000000000, 3, "0x1.0d43b7bc05df1p+98"),
            (300000000000000000000, 7, "0x1.2961942e4c15bp+65"),
            (
                1267650600228229401496703205376,
                12157665459056928801,
                "0x1.846d550e37b50p+36",
            ),
            (-1000000000000000000000, 7, "-0x1.efa2a1a27eceep+66"),
            (1000000000000000000000, -7, "-0x1.efa2a1a27eceep+66"),
            (9007199254740993, 3, "0x1.5555555555556p+51"),
            (18014398509481985, 2, "0x1.0000000000000p+53"),
            (36028797018963971, 4, "0x1.0000000000000p+53"),
            (
                170141183460469231731687303715884105727,
                3,
                "0x1.5555555555555p+125",
            ),
            (
                1,
                1329227995784915872903807060280344577,
                "0x1.0000000000000p-120",
            ),
            (
                1329227995784915872903807060280344577,
                1267650600228229401496703205379,
                "0x1.0000000000000p+20",
            ),
            (
                -1,
                85070591730234615865843651857942052864,
                "-0x1.0000000000000p-126",
            ),
            (9007199254740993, 9007199254740992, "0x1.0000000000000p+0"),
            (
                123456789012345678901234567890,
                98765432109876543210,
                "0x1.2a05f1d270000p+30",
            ),
            (7, 3, "0x1.2aaaaaaaaaaabp+1"),
            (0, -5, "-0x0.0p+0"),
            (
                18446744073709551616,
                18446744073709551617,
                "0x1.0000000000000p+0",
            ),
        ];
        for (a, b, want) in table {
            assert_eq!(
                int_true_div(a, b).to_bits(),
                hex(want).to_bits(),
                "{a} / {b}"
            );
        }
    }

    #[test]
    fn python_int_arithmetic_is_exact_and_bounded() {
        let int = |v| Scalar::Int(v);
        let Ok(Scalar::Int(v)) = scalar_op(BinOp::Mul, int(4_000_000_000), int(4_000_000_000))
        else {
            panic!("an int product");
        };
        assert_eq!(v, 16_000_000_000_000_000_000);
        let Ok(Scalar::Int(v)) = scalar_op(BinOp::Pow, int(-2), int(101)) else {
            panic!("an int power");
        };
        assert_eq!(v, -(1i128 << 101));
        // Beyond 127 bits is an error, never a wrapped or rounded value.
        assert!(scalar_op(BinOp::Pow, int(2), int(127)).is_err());
        assert!(scalar_op(BinOp::Mul, int(1 << 100), int(1 << 100)).is_err());
        assert!(scalar_op(BinOp::Pow, int(3), int(1 << 40)).is_err());
        // Python raises where NumPy would give inf.
        assert!(scalar_op(BinOp::Div, int(1), int(0)).is_err());
        assert!(scalar_op(BinOp::Div, Scalar::Float(1.5), int(0)).is_err());
        assert!(scalar_op(BinOp::Pow, int(0), int(-1)).is_err());
        assert!(scalar_op(BinOp::Pow, Scalar::Float(0.0), int(-1)).is_err());
        // A negative power of an int is a float.
        assert!(matches!(
            scalar_op(BinOp::Pow, int(2), int(-1)),
            Ok(Scalar::Float(h)) if h == 0.5
        ));
    }

    #[test]
    fn int64_power_wraps_like_numpy() {
        assert_eq!(wrapping_pow(2, 64), 0);
        assert_eq!(wrapping_pow(-2, 63), i64::MIN);
        assert_eq!(wrapping_pow(3, 70), 3i64.wrapping_pow(35).wrapping_pow(2));
        assert_eq!(wrapping_pow(7, 0), 1);
        assert_eq!(wrapping_pow(0, 0), 1);
        assert_eq!(wrapping_pow(-1, u64::MAX), -1);
    }
}
