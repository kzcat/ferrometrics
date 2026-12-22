//! The Python-flavoured expressions inside a formula: `x`, `np.log(x + 1)`, `C(g)`.
//!
//! patsy hands every operand of a formula to Python's `eval`. Here a small
//! subset is evaluated directly: column names, numbers, `+ - * / **`,
//! parentheses, `np.log`, `np.exp`, `np.sqrt`, `I(...)`, `C(...)` with contrasts and
//! levels, the stateful transforms `center`, `standardize` and `scale`, and `Q(...)`.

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
        /// `None` for a float token or an integer of more than 38 digits.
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
            } => (codes, levels, level_nums, contrast),
        };
        let contrast = contrast.unwrap_or(old_contrast);
        let Some(lits) = levels else {
            return Ok(Value::Categorical {
                codes,
                levels: old_labels,
                level_nums: old_nums,
                contrast,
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
        return err("integer literal is too large (more than 38 digits)");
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

/// `patsy.builtins.center`: subtract the mean of the whole column.
///
/// Like patsy, the mean is taken over every row of the data, including rows that
/// are dropped later for a missing value elsewhere; a `NaN` in the column makes
/// every row `NaN`.
fn center(x: &[f64]) -> Vec<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    x.iter().map(|v| v - mean).collect()
}

/// `patsy.builtins.standardize(x, center=True, rescale=True, ddof=0)`, with
/// patsy's online (Welford) update for the mean and sum of squares.
fn standardize(x: &[f64], center: bool, rescale: bool, ddof: f64) -> Vec<f64> {
    let (mut n, mut mean, mut m2) = (0.0f64, 0.0f64, 0.0f64);
    for &v in x {
        n += 1.0;
        let delta = v - mean;
        mean += delta / n;
        m2 += delta * (v - mean);
    }
    let sd = (m2 / (n - ddof)).sqrt();
    x.iter()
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
        .collect()
}

fn flag(e: Option<&Expr>, default: bool, name: &str) -> Result<bool> {
    match e.map(literal).transpose()? {
        None => Ok(default),
        Some(Lit::Bool(b)) => Ok(b),
        Some(Lit::Int(i)) => Ok(i != 0),
        Some(_) => err(format!("{name} must be True or False")),
    }
}

impl Expr {
    /// Evaluate against `data`. Scalars (from numeric literals) have length 1
    /// until they meet a column.
    pub(crate) fn eval<D: DataSource + ?Sized>(&self, data: &D) -> Result<Value> {
        match self {
            Expr::Number {
                value,
                is_int,
                exact,
            } => Ok(Value::Numeric {
                data: vec![*value],
                int: *is_int,
                exact: exact.and_then(|v| i64::try_from(v).ok()).map(|v| vec![v]),
            }),
            Expr::Name(name) => match data.column(name)? {
                Some(col) => Value::from_column(&col),
                None => err(format!("name {name:?} is not defined in the data")),
            },
            Expr::Str(_) | Expr::List(_) => {
                err("a string or list cannot be used as a factor on its own")
            }
            Expr::Pos(e) => e.eval(data),
            Expr::Neg(e) => {
                let value = e.eval(data)?;
                // Integer data stays exact; `-i64::MIN` wraps, as in numpy.
                let exact = match &value {
                    Value::Numeric { exact, .. } => exact
                        .as_ref()
                        .map(|v| v.iter().map(|x| x.wrapping_neg()).collect()),
                    Value::Categorical { .. } => None,
                };
                let (v, int) = value.into_numeric("unary '-'")?;
                Ok(Value::Numeric {
                    data: v.iter().map(|x| -x).collect(),
                    int,
                    exact,
                })
            }
            Expr::Bin(op, a, b) => {
                let (va, vb) = (a.eval(data)?, b.eval(data)?);
                // Integer arithmetic stays integer, as in numpy: `+ - *` on two
                // integer operands wrap around on overflow.
                let exact = match (op, &va, &vb) {
                    (
                        BinOp::Add | BinOp::Sub | BinOp::Mul,
                        Value::Numeric { exact: Some(x), .. },
                        Value::Numeric { exact: Some(y), .. },
                    ) => {
                        let f: fn(i64, i64) -> i64 = match op {
                            BinOp::Add => i64::wrapping_add,
                            BinOp::Sub => i64::wrapping_sub,
                            _ => i64::wrapping_mul,
                        };
                        Some(zip_with(x.clone(), y.clone(), f)?)
                    }
                    _ => None,
                };
                let (x, _) = va.into_numeric("arithmetic")?;
                let (y, _) = vb.into_numeric("arithmetic")?;
                let f: fn(f64, f64) -> f64 = match op {
                    BinOp::Add => |a, b| a + b,
                    BinOp::Sub => |a, b| a - b,
                    BinOp::Mul => |a, b| a * b,
                    BinOp::Div => |a, b| a / b,
                    BinOp::Pow => f64::powf,
                };
                Ok(match exact {
                    // The float copy is what a numeric regressor sees.
                    Some(ints) => Value::Numeric {
                        data: ints.iter().map(|&v| v as f64).collect(),
                        int: true,
                        exact: Some(ints),
                    },
                    None => Value::numeric(zip_with(x, y, f)?),
                })
            }
            Expr::Call(func, args, kwargs) => eval_call(func, args, kwargs, data),
        }
    }
}

fn eval_call<D: DataSource + ?Sized>(
    func: &str,
    args: &[Expr],
    kwargs: &[(String, Expr)],
    data: &D,
) -> Result<Value> {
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
            inner.eval(data)?.into_categorical(contrast, levels)
        }
        "Q" => {
            let slots = bind(func, args, kwargs, &["name"])?;
            let Some(Expr::Str(name)) = slots[0] else {
                return err("Q() takes the name of a variable as a string");
            };
            match data.column(name)? {
                Some(col) => Value::from_column(&col),
                None => err(format!("no data named {name:?} found")),
            }
        }
        "center" => {
            let slots = bind(func, args, kwargs, &["x"])?;
            let Some(x) = slots[0] else {
                return err("center() needs data");
            };
            let (x, _) = x.eval(data)?.into_numeric("center()")?;
            Ok(Value::numeric(center(&x)))
        }
        "standardize" | "scale" => {
            let slots = bind(func, args, kwargs, &["x", "center", "rescale", "ddof"])?;
            let Some(x) = slots[0] else {
                return err(format!("{func}() needs data"));
            };
            let (x, _) = x.eval(data)?.into_numeric(func)?;
            let ddof = match slots[3].map(literal).transpose()? {
                None => 0.0,
                Some(l) => l
                    .number()
                    .ok_or_else(|| Error::Formula("ddof must be a number".into()))?,
            };
            Ok(Value::numeric(standardize(
                &x,
                flag(slots[1], true, "center")?,
                flag(slots[2], true, "rescale")?,
                ddof,
            )))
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
            let v = arg.eval(data)?;
            let math = |name: &str, f: fn(f64) -> f64, v: Value| -> Result<Value> {
                let (d, _) = v.into_numeric(name)?;
                Ok(Value::numeric(d.into_iter().map(f).collect()))
            };
            match func {
                "np.log" => math("np.log", f64::ln, v),
                "np.exp" => math("np.exp", f64::exp, v),
                "np.sqrt" => math("np.sqrt", f64::sqrt, v),
                _ => Ok(v),
            }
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
}
