//! Linear constraints from strings, dictionaries and matrices: a port of
//! `patsy.DesignInfo.linear_constraint` (patsy 1.0.3, `patsy/constraint.py` and
//! `patsy/infix_parser.py`), which statsmodels 0.14.6 calls in `t_test`, `f_test` and
//! `wald_test` to turn their `r_matrix` argument into `(R, q)`.
//!
//! The tokenizer, the precedence rules, the evaluation and the errors follow patsy, including
//! its corners: a parameter name is matched as a whole (so names such as `C(g)[T.b]` or
//! `x1 + x2` work), the longest name that matches wins, and operators, parentheses and
//! whitespace are tried before the names.

use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};

/// A linear constraint in matrix form, `coefs * params = constants` (patsy's
/// `LinearConstraint`: `coefs` is `A`, `constants` is `b`).
///
/// Values are what patsy computes, so they can be NaN or infinite (`"x1 / 0 = 1"`); the tests
/// that take a constraint reject those.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LinearConstraint {
    /// The names of the parameters the columns of `coefs` refer to.
    pub variable_names: Vec<String>,
    /// `R`: one row per constraint, one column per parameter.
    pub coefs: DMatrix<f64>,
    /// `q`: the right-hand side of each constraint.
    pub constants: DVector<f64>,
}

/// A key of a dictionary constraint: a parameter name or the position of a parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConstraintKey {
    /// A name from the list of parameter names.
    Name(String),
    /// The position of a parameter. As with a Python `int` index, a negative position counts
    /// from the end.
    Index(isize),
}

impl From<&str> for ConstraintKey {
    fn from(name: &str) -> Self {
        ConstraintKey::Name(name.to_string())
    }
}

impl From<String> for ConstraintKey {
    fn from(name: String) -> Self {
        ConstraintKey::Name(name)
    }
}

impl From<usize> for ConstraintKey {
    fn from(index: usize) -> Self {
        ConstraintKey::Index(index.try_into().unwrap_or(isize::MAX))
    }
}

/// What `DesignInfo.linear_constraint` accepts as `r_matrix` (the forms of statsmodels'
/// `t_test`, `f_test` and `wald_test`).
///
/// Build one with `.into()` from a `&str` (one string, several constraints separated by
/// commas), a `Vec<&str>` or `Vec<String>` (a list of strings, ANDed), a list of
/// `(name, value)` pairs, a `DMatrix` (`R`, with `q = 0`), or a `(DMatrix, DVector)` or
/// `(DMatrix, f64)` pair (`R` and `q`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Constraint {
    /// A string such as `"x1 = x2, x3 = 0"`, `"(x1 = x2), (x3 = 0)"` or `"x1 + x2 = 2 * x3"`.
    Str(String),
    /// A list of strings, each a constraint string, ANDed together.
    Strs(Vec<String>),
    /// A dictionary `{key: value}`, the constraints `params[key] = value` in the order given.
    Dict(Vec<(ConstraintKey, f64)>),
    /// A restriction matrix `R`, with `q = 0`.
    Matrix(DMatrix<f64>),
    /// A tuple `(R, q)`. patsy accepts a scalar `q` for one restriction: `(r, 2.0).into()`.
    Tuple(DMatrix<f64>, DVector<f64>),
}

impl From<&str> for Constraint {
    fn from(s: &str) -> Self {
        Constraint::Str(s.to_string())
    }
}

impl From<String> for Constraint {
    fn from(s: String) -> Self {
        Constraint::Str(s)
    }
}

impl From<&String> for Constraint {
    fn from(s: &String) -> Self {
        Constraint::Str(s.clone())
    }
}

impl From<Vec<&str>> for Constraint {
    fn from(v: Vec<&str>) -> Self {
        Constraint::Strs(v.into_iter().map(str::to_string).collect())
    }
}

impl From<&[&str]> for Constraint {
    fn from(v: &[&str]) -> Self {
        Constraint::Strs(v.iter().map(|s| s.to_string()).collect())
    }
}

impl From<Vec<String>> for Constraint {
    fn from(v: Vec<String>) -> Self {
        Constraint::Strs(v)
    }
}

impl From<Vec<(ConstraintKey, f64)>> for Constraint {
    fn from(v: Vec<(ConstraintKey, f64)>) -> Self {
        Constraint::Dict(v)
    }
}

impl From<Vec<(&str, f64)>> for Constraint {
    fn from(v: Vec<(&str, f64)>) -> Self {
        Constraint::Dict(v.into_iter().map(|(k, x)| (k.into(), x)).collect())
    }
}

impl From<&[(&str, f64)]> for Constraint {
    fn from(v: &[(&str, f64)]) -> Self {
        Constraint::Dict(v.iter().map(|(k, x)| ((*k).into(), *x)).collect())
    }
}

impl From<DMatrix<f64>> for Constraint {
    fn from(r: DMatrix<f64>) -> Self {
        Constraint::Matrix(r)
    }
}

impl From<&DMatrix<f64>> for Constraint {
    fn from(r: &DMatrix<f64>) -> Self {
        Constraint::Matrix(r.clone())
    }
}

impl From<(DMatrix<f64>, DVector<f64>)> for Constraint {
    fn from((r, q): (DMatrix<f64>, DVector<f64>)) -> Self {
        Constraint::Tuple(r, q)
    }
}

impl From<(DMatrix<f64>, f64)> for Constraint {
    fn from((r, q): (DMatrix<f64>, f64)) -> Self {
        Constraint::Tuple(r, DVector::from_element(1, q))
    }
}

/// Turn a constraint into the matrix form `(R, q)` for parameters called `variable_names`,
/// like `patsy.DesignInfo(variable_names).linear_constraint(constraint)`.
///
/// The string language has the operators `+ - * /`, parentheses, numbers (`2`, `.5`, `1e-3`)
/// and parameter names; `=` states an equality (`a = b = c` chains), `,` separates several
/// constraints, and an expression without `=` is set equal to zero. Multiplication and
/// division must leave the expression linear. Errors are those of patsy: the message and, for
/// a syntax error, the offending part of the string below it. Repeated parameter names are an
/// error too (patsy fails an assertion), and so is an expression nested more than 400 levels
/// deep (patsy fails with a `RecursionError` from about 497 levels on).
///
/// ```
/// use ferrometrics::stats::contrast::linear_constraint;
/// use nalgebra::DMatrix;
///
/// let names: Vec<String> = ["x1", "x2", "x3"].iter().map(|s| s.to_string()).collect();
/// // Python: DesignInfo(["x1", "x2", "x3"]).linear_constraint("x1 = x2, x3 = 10")
/// let lc = linear_constraint(&names, "x1 = x2, x3 = 10").unwrap();
/// assert_eq!(lc.coefs, DMatrix::from_row_slice(2, 3, &[1.0, -1.0, 0.0, 0.0, 0.0, 1.0]));
/// assert_eq!(lc.constants.as_slice(), &[0.0, 10.0]);
///
/// // Python: DesignInfo(["x1", "x2", "x3"]).linear_constraint({"x1": 0, 2: 10})
/// let by_dict = linear_constraint(&names, vec![("x1", 0.0), ("x3", 10.0)]).unwrap();
/// assert_eq!(by_dict.coefs[(1, 2)], 1.0);
///
/// // A product of two parameters is not linear.
/// assert!(linear_constraint(&names, "x1 * x2 = 1").is_err());
/// ```
pub fn linear_constraint(
    variable_names: &[String],
    constraint: impl Into<Constraint>,
) -> Result<LinearConstraint> {
    // patsy's `DesignInfo` fails an assertion on repeated names, so there is no such thing as
    // the first of two parameters with the same name.
    for (i, name) in variable_names.iter().enumerate() {
        if variable_names[..i].contains(name) {
            return Err(value_error(format!(
                "parameter names must be unique, {} appears twice (patsy's DesignInfo raises an \
                 AssertionError)",
                py_repr(name)
            )));
        }
    }
    match constraint.into() {
        Constraint::Str(s) => from_strings(variable_names, &[s]),
        Constraint::Strs(v) => {
            if v.is_empty() {
                // patsy falls through to the raw-array branch with an empty array.
                return Err(value_error("wrong shape for coefs"));
            }
            from_strings(variable_names, &v)
        }
        Constraint::Dict(items) => from_dict(variable_names, &items),
        Constraint::Matrix(r) => build(variable_names, r, None),
        Constraint::Tuple(r, q) => build(variable_names, r, Some(q)),
    }
}

fn value_error(msg: impl Into<String>) -> Error {
    Error::InvalidInput(msg.into())
}

/// `LinearConstraint.__init__`: the shape checks, in patsy's order.
fn build(
    names: &[String],
    coefs: DMatrix<f64>,
    constants: Option<DVector<f64>>,
) -> Result<LinearConstraint> {
    let constants = constants.unwrap_or_else(|| DVector::zeros(coefs.nrows()));
    if coefs.ncols() != names.len() {
        return Err(value_error("wrong shape for coefs"));
    }
    if coefs.nrows() == 0 {
        return Err(value_error(
            "must have at least one row in constraint matrix",
        ));
    }
    if coefs.nrows() != constants.len() {
        return Err(value_error("shape mismatch between coefs and constants"));
    }
    Ok(LinearConstraint {
        variable_names: names.to_vec(),
        coefs,
        constants,
    })
}

/// Python's `repr` of a `str`, as used in patsy's messages.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn from_dict(names: &[String], items: &[(ConstraintKey, f64)]) -> Result<LinearConstraint> {
    let k = names.len();
    let mut coefs = DMatrix::zeros(items.len(), k);
    let mut constants = DVector::zeros(items.len());
    let mut used: Vec<isize> = Vec::new();
    for (i, (key, value)) in items.iter().enumerate() {
        let idx: isize = match key {
            ConstraintKey::Name(name) => match names.iter().position(|n| n == name) {
                Some(p) => p as isize,
                None => {
                    return Err(value_error(format!(
                        "unrecognized variable name/index {}",
                        py_repr(name)
                    )));
                }
            },
            ConstraintKey::Index(p) => *p,
        };
        if used.contains(&idx) {
            // `variable_names[idx]` of Python, a negative index counting from the end.
            let pos = if idx < 0 { idx + k as isize } else { idx };
            let label = usize::try_from(pos)
                .ok()
                .and_then(|p| names.get(p))
                .map(|n| py_repr(n))
                .ok_or_else(|| value_error("list index out of range"))?;
            return Err(value_error(format!("duplicated constraint on {label}")));
        }
        used.push(idx);
        // `coefs[i, idx] = 1`: numpy wraps a negative index and rejects one out of range.
        let col = if idx < 0 { idx + k as isize } else { idx };
        let col = usize::try_from(col)
            .ok()
            .filter(|c| *c < k)
            .ok_or_else(|| {
                value_error(format!(
                    "index {idx} is out of bounds for axis 1 with size {k}"
                ))
            })?;
        coefs[(i, col)] = 1.0;
        constants[i] = *value;
    }
    build(names, coefs, Some(constants))
}

// ---------------------------------------------------------------------------------------
// Strings

fn from_strings(names: &[String], codes: &[String]) -> Result<LinearConstraint> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut consts: Vec<f64> = Vec::new();
    for code in codes {
        let ctx = Ctx {
            code: code.chars().collect(),
        };
        let tokens = ctx.tokenize(names)?;
        let tree = ctx.parse(&tokens)?;
        let eval = Eval {
            names,
            n: names.len(),
            ctx: &ctx,
        };
        let c = eval.constraint(&tree)?;
        rows.extend(c.rows);
        consts.extend(c.consts);
    }
    let k = names.len();
    let coefs = DMatrix::from_row_iterator(rows.len(), k, rows.into_iter().flatten());
    build(names, coefs, Some(DVector::from_vec(consts)))
}

/// The string being parsed, indexed by character like a Python `str`.
struct Ctx {
    code: Vec<char>,
}

type Span = (usize, usize);

fn combine(spans: impl IntoIterator<Item = Span>) -> Span {
    let mut out: Option<Span> = None;
    for (s, e) in spans {
        out = Some(match out {
            None => (s, e),
            Some((s0, e0)) => (s0.min(s), e0.max(e)),
        });
    }
    out.unwrap_or((0, 0))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok {
    LParen,
    RParen,
    Op(char),
    Number,
    Variable,
}

#[derive(Debug, Clone, Copy)]
struct Token {
    kind: Tok,
    span: Span,
}

fn is_digit(c: Option<&char>) -> bool {
    matches!(c, Some('0'..='9'))
}

impl Ctx {
    /// patsy's error text: the message, the string and the span below it, each indented by 4.
    fn err(&self, msg: &str, origin: Span) -> Error {
        let code: String = self.code.iter().collect();
        Error::InvalidInput(format!(
            "{msg}\n    {code}\n    {}{}",
            " ".repeat(origin.0),
            "^".repeat(origin.1.saturating_sub(origin.0))
        ))
    }

    fn text(&self, span: Span) -> String {
        self.code[span.0..span.1].iter().collect()
    }

    /// End of the number that starts at `i`: `[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?`. (A leading
    /// sign never reaches this: the operators are tried first.)
    fn number_end(&self, i: usize) -> Option<usize> {
        let c = &self.code;
        let digits = |mut j: usize| {
            while is_digit(c.get(j)) {
                j += 1;
            }
            j
        };
        let int_end = digits(i);
        let mut end = if int_end > i {
            // The regex backtracks off a trailing "." that no digit follows.
            if c.get(int_end) == Some(&'.') && is_digit(c.get(int_end + 1)) {
                digits(int_end + 1)
            } else {
                int_end
            }
        } else if c.get(i) == Some(&'.') && is_digit(c.get(i + 1)) {
            digits(i + 1)
        } else {
            return None;
        };
        if matches!(c.get(end), Some('e' | 'E')) {
            let mut j = end + 1;
            if matches!(c.get(j), Some('+' | '-')) {
                j += 1;
            }
            if is_digit(c.get(j)) {
                end = digits(j);
            }
        }
        Some(end)
    }

    /// `_tokenize_constraint`: a `re.Scanner` whose alternatives are tried in this order: `(`,
    /// `)`, an operator, a parameter name, a number, whitespace. The names are tried longest
    /// first. Whitespace is `[ \t\n\r\f\v]` only: the scanner compiles the patterns without the
    /// Unicode flag.
    fn tokenize(&self, names: &[String]) -> Result<Vec<Token>> {
        let mut sorted: Vec<Vec<char>> = names.iter().map(|n| n.chars().collect()).collect();
        // Python's `sorted(key=len, reverse=True)` is stable.
        sorted.sort_by_key(|n| std::cmp::Reverse(n.len()));
        // An empty name is an empty alternative: it matches without consuming, and the
        // scanner stops there.
        let empty_alternative = sorted.last().is_none_or(|n| n.is_empty());
        let c = &self.code;
        let mut tokens = Vec::new();
        let mut i = 0;
        while i < c.len() {
            let ch = c[i];
            let (kind, end) = if ch == '(' {
                (Some(Tok::LParen), i + 1)
            } else if ch == ')' {
                (Some(Tok::RParen), i + 1)
            } else if matches!(ch, ',' | '=' | '+' | '-' | '*' | '/') {
                (Some(Tok::Op(ch)), i + 1)
            } else if let Some(n) = sorted
                .iter()
                .find(|n| !n.is_empty() && c[i..].starts_with(n))
            {
                (Some(Tok::Variable), i + n.len())
            } else if empty_alternative {
                break;
            } else if let Some(end) = self.number_end(i) {
                (Some(Tok::Number), end)
            } else if matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0c' | '\x0b') {
                let mut j = i;
                while j < c.len() && matches!(c[j], ' ' | '\t' | '\n' | '\r' | '\x0c' | '\x0b') {
                    j += 1;
                }
                (None, j)
            } else {
                break;
            };
            if let Some(kind) = kind {
                tokens.push(Token {
                    kind,
                    span: (i, end),
                });
            }
            i = end;
        }
        if i < c.len() {
            return Err(self.err("unrecognized token in constraint", (i, i + 1)));
        }
        Ok(tokens)
    }
}

// --- The parser (patsy.infix_parser: Dijkstra's shunting yard) ---

#[derive(Debug)]
enum NodeKind {
    Variable,
    Number,
    Op(char),
}

#[derive(Debug)]
struct Node {
    kind: NodeKind,
    args: Vec<Node>,
    /// The span of the token that made the node (an operator or an atom).
    token: Span,
    /// The span of the node and its arguments, widened by parentheses around it.
    origin: Span,
    /// The height of the tree under the node, 1 for an atom.
    depth: usize,
}

/// The deepest expression tree that is evaluated: `x1 + x1 + ... + x1` with 400 terms. patsy
/// evaluates the tree recursively and fails with a Python `RecursionError` from about 497
/// levels on (measured with the default recursion limit of 1000: a sum of 497 terms
/// is accepted, 498 are not); the evaluator here recurses too, so it needs a limit of its own
/// to return an error instead of overflowing the stack.
const MAX_DEPTH: usize = 400;

enum StackOp {
    Paren {
        token: Span,
    },
    Op {
        ch: char,
        arity: usize,
        prec: i32,
        token: Span,
    },
}

/// `(arity, precedence)` of the operators of patsy's `_ops`.
fn unary(ch: char) -> Option<i32> {
    matches!(ch, '+' | '-').then_some(100)
}

fn binary(ch: char) -> Option<i32> {
    match ch {
        ',' => Some(-100),
        '=' => Some(0),
        '+' | '-' => Some(100),
        '*' | '/' => Some(200),
        _ => None,
    }
}

impl Ctx {
    fn run_op(&self, ops: &mut Vec<StackOp>, nouns: &mut Vec<Node>) -> Result<()> {
        let internal = || value_error("internal error in the constraint parser");
        let Some(StackOp::Op {
            ch, arity, token, ..
        }) = ops.pop()
        else {
            return Err(internal());
        };
        let mut args = Vec::with_capacity(arity);
        for _ in 0..arity {
            args.push(nouns.pop().ok_or_else(internal)?);
        }
        args.reverse();
        let origin = combine(std::iter::once(token).chain(args.iter().map(|a| a.origin)));
        let depth = 1 + args.iter().map(|a| a.depth).max().unwrap_or(0);
        if depth > MAX_DEPTH {
            return Err(self.err(
                &format!("the constraint is nested more than {MAX_DEPTH} levels deep"),
                origin,
            ));
        }
        nouns.push(Node {
            kind: NodeKind::Op(ch),
            args,
            token,
            origin,
            depth,
        });
        Ok(())
    }

    fn parse(&self, tokens: &[Token]) -> Result<Node> {
        let mut ops: Vec<StackOp> = Vec::new();
        let mut nouns: Vec<Node> = Vec::new();
        let mut want_noun = true;
        for tok in tokens {
            let shown = || self.text(tok.span);
            if want_noun {
                match tok.kind {
                    Tok::LParen => {
                        ops.push(StackOp::Paren { token: tok.span });
                    }
                    Tok::Op(ch) if unary(ch).is_some() => {
                        ops.push(StackOp::Op {
                            ch,
                            arity: 1,
                            prec: 100,
                            token: tok.span,
                        });
                    }
                    Tok::Number | Tok::Variable => {
                        nouns.push(Node {
                            kind: if tok.kind == Tok::Number {
                                NodeKind::Number
                            } else {
                                NodeKind::Variable
                            },
                            args: Vec::new(),
                            token: tok.span,
                            origin: tok.span,
                            depth: 1,
                        });
                        want_noun = false;
                    }
                    _ => {
                        return Err(
                            self.err(&format!("expected a noun, not '{}'", shown()), tok.span)
                        );
                    }
                }
            } else {
                match tok.kind {
                    Tok::RParen => {
                        while matches!(ops.last(), Some(StackOp::Op { .. })) {
                            self.run_op(&mut ops, &mut nouns)?;
                        }
                        let Some(StackOp::Paren { token: open }) = ops.pop() else {
                            return Err(self.err("missing '(' or extra ')'", tok.span));
                        };
                        if let Some(top) = nouns.last_mut() {
                            top.origin = combine([open, top.token, tok.span]);
                        }
                    }
                    Tok::Op(ch) if binary(ch).is_some() => {
                        let prec = binary(ch).unwrap_or(0);
                        while let Some(StackOp::Op { prec: top, .. }) = ops.last() {
                            if prec <= *top {
                                self.run_op(&mut ops, &mut nouns)?;
                            } else {
                                break;
                            }
                        }
                        ops.push(StackOp::Op {
                            ch,
                            arity: 2,
                            prec,
                            token: tok.span,
                        });
                        want_noun = true;
                    }
                    _ => {
                        return Err(self.err(
                            &format!("expected an operator, not '{}'", shown()),
                            tok.span,
                        ));
                    }
                }
            }
        }
        if want_noun {
            return match ops.last() {
                Some(StackOp::Paren { token } | StackOp::Op { token, .. }) => {
                    Err(self.err("expected a noun, but instead the expression ended", *token))
                }
                // patsy: `c.op_stack[-1]` on an empty list raises an IndexError.
                None => Err(value_error(
                    "list index out of range (the constraint string has no tokens)",
                )),
            };
        }
        while let Some(top) = ops.last() {
            if let StackOp::Paren { token } = top {
                return Err(self.err("Unmatched '('", *token));
            }
            self.run_op(&mut ops, &mut nouns)?;
        }
        match (nouns.pop(), nouns.is_empty()) {
            (Some(tree), true) => Ok(tree),
            _ => Err(value_error("internal error in the constraint parser")),
        }
    }
}

// --- The evaluator (patsy.constraint._EvalConstraint) ---

/// Rows of a constraint under construction (a `LinearConstraint` of patsy).
struct Rows {
    rows: Vec<Vec<f64>>,
    consts: Vec<f64>,
}

/// Either a linear combination of the variables and a constant (the last entry), or a set of
/// constraints.
enum Val {
    Lin(Vec<f64>),
    Con(Rows),
}

struct Eval<'a> {
    names: &'a [String],
    n: usize,
    ctx: &'a Ctx,
}

impl Eval<'_> {
    fn is_constant(&self, coefs: &[f64]) -> bool {
        coefs[..self.n].iter().all(|v| *v == 0.0)
    }

    /// `eval(tree, constraint=False)`.
    fn lin(&self, node: &Node) -> Result<Vec<f64>> {
        match self.dispatch(node)? {
            Val::Lin(v) => Ok(v),
            Val::Con(_) => Err(self.ctx.err("unexpected constraint object", node.origin)),
        }
    }

    /// `eval(tree, constraint=True)`.
    fn constraint(&self, node: &Node) -> Result<Rows> {
        match self.dispatch(node)? {
            Val::Con(c) => Ok(c),
            Val::Lin(v) => {
                if self.is_constant(&v) {
                    return Err(self
                        .ctx
                        .err("term is constant, with no variables", node.origin));
                }
                Ok(Rows {
                    rows: vec![v[..self.n].to_vec()],
                    consts: vec![-v[self.n]],
                })
            }
        }
    }

    fn dispatch(&self, node: &Node) -> Result<Val> {
        match (&node.kind, node.args.len()) {
            (NodeKind::Variable, 0) => {
                let name = self.ctx.text(node.token);
                let mut v = vec![0.0; self.n + 1];
                let idx = self
                    .names
                    .iter()
                    .position(|n| *n == name)
                    .ok_or_else(|| value_error(format!("{name:?} is not in the list")))?;
                v[idx] = 1.0;
                Ok(Val::Lin(v))
            }
            (NodeKind::Number, 0) => {
                let text = self.ctx.text(node.token);
                let mut v = vec![0.0; self.n + 1];
                v[self.n] = text.parse::<f64>().map_err(|_| {
                    value_error(format!("could not convert string to float: {text:?}"))
                })?;
                Ok(Val::Lin(v))
            }
            (NodeKind::Op('+'), 1) => Ok(Val::Lin(self.lin(&node.args[0])?)),
            (NodeKind::Op('-'), 1) => Ok(Val::Lin(
                self.lin(&node.args[0])?.iter().map(|x| -1.0 * x).collect(),
            )),
            (NodeKind::Op(ch @ ('+' | '-')), 2) => {
                let left = self.lin(&node.args[0])?;
                let right = self.lin(&node.args[1])?;
                let sign = if *ch == '+' { 1.0 } else { -1.0 };
                Ok(Val::Lin(
                    left.iter().zip(&right).map(|(a, b)| a + sign * b).collect(),
                ))
            }
            (NodeKind::Op('/'), 2) => {
                let left = self.lin(&node.args[0])?;
                let right = self.lin(&node.args[1])?;
                if !self.is_constant(&right) {
                    return Err(self.ctx.err(
                        "Can't divide by a variable in a linear constraint",
                        node.args[1].origin,
                    ));
                }
                let d = right[self.n];
                Ok(Val::Lin(left.iter().map(|x| x / d).collect()))
            }
            (NodeKind::Op('*'), 2) => {
                let left = self.lin(&node.args[0])?;
                let right = self.lin(&node.args[1])?;
                if self.is_constant(&left) {
                    let c = left[self.n];
                    Ok(Val::Lin(right.iter().map(|x| c * x).collect()))
                } else if self.is_constant(&right) {
                    let c = right[self.n];
                    Ok(Val::Lin(left.iter().map(|x| x * c).collect()))
                } else {
                    Err(self.ctx.err(
                        "Can't multiply one variable by another in a linear constraint",
                        node.origin,
                    ))
                }
            }
            (NodeKind::Op('='), 2) => self.equality(node).map(Val::Con),
            (NodeKind::Op(','), 2) => {
                let mut left = self.constraint(&node.args[0])?;
                let right = self.constraint(&node.args[1])?;
                left.rows.extend(right.rows);
                left.consts.extend(right.consts);
                Ok(Val::Con(left))
            }
            _ => Err(value_error("internal error in the constraint evaluator")),
        }
    }

    /// `_eval_binary_eq`, including the chain `a = b = c`, which parses as `(a = b) = c`.
    fn equality(&self, node: &Node) -> Result<Rows> {
        let mut args: [&Node; 2] = [&node.args[0], &node.args[1]];
        let mut parts: Vec<Rows> = Vec::new();
        for i in 0..2 {
            let arg = args[i];
            if matches!(arg.kind, NodeKind::Op('=')) {
                parts.push(self.constraint(arg)?);
                // Our left argument becomes their right argument, or the other way round.
                args[i] = &arg.args[1 - i];
            }
        }
        let left = self.lin(args[0])?;
        let right = self.lin(args[1])?;
        let coefs: Vec<f64> = (0..self.n).map(|j| left[j] - right[j]).collect();
        if coefs.iter().all(|v| *v == 0.0) {
            return Err(self
                .ctx
                .err("no variables appear in constraint", node.origin));
        }
        parts.push(Rows {
            rows: vec![coefs],
            consts: vec![-left[self.n] + right[self.n]],
        });
        let mut out = Rows {
            rows: Vec::new(),
            consts: Vec::new(),
        };
        for p in parts {
            out.rows.extend(p.rows);
            out.consts.extend(p.consts);
        }
        Ok(out)
    }
}
