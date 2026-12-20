//! Formula parser and term algebra, a port of `patsy.parse_formula` and
//! `patsy.desc`.

use std::collections::HashSet;

use super::pyexpr::{Expr, Tok, parse_expr, pretty_untokenize, tokenize};
use crate::error::{Error, Result};

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Formula(msg.into()))
}

/// Most Python tokens in a formula.
pub(crate) const MAX_FORMULA_TOKENS: usize = 20_000;

/// Deepest nesting of formula parentheses and unary signs, which keeps the
/// recursive parser and evaluator within the stack.
pub(crate) const MAX_FORMULA_DEPTH: usize = 64;

/// Most terms a formula side may expand to (`(a + b + ...) ** k` and `*` grow
/// exponentially).
pub(crate) const MAX_TERMS: usize = 10_000;

/// Most factors in one term (`a:b:c:...`).
pub(crate) const MAX_TERM_FACTORS: usize = 16;

/// Formula-level token.
#[derive(Debug, Clone)]
enum FTok {
    LParen,
    RParen,
    Op(&'static str),
    /// A Python expression (everything that is not a formula operator).
    Expr(Vec<Tok>),
}

const FORMULA_OPS: [&str; 7] = ["~", "+", "-", "*", "/", ":", "**"];

fn formula_tokens(code: &str) -> Result<Vec<FTok>> {
    let toks = tokenize(code)?;
    if toks.len() > MAX_FORMULA_TOKENS {
        return err(format!(
            "the formula has {} tokens, more than the limit of {MAX_FORMULA_TOKENS}",
            toks.len()
        ));
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        match &toks[i] {
            Tok::Op(o) if o == "(" => {
                out.push(FTok::LParen);
                i += 1;
            }
            Tok::Op(o) if o == ")" => {
                out.push(FTok::RParen);
                i += 1;
            }
            Tok::Op(o) if FORMULA_OPS.contains(&o.as_str()) => {
                let op = FORMULA_OPS.iter().find(|f| **f == o).unwrap();
                out.push(FTok::Op(op));
                i += 1;
            }
            _ => {
                // Read a Python expression up to a formula operator or an
                // unmatched ')' at bracket depth 0.
                let start = i;
                let mut depth = 0i32;
                while i < toks.len() {
                    let t = &toks[i];
                    if depth == 0
                        && matches!(t, Tok::Op(o) if o == ")" || FORMULA_OPS.contains(&o.as_str()))
                    {
                        break;
                    }
                    if let Tok::Op(o) = t {
                        match o.as_str() {
                            "(" | "[" | "{" => depth += 1,
                            ")" | "]" | "}" => depth -= 1,
                            _ => {}
                        }
                    }
                    if depth < 0 {
                        return err("unmatched close bracket");
                    }
                    i += 1;
                }
                if depth != 0 {
                    return err("unclosed bracket");
                }
                out.push(FTok::Expr(toks[start..i].to_vec()));
            }
        }
    }
    Ok(out)
}

/// Parse tree of one side of a formula.
#[derive(Debug, Clone)]
enum Node {
    Zero,
    One,
    Number(String),
    Expr(Vec<Tok>),
    Unary(&'static str, Box<Node>),
    Binary(&'static str, Box<Node>, Box<Node>),
}

/// Binding power of the binary operators (patsy's `_default_ops`).
fn binary_prec(op: &str) -> Option<u16> {
    match op {
        "+" | "-" => Some(100),
        "*" | "/" => Some(200),
        ":" => Some(300),
        "**" => Some(500),
        _ => None,
    }
}

struct Parser {
    toks: Vec<FTok>,
    pos: usize,
    /// Nesting of parentheses and unary signs, see [`MAX_FORMULA_DEPTH`].
    depth: usize,
}

impl Parser {
    fn parse(&mut self, min_prec: u16) -> Result<Node> {
        let mut lhs = self.operand()?;
        while let Some(FTok::Op(op)) = self.toks.get(self.pos) {
            let Some(prec) = binary_prec(op) else { break };
            if prec < min_prec {
                break;
            }
            let op = *op;
            self.pos += 1;
            let rhs = self.parse(prec + 1)?;
            lhs = Node::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn operand(&mut self) -> Result<Node> {
        self.depth += 1;
        if self.depth > MAX_FORMULA_DEPTH {
            return err(format!(
                "the formula is nested more than {MAX_FORMULA_DEPTH} levels deep"
            ));
        }
        let out = self.operand_inner();
        self.depth -= 1;
        out
    }

    fn operand_inner(&mut self) -> Result<Node> {
        let Some(tok) = self.toks.get(self.pos).cloned() else {
            return err("formula ends where an operand was expected");
        };
        self.pos += 1;
        match tok {
            FTok::LParen => {
                let inner = self.parse(0)?;
                match self.toks.get(self.pos) {
                    Some(FTok::RParen) => {
                        self.pos += 1;
                        Ok(inner)
                    }
                    _ => err("unclosed '('"),
                }
            }
            FTok::RParen => err("unexpected ')'"),
            FTok::Op(op @ ("+" | "-")) => {
                let operand = self.parse(101)?;
                Ok(Node::Unary(op, Box::new(operand)))
            }
            FTok::Op("~") => err("'~' can only appear once, at the top level"),
            FTok::Op(op) => err(format!("operator '{op}' is missing its left operand")),
            FTok::Expr(toks) => Ok(match toks.as_slice() {
                [Tok::Number(n)] if n == "0" => Node::Zero,
                [Tok::Number(n)] if n == "1" => Node::One,
                [Tok::Number(n)] => Node::Number(n.clone()),
                _ => Node::Expr(toks),
            }),
        }
    }
}

/// An evaluated Python-expression operand of a formula (patsy's `EvalFactor`).
#[derive(Debug, Clone)]
pub(crate) struct Factor {
    /// Normalized source text, which is also the factor's identity and name.
    pub code: String,
    pub expr: Expr,
}

/// A product of factors (ids into the factor table); equal as a set.
#[derive(Debug, Clone)]
pub(crate) struct Term(pub Vec<usize>);

impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().all(|f| other.0.contains(f))
    }
}

/// Order-independent identity of a term.
fn term_key(t: &Term) -> Vec<usize> {
    let mut k = t.0.clone();
    k.sort_unstable();
    k
}

/// Drop repeated terms (equal as sets of factors), keeping the first of each.
fn unique(terms: Vec<Term>) -> Vec<Term> {
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    terms
        .into_iter()
        .filter(|t| seen.insert(term_key(t)))
        .collect()
}

fn make_term(factors: impl IntoIterator<Item = usize>) -> Result<Term> {
    let mut v = Vec::new();
    for f in factors {
        if !v.contains(&f) {
            v.push(f);
            if v.len() > MAX_TERM_FACTORS {
                return err(format!(
                    "a term has more than {MAX_TERM_FACTORS} factors, the limit on the order \
                     of an interaction"
                ));
            }
        }
    }
    Ok(Term(v))
}

fn check_term_count(n: usize) -> Result<()> {
    if n > MAX_TERMS {
        return err(format!(
            "the formula expands to {n} terms, more than the limit of {MAX_TERMS}"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Inter {
    intercept: bool,
    intercept_removed: bool,
    terms: Vec<Term>,
}

impl Inter {
    fn new(intercept: bool, intercept_removed: bool, terms: Vec<Term>) -> Self {
        Self {
            intercept,
            intercept_removed,
            terms: unique(terms),
        }
    }
}

struct Evaluator {
    factors: Vec<Factor>,
}

impl Evaluator {
    fn factor(&mut self, toks: &[Tok]) -> Result<usize> {
        let code = pretty_untokenize(toks);
        if let Some(i) = self.factors.iter().position(|f| f.code == code) {
            return Ok(i);
        }
        let expr = parse_expr(toks)?;
        self.factors.push(Factor { code, expr });
        Ok(self.factors.len() - 1)
    }

    /// Evaluate a node. The left spine of binary operators (`a + b + c + ...`)
    /// is walked with a loop, so a formula with thousands of terms does not
    /// recurse that deep.
    fn eval(&mut self, node: &Node) -> Result<Inter> {
        let mut spine: Vec<(&'static str, &Node)> = Vec::new();
        let mut cur = node;
        while let Node::Binary(op, l, r) = cur {
            spine.push((op, r));
            cur = l;
        }
        let mut acc = self.eval_leaf(cur)?;
        for (op, right) in spine.into_iter().rev() {
            acc = self.apply(op, acc, right)?;
            check_term_count(acc.terms.len())?;
        }
        Ok(acc)
    }

    fn eval_leaf(&mut self, node: &Node) -> Result<Inter> {
        match node {
            Node::Zero => Ok(Inter::new(false, true, vec![])),
            Node::One => Ok(Inter::new(true, false, vec![])),
            Node::Number(_) => err("numbers besides '0' and '1' are only allowed with **"),
            Node::Expr(toks) => {
                let f = self.factor(toks)?;
                Ok(Inter::new(false, false, vec![Term(vec![f])]))
            }
            Node::Unary("+", e) => self.eval(e),
            Node::Unary(_, e) => match **e {
                Node::Zero => Ok(Inter::new(true, false, vec![])),
                Node::One => Ok(Inter::new(false, true, vec![])),
                _ => err("unary minus can only be applied to 1 or 0"),
            },
            Node::Binary(..) => self.eval(node),
        }
    }

    /// `left op right`, where `left` is already evaluated.
    fn apply(&mut self, op: &str, left: Inter, r: &Node) -> Result<Inter> {
        match op {
            "+" => {
                if matches!(r, Node::Zero) {
                    return Ok(Inter::new(false, true, left.terms));
                }
                let right = self.eval(r)?;
                let terms = [left.terms.clone(), right.terms.clone()].concat();
                Ok(if right.intercept {
                    Inter::new(true, false, terms)
                } else {
                    Inter::new(left.intercept, left.intercept_removed, terms)
                })
            }
            "-" => {
                match r {
                    Node::Zero => return Ok(Inter::new(true, false, left.terms)),
                    Node::One => return Ok(Inter::new(false, true, left.terms)),
                    _ => {}
                }
                let right = self.eval(r)?;
                let removed: HashSet<Vec<usize>> = right.terms.iter().map(term_key).collect();
                let terms: Vec<Term> = left
                    .terms
                    .iter()
                    .filter(|t| !removed.contains(&term_key(t)))
                    .cloned()
                    .collect();
                Ok(if right.intercept {
                    Inter::new(false, true, terms)
                } else {
                    Inter::new(left.intercept, left.intercept_removed, terms)
                })
            }
            "*" => {
                let right = self.eval(r)?;
                let inter = interaction(&left, &right)?;
                let terms = [left.terms, right.terms, inter.terms].concat();
                Ok(Inter::new(false, false, terms))
            }
            "/" => {
                let right = self.eval(r)?;
                check_interactable(&left)?;
                let combined = Inter::new(
                    false,
                    false,
                    vec![make_term(
                        left.terms.iter().flat_map(|t| t.0.iter().copied()),
                    )?],
                );
                let inter = interaction(&combined, &right)?;
                Ok(Inter::new(false, false, [left.terms, inter.terms].concat()))
            }
            ":" => {
                let right = self.eval(r)?;
                interaction(&left, &right)
            }
            "**" => {
                check_interactable(&left)?;
                let power = match r {
                    Node::One => 1,
                    Node::Number(n) => n.parse::<i64>().unwrap_or(-1),
                    _ => -1,
                };
                if power < 1 {
                    return err("'**' requires a positive integer");
                }
                let mut all = left.terms.clone();
                let mut big = left.clone();
                // Powers beyond the number of terms add nothing new.
                let power = (power as usize).min(left.terms.len());
                for _ in 1..power {
                    big = interaction(&left, &big)?;
                    all.extend(big.terms.iter().cloned());
                    check_term_count(all.len())?;
                }
                Ok(Inter::new(false, false, all))
            }
            other => err(format!("operator '{other}' is not supported")),
        }
    }
}

fn check_interactable(e: &Inter) -> Result<()> {
    if e.intercept {
        err("intercept term cannot interact with anything else")
    } else {
        Ok(())
    }
}

fn interaction(l: &Inter, r: &Inter) -> Result<Inter> {
    check_interactable(l)?;
    check_interactable(r)?;
    // Check the size before building the product.
    check_term_count(l.terms.len().saturating_mul(r.terms.len()))?;
    let mut terms = Vec::new();
    for a in &l.terms {
        for b in &r.terms {
            terms.push(make_term(a.0.iter().chain(&b.0).copied())?);
        }
    }
    Ok(Inter::new(false, false, terms))
}

/// A parsed model description: the terms of both sides of the formula.
#[derive(Debug, Clone)]
pub(crate) struct ModelDesc {
    pub factors: Vec<Factor>,
    /// Left-hand side terms (`None` if the formula has no `~`).
    pub lhs: Option<Vec<Term>>,
    /// Right-hand side terms. The intercept is not included: see `intercept`.
    pub rhs: Vec<Term>,
    /// Whether the right-hand side has an intercept.
    pub intercept: bool,
}

/// Parse `formula`. A formula without `~` is taken as the right-hand side only.
pub(crate) fn parse_formula(formula: &str) -> Result<ModelDesc> {
    let toks = formula_tokens(formula)?;
    // A '~' inside parentheses is an error caught by the sub-parser.
    let split = toks.iter().position(|t| matches!(t, FTok::Op("~")));
    let (lhs_toks, rhs_toks) = match split {
        Some(i) => (Some(toks[..i].to_vec()), toks[i + 1..].to_vec()),
        None => (None, toks),
    };
    let has_tilde = split.is_some();
    let parse_side = |toks: Vec<FTok>, is_rhs: bool| -> Result<Node> {
        let mut p = Parser {
            toks,
            pos: 0,
            depth: 0,
        };
        if p.toks.is_empty() {
            // patsy: a formula without '~' that is empty has an intercept only. Once
            // there is a '~', a missing right-hand side is an error ("expected a
            // noun, but instead the expression ended"); a missing left-hand side is
            // handled by the caller ("~ x" is one-sided).
            if has_tilde && is_rhs {
                return err("formula ends where an operand was expected");
            }
            return Ok(Node::One);
        }
        let node = p.parse(0)?;
        if p.pos != p.toks.len() {
            return err("unexpected token in formula");
        }
        Ok(node)
    };
    let mut ev = Evaluator { factors: vec![] };
    let lhs = match lhs_toks {
        Some(t) if !t.is_empty() => {
            let e = ev.eval(&parse_side(t, false)?)?;
            Some(e.terms)
        }
        // "~ x" is one-sided, exactly like a formula without '~'.
        _ => None,
    };
    let rhs_node = parse_side(rhs_toks, true)?;
    let rhs = ev.eval(&rhs_node)?;
    Ok(ModelDesc {
        factors: ev.factors,
        lhs,
        rhs: rhs.terms,
        intercept: !rhs.intercept_removed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(d: &ModelDesc) -> Vec<String> {
        d.rhs
            .iter()
            .map(|t| {
                t.0.iter()
                    .map(|&f| d.factors[f].code.clone())
                    .collect::<Vec<_>>()
                    .join(":")
            })
            .collect()
    }

    fn rhs(code: &str) -> (bool, Vec<String>) {
        let d = parse_formula(code).unwrap();
        (d.intercept, names(&d))
    }

    #[test]
    fn term_algebra_matches_patsy_table() {
        assert_eq!(rhs("a + b"), (true, vec!["a".into(), "b".into()]));
        assert_eq!(rhs("a - 1"), (false, vec!["a".into()]));
        assert_eq!(rhs("0 + a"), (false, vec!["a".into()]));
        assert_eq!(rhs("a + 0"), (false, vec!["a".into()]));
        assert_eq!(rhs("~ 0 + 1 + 0"), (false, vec![]));
        assert_eq!(rhs("a * b").1, ["a", "b", "a:b"]);
        assert_eq!(rhs("a:b - b:a").1, Vec::<String>::new());
        assert_eq!(rhs("a * b - a").1, ["b", "a:b"]);
        assert_eq!(rhs("(a + b)/c").1, ["a", "b", "a:b:c"]);
        assert_eq!(
            rhs("(a + b + c) ** 2").1,
            ["a", "b", "c", "a:b", "a:c", "b:c"]
        );
        assert_eq!(rhs("a:b*c").1, ["a:b", "c", "a:b:c"]);
        assert_eq!(rhs("np.log( x ) + np.log(x)").1, ["np.log(x)"]);
    }

    #[test]
    fn errors() {
        assert!(parse_formula("y ~ a +").is_err());
        assert!(parse_formula("y ~ (a + b").is_err());
        assert!(parse_formula("y ~ 2 + a").is_err());
        assert!(parse_formula("y ~ a ** b").is_err());
        assert!(parse_formula("y ~ 1:a").is_err());
        assert!(parse_formula("y ~ a ~ b").is_err());
        // patsy: "expected a noun, but instead the expression ended"
        for f in ["y ~", "y ~ ", "y~", "~", " ~ ", "y ~ x ~"] {
            assert!(parse_formula(f).is_err(), "{f:?} must be rejected");
        }
        // An empty formula without '~', and an explicit intercept, stay valid.
        assert!(parse_formula("").is_ok());
        assert!(parse_formula("y ~ 1").is_ok());
        assert!(parse_formula("y ~ + 1").is_ok());
        assert!(parse_formula("~ x").is_ok());
    }
}
