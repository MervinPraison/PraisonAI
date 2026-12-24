//! Parser and evaluator for one comparison, such as `score > 80`.
//!
//! There is no nesting, so hostile input can neither recurse nor backtrack:
//! the text is scanned once from left to right.

use std::cmp::Ordering;
use std::collections::HashMap;

use serde_json::Value;

use crate::error::{Error, Result};

type Context = HashMap<String, Value>;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Contains,
    In,
}

/// Longer symbols first, so that `>=` is not read as `>`.
const SYMBOLS: [(&str, Op); 6] = [
    (">=", Op::Ge),
    ("<=", Op::Le),
    ("==", Op::Eq),
    ("!=", Op::Ne),
    (">", Op::Gt),
    ("<", Op::Lt),
];

/// These need whitespace on both sides.
const WORDS: [(&str, Op); 2] = [("contains", Op::Contains), ("in", Op::In)];

impl Op {
    /// The operator that `text` starts with, and its length.
    fn at(text: &str, after_space: bool) -> Option<(Self, usize)> {
        let word = |(name, op): (&str, Self)| {
            let rest = text.strip_prefix(name)?;
            (after_space && rest.starts_with(char::is_whitespace)).then_some((op, name.len()))
        };
        SYMBOLS
            .into_iter()
            .find(|(symbol, _)| text.starts_with(symbol))
            .map(|(symbol, op)| (op, symbol.len()))
            .or_else(|| WORDS.into_iter().find_map(word))
    }
}

#[derive(Debug, PartialEq)]
enum Operand<'a> {
    /// `'text'` or `"text"`
    Quoted(&'a str),
    /// `{{name}}`
    Placeholder(&'a str),
    /// Anything else: a number, `true`, `false`, a variable name, or, next to
    /// a placeholder, plain text.
    Bare(&'a str),
}

/// One parsed condition: an operand, or two with an operator between them.
#[derive(Debug, PartialEq)]
pub(super) struct Expression<'a> {
    left: Operand<'a>,
    comparison: Option<(Op, Operand<'a>)>,
}

impl<'a> Expression<'a> {
    pub(super) fn parse(text: &'a str) -> Result<Self> {
        let fail = |reason: String| {
            Error::config(format!("invalid condition `{}`: {reason}", text.trim()))
        };
        let (left, rest) = delimited(text).map_err(fail)?;
        let (left, rest) = match left {
            Some(operand) => (operand, rest),
            None => {
                let end = find_operator(rest).unwrap_or(rest.len());
                let operand = bare(&rest[..end]).map_err(fail)?;
                // Else `x not in {{list}}` would look for the text "x not".
                let last_word = rest[..end].trim_end().rsplit_once(char::is_whitespace);
                if end < rest.len() && last_word.is_some_and(|(_, word)| word == "not") {
                    return Err(fail("`not` is not supported".to_string()));
                }
                (operand, &rest[end..])
            }
        };
        let after_space = rest.starts_with(char::is_whitespace);
        let rest = rest.trim_start();
        if rest.is_empty() {
            return Ok(Self {
                left,
                comparison: None,
            });
        }
        // `end` above can point at a word operator, whose space came before it.
        let bare_before = matches!(left, Operand::Bare(_));
        let Some((op, length)) = Op::at(rest, after_space || bare_before) else {
            return Err(fail(format!("expected an operator before `{rest}`")));
        };

        let (right, rest) = delimited(&rest[length..]).map_err(fail)?;
        let (right, rest) = match right {
            Some(operand) => (operand, rest),
            None => (bare(rest).map_err(fail)?, ""),
        };
        if !rest.trim().is_empty() {
            return Err(fail(format!(
                "unexpected `{}`; a condition is a single comparison, without `and` or `or`",
                rest.trim()
            )));
        }
        Ok(Self {
            left,
            comparison: Some((op, right)),
        })
    }

    pub(super) fn evaluate(&self, context: &Context) -> Result<bool> {
        let placeholder = |operand: &Operand| matches!(operand, Operand::Placeholder(_));
        let Some((op, right)) = &self.comparison else {
            let value = self.left.resolve(context, false)?;
            return match value {
                Value::Bool(value) => Ok(value),
                // As in the Python SDK, `{{x}}` alone asks if there is a value.
                _ if placeholder(&self.left) => Ok(truthy(&value)),
                _ => Err(Error::config(format!(
                    "condition is {}, not a boolean; compare it with something",
                    kind(&value)
                ))),
            };
        };
        // Next to a placeholder plain words are text: `{{status}} == approved`.
        let words_are_text = placeholder(&self.left) || placeholder(right);
        compare(
            *op,
            &self.left.resolve(context, words_are_text)?,
            &right.resolve(context, words_are_text)?,
        )
    }
}

/// Read a leading quoted text or placeholder, if there is one.
fn delimited(text: &str) -> std::result::Result<(Option<Operand<'_>>, &str), String> {
    let text = text.trim_start();
    for quote in ["'", "\""] {
        if let Some(rest) = text.strip_prefix(quote) {
            return match rest.split_once(quote) {
                Some((inner, rest)) => Ok((Some(Operand::Quoted(inner)), rest)),
                None => Err(format!("no closing {quote}")),
            };
        }
    }
    if let Some(rest) = text.strip_prefix("{{") {
        return match rest.split_once("}}") {
            Some((name, rest)) if !name.trim().is_empty() => {
                Ok((Some(Operand::Placeholder(name.trim())), rest))
            }
            Some(_) => Err("empty `{{}}`".to_string()),
            None => Err("no closing `}}`".to_string()),
        };
    }
    Ok((None, text))
}

fn bare(text: &str) -> std::result::Result<Operand<'_>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("a value is missing".to_string());
    }
    if text.contains(['<', '>', '=']) {
        return Err(format!(
            "`{text}` has a second or unknown operator; use ==, !=, <, <=, >, >=, `contains` \
             or `in`, and put quotes around text"
        ));
    }
    // Else `{{flag}} != true and false` would compare with the text "true and
    // false", and be true.
    if joins_conditions(text) {
        return Err(format!(
            "`{text}` is not one value; a condition is a single comparison, without `and`, `or` \
             or parentheses. Put quotes around text"
        ));
    }
    if text.contains("{{") {
        return Err(format!("`{text}` mixes text and a placeholder"));
    }
    Ok(Operand::Bare(text))
}

/// Whether an unquoted operand is an attempt at boolean logic. A single word is
/// not: `OR` can be a value.
fn joins_conditions(text: &str) -> bool {
    let is_joiner = |word: &str| ["and", "or"].iter().any(|j| word.eq_ignore_ascii_case(j));
    text.starts_with('(')
        || text.contains("&&")
        || text.contains("||")
        || (text.contains(char::is_whitespace) && text.split_whitespace().any(is_joiner))
}

fn find_operator(text: &str) -> Option<usize> {
    let mut after_space = false;
    text.char_indices().find_map(|(index, c)| {
        let found = Op::at(&text[index..], after_space).map(|_| index);
        after_space = c.is_whitespace();
        found
    })
}

impl Operand<'_> {
    fn resolve(&self, context: &Context, words_are_text: bool) -> Result<Value> {
        let name = match *self {
            Self::Quoted(text) => return Ok(text.into()),
            Self::Placeholder(name) => name,
            Self::Bare(text) => {
                if let Some(literal) = number(text) {
                    return Ok(literal);
                }
                match text {
                    "true" => return Ok(true.into()),
                    "false" => return Ok(false.into()),
                    _ if words_are_text => return Ok(text.into()),
                    _ => text,
                }
            }
        };
        lookup(name, context).cloned().ok_or_else(|| {
            Error::config(format!(
                "condition uses `{name}`, which is not in the context"
            ))
        })
    }
}

/// A variable by its exact name, or by its path: `user.age`.
fn lookup<'a>(name: &str, context: &'a Context) -> Option<&'a Value> {
    context.get(name).or_else(|| {
        let mut parts = name.split('.');
        let first = context.get(parts.next()?)?;
        parts.try_fold(first, |value, part| value.get(part))
    })
}

/// Parse a number, but not the words Rust also accepts (`inf`, `NaN`).
fn number(text: &str) -> Option<Value> {
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    if !digits.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return None;
    }
    // Whole numbers stay exact.
    if let Ok(whole) = text.parse::<i64>() {
        return Some(whole.into());
    }
    if let Ok(whole) = text.parse::<u64>() {
        return Some(whole.into());
    }
    let float = text.parse::<f64>().ok()?;
    serde_json::Number::from_f64(float).map(Value::Number)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(_) => as_number(value).is_some_and(|n| n.as_f64() != Some(0.0)),
        Value::String(text) => match number(text.trim()) {
            Some(number) => truthy(&number),
            None => !text.trim().is_empty() && !text.trim().eq_ignore_ascii_case("false"),
        },
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// A number, also when it came as text: model output is always text.
fn as_number(value: &Value) -> Option<serde_json::Number> {
    match value {
        Value::Number(number) => Some(number.clone()),
        Value::String(text) => match number(text.trim())? {
            Value::Number(number) => Some(number),
            _ => None,
        },
        _ => None,
    }
}

fn compare_numbers(left: &serde_json::Number, right: &serde_json::Number) -> Option<Ordering> {
    let whole = |n: &serde_json::Number| {
        n.as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
    };
    match (whole(left), whole(right)) {
        (Some(left), Some(right)) => Some(left.cmp(&right)),
        _ => left.as_f64()?.partial_cmp(&right.as_f64()?),
    }
}

/// Order two values: as numbers if both can be read as numbers, else as text.
fn order(left: &Value, right: &Value) -> Option<Ordering> {
    match (as_number(left), as_number(right)) {
        (Some(left), Some(right)) => compare_numbers(&left, &right),
        _ => Some(left.as_str()?.cmp(right.as_str()?)),
    }
}

fn equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        // Two texts are compared as text: "007" is not "7".
        (Value::String(left), Value::String(right)) => left == right,
        (Value::Bool(flag), Value::String(text)) | (Value::String(text), Value::Bool(flag)) => {
            text == if *flag { "true" } else { "false" }
        }
        _ => match (as_number(left), as_number(right)) {
            (Some(left), Some(right)) => compare_numbers(&left, &right) == Some(Ordering::Equal),
            _ => left == right,
        },
    }
}

/// Text ignores case, as in the Python SDK. A list is searched for an item that
/// is [`equal`], case included.
fn contains(whole: &Value, part: &Value) -> Result<bool> {
    let text = |value: &Value| match value {
        Value::String(text) => Some(text.to_lowercase()),
        Value::Number(_) | Value::Bool(_) => Some(value.to_string()),
        _ => None,
    };
    if let Value::Array(items) = whole {
        return Ok(items.iter().any(|item| equal(item, part)));
    }
    match (text(whole), text(part)) {
        (Some(whole), Some(part)) => Ok(whole.contains(&part)),
        _ => Err(cannot_compare("search", whole, part)),
    }
}

fn compare(op: Op, left: &Value, right: &Value) -> Result<bool> {
    let ordered = |test: fn(Ordering) -> bool| {
        order(left, right)
            .map(test)
            .ok_or_else(|| cannot_compare("order", left, right))
    };
    match op {
        Op::Eq => Ok(equal(left, right)),
        Op::Ne => Ok(!equal(left, right)),
        Op::Lt => ordered(Ordering::is_lt),
        Op::Le => ordered(Ordering::is_le),
        Op::Gt => ordered(Ordering::is_gt),
        Op::Ge => ordered(Ordering::is_ge),
        Op::Contains => contains(left, right),
        Op::In => contains(right, left),
    }
}

/// Names the types only: the values can be private.
fn cannot_compare(verb: &str, left: &Value, right: &Value) -> Error {
    Error::config(format!(
        "condition cannot {verb} {} and {}",
        kind(left),
        kind(right)
    ))
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "a list",
        Value::Object(_) => "an object",
    }
}
