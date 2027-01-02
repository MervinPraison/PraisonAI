//! Checks JSON against a subset of JSON Schema.
//!
//! The subset is what models are asked for in practice. Whatever is outside of
//! it is refused by [`check`], before a model is asked, and never ignored. See
//! [`OutputSchema`](super::OutputSchema) for the list.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::LazyLock;

use chrono::{DateTime, NaiveDate};
use regex::Regex;
use serde_json::{Map, Number, Value};

/// Most problems of one answer that are reported.
const MAX_PROBLEMS: usize = 10;

/// The length of one of them. A reason can quote the reasons of every option.
const MAX_LENGTH: usize = 500;

/// Most schemas within each other during a check. JSON is at most 128 deep, and
/// often several schemas apply to one value. Limited because each takes stack,
/// of which a Tokio thread has 2 MiB.
const MAX_DEPTH: usize = 512;

const TYPES: [&str; 7] = [
    "null", "boolean", "object", "array", "number", "integer", "string",
];

/// Fail if [`problems`] cannot check everything that `schema` says.
pub(super) fn check(schema: &Value) -> Result<(), String> {
    let mut seen = HashSet::new();
    let mut without_loop = HashSet::new();
    let mut pending = vec![(schema, String::new())];
    while let Some((node, at)) = pending.pop() {
        if !seen.insert(std::ptr::from_ref(node)) {
            continue;
        }
        let fields = match node {
            Value::Object(fields) => fields,
            Value::Bool(_) => continue,
            Value::Array(_) if at.ends_with("/items") => {
                return Err(format!("{at}: use `prefixItems` for a list of schemas"))
            }
            _ => return Err(format!("{} is not a schema", place(&at))),
        };
        for (keyword, value) in fields {
            check_keyword(schema, at.is_empty(), keyword, value)
                .map_err(|problem| format!("{at}/{keyword}: {problem}"))?;
        }
        find_loop(schema, node, &mut Vec::new(), &mut without_loop)
            .map_err(|problem| format!("{}: {problem}", place(&at)))?;
        let below = children(node).into_iter();
        pending.extend(below.map(|(path, child)| (child, format!("{at}/{path}"))));
        // It may point to a place where no schema is expected.
        if let Some(target) = target(schema, fields) {
            pending.push((target, format!("{at}/$ref")));
        }
    }
    Ok(())
}

fn check_keyword(root: &Value, at_top: bool, keyword: &str, value: &Value) -> Result<(), String> {
    let (is_fine, expected) = match keyword {
        "title" | "description" | "default" | "examples" | "deprecated" | "readOnly"
        | "writeOnly" | "$comment" | "const" => (true, ""),
        // Below the top they change what a `$ref` means.
        "$schema" | "$id" if at_top => (true, ""),
        // Checked as schemas of their own.
        "items" | "additionalProperties" | "not" => (true, ""),
        "type" => {
            let is_type = |name: &Value| name.as_str().is_some_and(|name| TYPES.contains(&name));
            let is_list = |names: &Vec<Value>| !names.is_empty() && names.iter().all(is_type);
            let is_fine = is_type(value) || value.as_array().is_some_and(is_list);
            (is_fine, "a JSON type or a list of them")
        }
        "properties" | "$defs" | "definitions" => (value.is_object(), "an object"),
        "enum" | "anyOf" | "oneOf" | "allOf" | "prefixItems" => (
            value.as_array().is_some_and(|list| !list.is_empty()),
            "a list that is not empty",
        ),
        "required" => (
            (value.as_array()).is_some_and(|list| list.iter().all(Value::is_string)),
            "a list of names",
        ),
        "minItems" | "maxItems" | "minLength" | "maxLength" | "minProperties" | "maxProperties" => {
            (value.is_u64(), "a whole number")
        }
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
            (value.is_number(), "a number")
        }
        "multipleOf" => (
            value.as_f64().is_some_and(|number| number > 0.0),
            "a number above 0",
        ),
        "uniqueItems" => (value.is_boolean(), "true or false"),
        "pattern" => {
            let pattern = value.as_str().ok_or("must be a string")?;
            return match Regex::new(pattern) {
                Ok(_) => Ok(()),
                Err(error) => Err(format!("this pattern is not supported: {error}")),
            };
        }
        "format" => {
            let format = value.as_str().ok_or("must be a string")?;
            return match has_format(format, &Value::Null) {
                Some(_) => Ok(()),
                None => Err(format!("the format {format:?} is not supported")),
            };
        }
        "$ref" => {
            let target = value.as_str().ok_or("must be a string")?;
            return match resolve(root, target) {
                Some(_) => Ok(()),
                None => Err(format!(
                    "{target:?} is not found; only references within the schema are supported, \
                     such as \"#/$defs/item\""
                )),
            };
        }
        _ => return Err("this keyword is not supported".to_string()),
    };
    if is_fine {
        Ok(())
    } else {
        Err(format!("must be {expected}"))
    }
}

/// The schemas directly inside `node`, with where they are.
pub(super) fn children(node: &Value) -> Vec<(String, &Value)> {
    let mut found = Vec::new();
    for (keyword, value) in node.as_object().into_iter().flatten() {
        match (keyword.as_str(), value) {
            ("properties" | "$defs" | "definitions", Value::Object(named)) => {
                let named = named.iter();
                found.extend(named.map(|(name, child)| (format!("{keyword}/{name}"), child)));
            }
            ("anyOf" | "oneOf" | "allOf" | "prefixItems", Value::Array(list)) => {
                let list = list.iter().enumerate();
                found.extend(list.map(|(index, child)| (format!("{keyword}/{index}"), child)));
            }
            ("items" | "additionalProperties" | "not", child) => {
                found.push((keyword.clone(), child));
            }
            _ => {}
        }
    }
    found
}

/// Fail if checking a value against `node` would never end, because a schema
/// applies itself to the same value, or is too deep to be tried.
fn find_loop<'a>(
    root: &'a Value,
    node: &'a Value,
    path: &mut Vec<*const Value>,
    done: &mut HashSet<*const Value>,
) -> Result<(), &'static str> {
    let id = std::ptr::from_ref(node);
    if path.contains(&id) {
        return Err("a `$ref` leads back to where it started");
    }
    if path.len() == MAX_DEPTH {
        return Err("too many schemas apply to the same value");
    }
    let Some(fields) = node.as_object().filter(|_| !done.contains(&id)) else {
        return Ok(());
    };
    path.push(id);
    for next in for_same_value(root, fields) {
        find_loop(root, next, path, done)?;
    }
    path.pop();
    done.insert(id);
    Ok(())
}

/// The schemas that `fields` applies to the same value.
fn for_same_value<'a>(root: &'a Value, fields: &'a Map<String, Value>) -> Vec<&'a Value> {
    let lists = ["anyOf", "oneOf", "allOf"].into_iter();
    lists
        .filter_map(|keyword| fields.get(keyword)?.as_array())
        .flatten()
        .chain(fields.get("not"))
        .chain(target(root, fields))
        .collect()
}

fn target<'a>(root: &'a Value, fields: &Map<String, Value>) -> Option<&'a Value> {
    resolve(root, fields.get("$ref")?.as_str()?)
}

/// What a `$ref` within `root` means. Nothing is ever fetched.
fn resolve<'a>(root: &'a Value, target: &str) -> Option<&'a Value> {
    let pointer = target.strip_prefix('#')?;
    // Nobody has needed percent-encoding here so far, so it is not decoded.
    (!pointer.contains('%'))
        .then(|| root.pointer(pointer))
        .flatten()
}

/// What is wrong with `value`, in words for the model: at most [`MAX_PROBLEMS`],
/// each of about [`MAX_LENGTH`] characters. `schema` has passed [`check`].
///
/// `hide_names`: leave out names of properties that `schema` does not have, as
/// they are part of the answer.
///
/// The work is bounded by the size of the schema times the size of the value.
pub(super) fn problems(schema: &Value, value: &Value, hide_names: bool) -> Vec<String> {
    let mut checker = Checker {
        root: schema,
        hide_names,
        patterns: HashMap::new(),
        by_ref: HashMap::new(),
        depth: 0,
        too_deep: false,
    };
    let mut found = Vec::new();
    let top = Place {
        above: None,
        step: Step::Top,
    };
    checker.visit(schema, value, &top, &mut found);
    if checker.too_deep {
        // Nothing can be said then, not even within `not` or `anyOf`.
        return vec!["the JSON is nested too deeply to be checked".to_string()];
    }
    found
}

/// Where a value is. Written out only for a problem.
struct Place<'p> {
    above: Option<&'p Place<'p>>,
    step: Step<'p>,
}

enum Step<'p> {
    Top,
    Index(usize),
    Name(&'p str),
    /// A name that must not be shown.
    Hidden,
}

impl<'p> Place<'p> {
    fn below(&'p self, step: Step<'p>) -> Self {
        Self {
            above: Some(self),
            step,
        }
    }
}

impl std::fmt::Display for Place<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const MAX_LENGTH: usize = 200;
        let mut steps = Vec::new();
        let mut next = Some(self);
        while let Some(place) = next {
            steps.push(&place.step);
            next = place.above;
        }
        let mut path = String::new();
        for step in steps.into_iter().rev() {
            match step {
                Step::Top => {}
                Step::Index(index) => path.push_str(&format!("/{index}")),
                Step::Name(name) => {
                    path.push('/');
                    path.extend(name.chars().take(MAX_LENGTH));
                }
                Step::Hidden => path.push_str("/(a name that is not in the schema)"),
            }
            if path.len() > MAX_LENGTH {
                break;
            }
        }
        shorten(&mut path, MAX_LENGTH);
        f.write_str(place(&path))
    }
}

/// Cut `text` to about `most` bytes.
fn shorten(text: &mut String, most: usize) {
    if text.len() > most {
        let end = (0..=most).rev().find(|end| text.is_char_boundary(*end));
        text.truncate(end.unwrap_or(0));
        text.push_str("...");
    }
}

/// One check of one value.
///
/// Functions that call themselves keep little on the stack: what needs more,
/// such as text, is done in others.
struct Checker<'a> {
    root: &'a Value,
    hide_names: bool,
    patterns: HashMap<&'a str, Option<Regex>>,
    /// The problems of a value with the target of a `$ref`. Without references a
    /// schema is a tree and meets each value once; with them, a recursive
    /// `anyOf` would double the work at every level.
    by_ref: HashMap<(*const Value, *const Value), Vec<String>>,
    depth: usize,
    too_deep: bool,
}

impl<'a> Checker<'a> {
    fn visit(&mut self, schema: &'a Value, value: &Value, at: &Place, found: &mut Vec<String>) {
        if found.len() >= MAX_PROBLEMS || self.too_deep {
            return;
        }
        if self.depth == MAX_DEPTH {
            self.too_deep = true;
            return;
        }
        self.depth += 1;
        if let Some(fields) = self.visit_itself(schema, value, at, found) {
            match value {
                Value::Array(items) => self.visit_items(fields, items, at, found),
                Value::Object(object) => self.visit_properties(fields, object, at, found),
                _ => {}
            }
            self.visit_combined(fields, value, at, found);
        }
        self.depth -= 1;
    }

    /// Check what concerns `value` alone, not what is inside. Returns the
    /// keywords if there is more to check.
    fn visit_itself(
        &mut self,
        schema: &'a Value,
        value: &Value,
        at: &Place,
        found: &mut Vec<String>,
    ) -> Option<&'a Map<String, Value>> {
        let mut report = |problem: String| report(at, &problem, found);
        let fields = match schema {
            Value::Bool(false) => {
                report("nothing is allowed here".to_string());
                return None;
            }
            Value::Object(fields) => fields,
            _ => return None,
        };

        if let Some(types) = fields.get("type") {
            let types: Vec<&str> = match types {
                Value::Array(types) => types.iter().filter_map(Value::as_str).collect(),
                one => one.as_str().into_iter().collect(),
            };
            if !types.iter().any(|name| has_type(name, value)) {
                // The rest would only repeat this.
                report(format!("must be of type {}", types.join(" or ")));
                return None;
            }
        }
        if let Some(allowed) = fields.get("enum") {
            let mut values = allowed.as_array().into_iter().flatten();
            if !values.any(|one| is_equal(one, value)) {
                report(format!("must be one of {allowed}"));
            }
        }
        if let Some(only) = fields.get("const").filter(|only| !is_equal(only, value)) {
            report(format!("must be {only}"));
        }
        if let Some(format) = fields.get("format").and_then(Value::as_str) {
            if has_format(format, value) == Some(false) {
                report(format!("must have the format {format}"));
            }
        }
        let limit = |keyword: &str| fields.get(keyword).and_then(Value::as_u64);
        let mut size = |count: usize, least: &str, most: &str, unit: &str| {
            let count = count as u64;
            if let Some(least) = limit(least).filter(|least| count < *least) {
                report(format!("must have at least {least} {unit}, not {count}"));
            }
            if let Some(most) = limit(most).filter(|most| count > *most) {
                report(format!("must have at most {most} {unit}, not {count}"));
            }
        };
        match value {
            Value::String(text) => {
                size(text.chars().count(), "minLength", "maxLength", "characters");
                if let Some(pattern) = fields.get("pattern").and_then(Value::as_str) {
                    let compiled = self.patterns.entry(pattern);
                    let compiled = compiled.or_insert_with(|| Regex::new(pattern).ok());
                    if !(compiled.as_ref()).is_some_and(|pattern| pattern.is_match(text)) {
                        report(format!("must match the pattern {pattern}"));
                    }
                }
            }
            Value::Number(number) => {
                for (keyword, wrong, words) in [
                    ("minimum", &[Ordering::Less][..], "at least"),
                    ("maximum", &[Ordering::Greater], "at most"),
                    (
                        "exclusiveMinimum",
                        &[Ordering::Less, Ordering::Equal],
                        "more than",
                    ),
                    (
                        "exclusiveMaximum",
                        &[Ordering::Greater, Ordering::Equal],
                        "less than",
                    ),
                ] {
                    if let Some(Value::Number(bound)) = fields.get(keyword) {
                        if wrong.contains(&Decimal::of(number).compare(&Decimal::of(bound))) {
                            report(format!("must be {words} {bound}"));
                        }
                    }
                }
                if let Some(Value::Number(step)) = fields.get("multipleOf") {
                    if !Decimal::of(number).is_multiple_of(&Decimal::of(step)) {
                        report(format!("must be a multiple of {step}"));
                    }
                }
            }
            Value::Array(items) => {
                size(items.len(), "minItems", "maxItems", "items");
                if fields.get("uniqueItems") == Some(&Value::Bool(true)) && has_twice(items) {
                    report("must not have the same item twice".to_string());
                }
            }
            Value::Object(object) => {
                size(object.len(), "minProperties", "maxProperties", "properties");
                let required = fields.get("required").and_then(Value::as_array);
                for name in required.into_iter().flatten().filter_map(Value::as_str) {
                    if !object.contains_key(name) {
                        report(format!("the property {name:?} is missing"));
                    }
                }
            }
            Value::Null | Value::Bool(_) => {}
        }
        Some(fields)
    }

    fn visit_items(
        &mut self,
        fields: &'a Map<String, Value>,
        items: &[Value],
        at: &Place,
        found: &mut Vec<String>,
    ) {
        let first = fields.get("prefixItems").and_then(Value::as_array);
        let first = first.map_or(&[][..], Vec::as_slice);
        let rest = fields.get("items");
        for (index, item) in items.iter().enumerate() {
            if let Some(schema) = first.get(index).or(rest) {
                self.visit(schema, item, &at.below(Step::Index(index)), found);
            }
        }
    }

    fn visit_properties(
        &mut self,
        fields: &'a Map<String, Value>,
        object: &Map<String, Value>,
        at: &Place,
        found: &mut Vec<String>,
    ) {
        for (name, value) in object {
            let known = fields.get("properties").and_then(|known| known.get(name));
            let is_hidden = self.hide_names && known.is_none();
            let step = if is_hidden {
                Step::Hidden
            } else {
                Step::Name(name)
            };
            match known.or_else(|| fields.get("additionalProperties")) {
                Some(Value::Bool(false)) => {
                    report(&at.below(step), "this property is not allowed", found);
                }
                Some(schema) => self.visit(schema, value, &at.below(step), found),
                None => {}
            }
        }
    }

    /// Check the schemas that apply to the same value.
    fn visit_combined(
        &mut self,
        fields: &'a Map<String, Value>,
        value: &Value,
        at: &Place,
        found: &mut Vec<String>,
    ) {
        if let Some(target) = target(self.root, fields) {
            let key = (std::ptr::from_ref(target), std::ptr::from_ref(value));
            if !self.by_ref.contains_key(&key) {
                let mut problems = Vec::new();
                self.visit(target, value, at, &mut problems);
                self.by_ref.insert(key, problems);
            }
            let room = MAX_PROBLEMS.saturating_sub(found.len());
            found.extend(self.by_ref[&key].iter().take(room).cloned());
        }
        let list = |keyword: &str| fields.get(keyword).and_then(Value::as_array);
        for schema in list("allOf").into_iter().flatten() {
            self.visit(schema, value, at, found);
        }
        for (keyword, only_one) in [("anyOf", false), ("oneOf", true)] {
            let Some(options) = list(keyword) else {
                continue;
            };
            let mut reasons = Vec::new();
            for option in options {
                let mut problems = Vec::new();
                self.visit(option, value, at, &mut problems);
                reasons.extend(problems.into_iter().next());
            }
            report_options(at, options.len(), &reasons, only_one, found);
        }
        if let Some(schema) = fields.get("not") {
            let mut problems = Vec::new();
            self.visit(schema, value, at, &mut problems);
            if problems.is_empty() {
                report_forbidden(at, schema, found);
            }
        }
    }
}

fn report(at: &Place, problem: &str, found: &mut Vec<String>) {
    if found.len() < MAX_PROBLEMS {
        let mut problem = format!("{at}: {problem}");
        shorten(&mut problem, MAX_LENGTH);
        found.push(problem);
    }
}

/// `reasons`: one for each option that does not fit.
fn report_options(
    at: &Place,
    options: usize,
    reasons: &[String],
    only_one: bool,
    found: &mut Vec<String>,
) {
    let fits = options - reasons.len();
    if fits == 0 {
        let reasons = reasons.join("; or ");
        let problem = format!("fits none of the {options} options ({reasons})");
        report(at, &problem, found);
    } else if only_one && fits > 1 {
        report(at, "must fit only one of the options", found);
    }
}

fn report_forbidden(at: &Place, schema: &Value, found: &mut Vec<String>) {
    report(at, &format!("must not fit {schema}"), found);
}

fn place(at: &str) -> &str {
    if at.is_empty() {
        "the top level"
    } else {
        at
    }
}

fn has_type(name: &str, value: &Value) -> bool {
    match name {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        // `1.0` is an integer in JSON Schema.
        "integer" => (value.as_number()).is_some_and(|number| Decimal::of(number).is_whole()),
        _ => false,
    }
}

/// Whether `value` has this format, or `None` if the format is not known. A
/// format says nothing about values of other types.
fn has_format(format: &str, value: &Value) -> Option<bool> {
    let text = |is_fine: fn(&str) -> bool| Some(value.as_str().is_none_or(is_fine));
    // What schemars writes for the number types of Rust.
    let within = |least: i64, most: u64| {
        let is_fine = |number: &Number| {
            let number = Decimal::of(number);
            number.is_whole()
                && number.compare(&Decimal::of(&least.into())).is_ge()
                && number.compare(&Decimal::of(&most.into())).is_le()
        };
        Some(value.as_number().is_none_or(is_fine))
    };
    match format {
        // chrono takes a space for the `T`, too.
        "date-time" => text(|t| {
            matches!(t.as_bytes().get(10), Some(b'T' | b't'))
                && DateTime::parse_from_rfc3339(t).is_ok()
        }),
        "date" => text(|t| t.len() == 10 && NaiveDate::parse_from_str(t, "%Y-%m-%d").is_ok()),
        "time" => text(|t| DateTime::parse_from_rfc3339(&format!("2000-01-01T{t}")).is_ok()),
        "duration" => text(is_duration),
        "email" => text(is_email),
        "hostname" => text(is_hostname),
        "ipv4" => text(|t| t.parse::<Ipv4Addr>().is_ok()),
        "ipv6" => text(|t| t.parse::<Ipv6Addr>().is_ok()),
        "uuid" => text(|t| t.len() == 36 && uuid::Uuid::try_parse(t).is_ok()),
        // The parser is a browser's, which repairs what a URI must not have.
        "uri" => text(|t| {
            let is_allowed = |b: u8| b.is_ascii_graphic() && !b"\"<>\\^`{|}".contains(&b);
            t.bytes().all(is_allowed) && reqwest::Url::parse(t).is_ok()
        }),
        "int8" => within(i8::MIN.into(), 0x7f),
        "int16" => within(i16::MIN.into(), 0x7fff),
        "int32" => within(i32::MIN.into(), 0x7fff_ffff),
        "int64" | "int" => within(i64::MIN, 0x7fff_ffff_ffff_ffff),
        "uint8" => within(0, u8::MAX.into()),
        "uint16" => within(0, u16::MAX.into()),
        "uint32" => within(0, u32::MAX.into()),
        "uint64" | "uint" => within(0, u64::MAX),
        "float" | "double" => Some(true),
        _ => None,
    }
}

/// ISO 8601, such as `P3DT12H` or `P2W`.
fn is_duration(text: &str) -> bool {
    static FORM: LazyLock<Option<Regex>> = LazyLock::new(|| {
        Regex::new(
            r"^P([0-9]+W|([0-9]+Y)?([0-9]+M)?([0-9]+D)?(T([0-9]+H)?([0-9]+M)?([0-9]+(\.[0-9]+)?S)?)?)$",
        )
        .ok()
    });
    !text.ends_with(['P', 'T']) && FORM.as_ref().is_some_and(|form| form.is_match(text))
}

/// `name@host`, without the quoted names and IP addresses that mail allows.
fn is_email(text: &str) -> bool {
    let is_allowed = |c: char| c.is_ascii_alphanumeric() || "!#$%&'*+-/=?^_`{|}~".contains(c);
    text.split_once('@').is_some_and(|(name, host)| {
        (name.split('.')).all(|part| !part.is_empty() && part.chars().all(is_allowed))
            && is_hostname(host)
    })
}

fn is_hostname(text: &str) -> bool {
    text.len() <= 253
        && text.split('.').all(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && (label.chars()).all(|c| c.is_ascii_alphanumeric() || c == '-')
        })
}

/// A number as it is written: `digits` times ten to the power of `exponent`.
/// `f64` holds neither 0.1 nor all whole numbers exactly.
///
/// The last digit is not 0, so equal numbers have equal fields.
#[derive(Debug, PartialEq)]
struct Decimal {
    is_negative: bool,
    digits: u64,
    exponent: i32,
}

impl Decimal {
    fn of(number: &Number) -> Self {
        // Only serde_json's `arbitrary_precision`, which another crate may turn
        // on, has numbers with more digits. They are rounded.
        let rounded = || Self::parse(&format!("{:e}", number.as_f64()?));
        Self::parse(&number.to_string())
            .or_else(rounded)
            .unwrap_or(Self {
                is_negative: false,
                digits: 1,
                exponent: 1_000,
            })
    }

    fn parse(text: &str) -> Option<Self> {
        let (is_negative, text) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let (number, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        let fraction = fraction.trim_end_matches('0');
        let mut digits: u64 = format!("{whole}{fraction}").parse().ok()?;
        let mut exponent: i32 = exponent.parse().ok()?;
        exponent = exponent.checked_sub(i32::try_from(fraction.len()).ok()?)?;
        if digits == 0 {
            return Some(Self {
                is_negative: false,
                digits: 0,
                exponent: 0,
            });
        }
        while digits.is_multiple_of(10) {
            digits /= 10;
            exponent = exponent.checked_add(1)?;
        }
        ((-1_000..=1_000).contains(&exponent)).then_some(Self {
            is_negative,
            digits,
            exponent,
        })
    }

    fn is_whole(&self) -> bool {
        self.exponent >= 0
    }

    fn compare(&self, other: &Self) -> Ordering {
        // The sign, then where the first digit stands, then all digits.
        let rank = |n: &Self| match (n.digits, n.is_negative) {
            (0, _) => (0, 0, 0),
            (digits, is_negative) => {
                let length = digits.ilog10();
                let place = i64::from(n.exponent) + i64::from(length);
                let aligned = i128::from(digits) * 10_i128.pow(19 - length);
                if is_negative {
                    (-1, -place, -aligned)
                } else {
                    (1, place, aligned)
                }
            }
        };
        rank(self).cmp(&rank(other))
    }

    fn is_multiple_of(&self, step: &Self) -> bool {
        let (digits, step_digits) = (u128::from(self.digits), u128::from(step.digits));
        if step_digits == 0 {
            return false;
        }
        let shift = self.exponent - step.exponent;
        if shift >= 0 {
            let start = digits % step_digits;
            (0..shift).fold(start, |rest, _| rest * 10 % step_digits) == 0
        } else {
            let scale = 10_u128.checked_pow(shift.unsigned_abs());
            let step = scale.and_then(|scale| step_digits.checked_mul(scale));
            digits == 0 || step.is_some_and(|step| digits % step == 0)
        }
    }
}

/// `1` and `1.0` are the same number, but not the same `Value`.
fn is_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => Decimal::of(a) == Decimal::of(b),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| is_equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            let same = |(name, a)| b.get(name).is_some_and(|b| is_equal(a, b));
            a.len() == b.len() && a.iter().all(same)
        }
        _ => a == b,
    }
}

fn has_twice(items: &[Value]) -> bool {
    let mut seen = HashSet::new();
    items.iter().any(|item| {
        let mut key = String::new();
        write_key(item, &mut key);
        !seen.insert(key)
    })
}

/// Write `value` so that the texts of two values are the same if and only if
/// [`is_equal`] says so of the values.
fn write_key(value: &Value, key: &mut String) {
    match value {
        Value::Number(number) => {
            let number = Decimal::of(number);
            let sign = if number.is_negative { "-" } else { "" };
            key.push_str(&format!("{sign}{}e{}", number.digits, number.exponent));
        }
        Value::Array(items) => {
            key.push('[');
            for item in items {
                write_key(item, key);
                key.push(',');
            }
            key.push(']');
        }
        Value::Object(fields) => {
            // Another crate can make serde_json keep the order of the text.
            let mut fields: Vec<_> = fields.iter().collect();
            fields.sort_unstable_by_key(|(name, _)| *name);
            key.push('{');
            for (name, value) in fields {
                key.push_str(&format!("{name:?}:"));
                write_key(value, key);
                key.push(',');
            }
            key.push('}');
        }
        other => key.push_str(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problems(schema: &Value, value: &Value) -> Vec<String> {
        super::problems(schema, value, false)
    }
    use serde_json::json;

    #[test]
    fn every_keyword_is_checked() {
        // Schema, values that fit, values that do not.
        let cases = [
            (
                json!({"type": "integer"}),
                json!([1, 1.0, -3]),
                json!([1.5, "1", null]),
            ),
            (
                json!({"type": ["string", "null"]}),
                json!(["a", null]),
                json!([1]),
            ),
            (
                json!({"enum": [1, "a", null]}),
                json!([1.0, "a", null]),
                json!([2, "b"]),
            ),
            (
                json!({"const": {"a": [1]}}),
                json!([{"a": [1.0]}]),
                json!([{"a": [2]}, {}]),
            ),
            (
                json!({"minimum": 1, "maximum": 2.5}),
                json!([1, 2.5, "x"]),
                json!([0.9, 3]),
            ),
            (
                json!({"exclusiveMinimum": 1, "exclusiveMaximum": 3}),
                json!([2]),
                json!([1, 3]),
            ),
            (
                json!({"minimum": 9007199254740993i64}),
                json!([9007199254740993i64]),
                json!([9007199254740992i64]),
            ),
            (json!({"multipleOf": 0.1}), json!([0.3, 2]), json!([0.35])),
            (
                json!({"multipleOf": 3}),
                json!([9, -3, 6.0]),
                json!([10, 1.5]),
            ),
            (
                json!({"minLength": 2, "maxLength": 3}),
                json!(["äö", 1]),
                json!(["ä", "abcd"]),
            ),
            (json!({"pattern": "^a+$"}), json!(["aa"]), json!(["b"])),
            (
                json!({"minItems": 1, "maxItems": 2}),
                json!([[1]]),
                json!([[], [1, 2, 3]]),
            ),
            (
                json!({"uniqueItems": true}),
                json!([[1, 2]]),
                json!([[1, 1.0]]),
            ),
            (
                json!({"items": {"type": "string"}}),
                json!([["a"], []]),
                json!([["a", 1]]),
            ),
            (
                json!({"prefixItems": [{"type": "string"}], "items": false}),
                json!([["a"]]),
                json!([[1], ["a", "b"]]),
            ),
            (
                json!({"properties": {"a": {"type": "string"}}, "required": ["a"]}),
                json!([{"a": "x", "b": 1}]),
                json!([{}, {"a": 1}]),
            ),
            (
                json!({"properties": {"a": true}, "additionalProperties": false}),
                json!([{"a": 1}, {}]),
                json!([{"b": 1}]),
            ),
            (
                json!({"additionalProperties": {"type": "number"}}),
                json!([{"x": 1}]),
                json!([{"x": "1"}]),
            ),
            (
                json!({"minProperties": 1, "maxProperties": 1}),
                json!([{"a": 1}]),
                json!([{}, {"a": 1, "b": 2}]),
            ),
            (
                json!({"anyOf": [{"type": "string"}, {"minimum": 5}]}),
                json!(["a", 5]),
                json!([4]),
            ),
            (
                json!({"oneOf": [{"type": "integer"}, {"minimum": 5}]}),
                json!([1, 5.5]),
                json!([6, 0.5]),
            ),
            (
                json!({"allOf": [{"type": "integer"}, {"minimum": 5}]}),
                json!([5]),
                json!([4, 5.5]),
            ),
            (json!({"not": {"type": "string"}}), json!([1]), json!(["a"])),
            // Both a reference and what stands beside it count.
            (
                json!({"$defs": {"n": {"type": "integer"}}, "$ref": "#/$defs/n", "minimum": 1}),
                json!([1]),
                json!([0, "a"]),
            ),
            (
                json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                    "additionalProperties": false}),
                json!([{"next": {"next": {}}}]),
                json!([{"next": {"next": {"x": 1}}}]),
            ),
        ];
        for (schema, good, bad) in cases {
            check(&schema).unwrap_or_else(|error| panic!("{schema}: {error}"));
            for value in good.as_array().unwrap() {
                let found = problems(&schema, value);
                assert!(found.is_empty(), "{schema} refused {value}: {found:?}");
            }
            for value in bad.as_array().unwrap() {
                assert!(
                    !problems(&schema, value).is_empty(),
                    "{schema} took {value}"
                );
            }
        }
    }

    #[test]
    fn formats_are_checked() {
        for (format, good, bad) in [
            ("date-time", "2026-01-31T10:00:00Z", "2026-01-31"),
            ("date", "2026-01-31", "2026-02-31"),
            ("time", "10:00:00Z", "25:00:00Z"),
            ("duration", "P1DT2H", "PT"),
            ("email", "a@b.org", "a b@c"),
            ("hostname", "a-b.org", "-a.org"),
            ("ipv4", "127.0.0.1", "256.0.0.1"),
            ("ipv6", "::1", ":1"),
            ("uuid", "67e55044-10b1-426f-9247-bb680e5fe0c8", "67e55044"),
            ("uri", "https://a.org/x", "/x"),
        ] {
            let schema = json!({"format": format});
            check(&schema).unwrap();
            assert!(problems(&schema, &json!(good)).is_empty(), "{format}");
            assert!(!problems(&schema, &json!(bad)).is_empty(), "{format}");
            assert!(problems(&schema, &json!(5)).is_empty(), "{format}");
        }
        let small = json!({"type": "integer", "format": "uint8"});
        assert!(problems(&small, &json!(255)).is_empty());
        assert!(!problems(&small, &json!(256)).is_empty());
    }

    #[test]
    fn what_cannot_be_checked_is_refused() {
        for (schema, at) in [
            (json!({"properties": {"a": {"if": {}}}}), "/properties/a/if"),
            (json!({"patternProperties": {}}), "/patternProperties"),
            (json!({"items": {"nullable": true}}), "/items/nullable"),
            (
                json!({"$defs": {"unused": {"contains": {}}}}),
                "/$defs/unused/contains",
            ),
            (json!({"items": {"$id": "x"}}), "/items/$id"),
            (json!({"format": "color"}), "color"),
            (json!({"pattern": "(?=a)"}), "/pattern"),
            (json!({"type": "str"}), "/type"),
            (json!({"enum": []}), "/enum"),
            (json!({"minLength": "1"}), "/minLength"),
            (json!({"multipleOf": 0}), "/multipleOf"),
            (json!({"items": [{}]}), "prefixItems"),
            (json!({"properties": {"a": "string"}}), "/properties/a"),
            (json!("string"), "the top level"),
            (
                json!({"$ref": "https://example.org/schema.json"}),
                "https://example.org",
            ),
            (json!({"$ref": "#/$defs/none"}), "#/$defs/none"),
            // A target outside of the usual places is a schema as well.
            (
                json!({"$ref": "#/default", "default": {"if": {}}}),
                "/$ref/if",
            ),
            (json!({"$ref": "#"}), "$ref"),
            (
                json!({"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/b"}]},
                                 "b": {"not": {"$ref": "#/$defs/a"}}}}),
                "$ref",
            ),
        ] {
            let error = check(&schema).expect_err(&schema.to_string());
            assert!(error.contains(at), "{schema}: {error}");
        }
    }

    #[test]
    fn problems_say_where_they_are() {
        let schema = json!({
            "type": "object",
            "properties": {"items": {"type": "array", "items": {
                "type": "object",
                "properties": {"qty": {"type": "integer"}},
                "required": ["qty", "sku"],
            }}},
        });
        let found = problems(&schema, &json!({"items": [{"qty": "2"}]}));
        assert_eq!(
            found,
            [
                "/items/0: the property \"sku\" is missing",
                "/items/0/qty: must be of type integer"
            ]
        );
        let many: Vec<Value> = vec![json!({}); 100];
        assert_eq!(
            problems(&schema, &json!({"items": many})).len(),
            MAX_PROBLEMS
        );
    }

    #[test]
    fn numbers_are_compared_as_they_are_written() {
        let number = |text: &str| serde_json::from_str::<Value>(text).unwrap();
        for (step, good, bad) in [
            ("0.01", "12345678.9", "12345678.905"),
            ("0.01", "5000000.01", "5000000.005"),
            ("1", "1000000000", "1000000000.5"),
            ("1", "1e300", "1e-20"),
            ("0.25", "8.75", "8.75000000000001"),
            ("0.5", "1e308", "0.3"),
            ("3", "3e20", "1e20"),
            ("1e-300", "1e300", "1e-301"),
            ("18446744073709551615", "0", "18446744073709551614"),
        ] {
            let schema = json!({"multipleOf": number(step)});
            assert!(problems(&schema, &number(good)).is_empty(), "{good} {step}");
            assert!(!problems(&schema, &number(bad)).is_empty(), "{bad} {step}");
        }
        let ascending = [
            "-1e300",
            "-20",
            "-3.5",
            "-3",
            "-1e-300",
            "0",
            "1e-300",
            "0.09",
            "0.1",
            "9",
            "10",
            "9007199254740992.0",
            "9007199254740993",
            "18446744073709551615",
            "1e20",
        ];
        for (index, text) in ascending.iter().enumerate() {
            let a = Decimal::of(number(text).as_number().unwrap());
            for (other_index, other) in ascending.iter().enumerate() {
                let b = Decimal::of(number(other).as_number().unwrap());
                assert_eq!(a.compare(&b), index.cmp(&other_index), "{text} {other}");
                assert_eq!(a == b, index == other_index, "{text} {other}");
            }
        }
        assert!(is_equal(&number("-0.0"), &number("0")));
        assert!(is_equal(&number("100"), &number("1.0e2")));
    }

    #[test]
    fn number_formats_hold_for_every_way_to_write_a_number() {
        let fits = |format: &str, text: &str| {
            let schema = json!({"format": format});
            check(&schema).unwrap();
            problems(&schema, &serde_json::from_str(text).unwrap()).is_empty()
        };
        for (format, good, bad) in [
            ("uint8", ["0", "255.0"], ["256.0", "-1.0"]),
            ("int8", ["-128", "127.0"], ["-129.0", "1.5"]),
            (
                "int64",
                ["-9223372036854775808", "9223372036854775807"],
                ["9223372036854775808", "1e19"],
            ),
            ("uint64", ["18446744073709551615", "1e19"], ["1e20", "-1"]),
        ] {
            for text in good {
                assert!(fits(format, text), "{format} {text}");
            }
            for text in bad {
                assert!(!fits(format, text), "{format} {text}");
            }
        }
    }

    #[test]
    fn formats_refuse_what_lenient_parsers_take() {
        for (format, bad) in [
            ("date-time", "2026-01-31 10:00:00Z"),
            ("uri", "https://a.org/a b"),
            ("uri", "https://a.org/\n"),
            ("uri", "https://a.org/<x>"),
            ("email", "a..b@x"),
            ("email", ".a@x.org"),
            ("email", "a@x..org"),
            ("email", "a@b@x.org"),
        ] {
            let found = problems(&json!({ "format": format }), &json!(bad));
            assert!(!found.is_empty(), "{format} {bad:?}");
        }
        let plus = json!("a.b+c@x-y.org");
        assert!(problems(&json!({"format": "email"}), &plus).is_empty());
    }

    #[test]
    fn unique_items_are_unique_as_json() {
        let unique = |items: Value| problems(&json!({"uniqueItems": true}), &items).is_empty();
        for same in [
            json!([1, 2, 1.0]),
            json!([{"a": 1, "b": [2]}, {"b": [2.0], "a": 1}]),
            json!(["a", "a"]),
        ] {
            assert!(!unique(same.clone()), "{same}");
        }
        for different in [
            json!([1, "1", true, "true", null, "null", [1], [[1]], {"a": 1}]),
            json!([["a", "b"], ["a,b"], ["a\",\"b"]]),
            json!([{"a": 1, "b": 2}, {"a": {"b": 2}}, {"a:1,b": 2}]),
        ] {
            assert!(unique(different.clone()), "{different}");
        }
    }

    /// Recursion through several options, of which the value must try all.
    fn expression() -> Value {
        let unary = |name: &str| {
            json!({"type": "object", "additionalProperties": false, "required": ["op", "arg"],
                   "properties": {"op": {"const": name}, "arg": {"$ref": "#/$defs/e"}}})
        };
        json!({"$ref": "#/$defs/e", "$defs": {"e": {"anyOf": [
            unary("neg"), unary("not"), unary("abs"),
            {"type": "object", "additionalProperties": false, "required": ["op", "value"],
             "properties": {"op": {"const": "num"}, "value": {"type": "number"}}},
        ]}}})
    }

    fn nested(depth: usize, leaf: Value) -> Value {
        (0..depth).fold(leaf, |inner, _| json!({"op": "abs", "arg": inner}))
    }

    #[test]
    fn recursive_options_do_not_multiply_the_work() {
        let schema = expression();
        check(&schema).unwrap();
        // Tried one by one, this would be 3^100 visits.
        let good = nested(100, json!({"op": "num", "value": 1}));
        assert!(problems(&schema, &good).is_empty());
        let bad = nested(100, json!({"op": "num", "value": "x"}));
        let found = problems(&schema, &bad);
        assert_eq!(found.len(), 1);
        let near = problems(&schema, &json!({"op": "num", "value": "x"}));
        assert!(
            near[0].contains("/value: must be of type number"),
            "{near:?}"
        );
    }

    #[test]
    fn reports_are_short_whatever_the_answer_and_schema_are() {
        let long = "ä".repeat(100_000);
        let schema = json!({"additionalProperties": {"enum": [long]}});
        let mut answer = Map::new();
        for index in 0..50 {
            answer.insert(format!("{long}{index}"), 1.into());
        }
        let found = problems(&schema, &answer.into());
        assert_eq!(found.len(), MAX_PROBLEMS);
        assert!(found.iter().all(|problem| problem.len() < MAX_LENGTH + 10));
        let closed = json!({"additionalProperties": false});
        let many: Map<_, _> = (0..50).map(|n| (n.to_string(), 1.into())).collect();
        assert_eq!(problems(&closed, &many.into()).len(), MAX_PROBLEMS);
    }

    #[test]
    fn names_that_the_schema_does_not_have_can_be_hidden() {
        let schema = json!({"properties": {"a": {"additionalProperties": {"type": "integer"}}},
                            "additionalProperties": false});
        let answer = json!({"secret": 1, "a": {"private": "x"}});
        let shown = problems(&schema, &answer).join(" ");
        assert!(
            shown.contains("/secret") && shown.contains("/a/private"),
            "{shown}"
        );
        let hidden = super::problems(&schema, &answer, true);
        assert_eq!(hidden.len(), 2);
        let hidden = hidden.join(" ");
        assert!(
            !hidden.contains("secret") && !hidden.contains("private"),
            "{hidden}"
        );
        assert!(hidden.contains("/a/("), "{hidden}");
    }

    /// Runs with half the stack of a Tokio thread, as callers need some of it too.
    /// An overflow would end the process.
    fn on_a_small_stack(work: impl FnOnce() + Send + 'static) {
        let thread = std::thread::Builder::new().stack_size(1024 * 1024);
        thread.spawn(work).unwrap().join().unwrap();
    }

    #[test]
    fn no_depth_overflows_the_stack() {
        // `links` schemas apply to each level of the value.
        let schema = |links: usize| {
            let mut defs = Map::new();
            for link in 1..links {
                let next = json!({"allOf": [{"$ref": format!("#/$defs/d{link}")}]});
                defs.insert(format!("d{}", link - 1), next);
            }
            let last = json!({"properties": {"next": {"$ref": "#/$defs/d0"}}});
            defs.insert(format!("d{}", links - 1), last);
            json!({"$ref": "#/$defs/d0", "$defs": defs})
        };
        let answer = |depth: usize| -> Value {
            let text = format!("{}null{}", "{\"next\":".repeat(depth), "}".repeat(depth));
            serde_json::from_str(&text).unwrap()
        };
        on_a_small_stack(move || {
            check(&schema(1)).unwrap();
            assert!(problems(&schema(1), &answer(126)).is_empty());
            check(&schema(20)).unwrap();
            assert!(problems(&schema(20), &answer(8)).is_empty());
            let found = problems(&schema(20), &answer(126));
            assert!(found[0].contains("too deeply"), "{found:?}");
            // Also where a failure would be a success.
            let not = json!({"not": schema(20), "$defs": schema(20)["$defs"]});
            assert!(problems(&not, &answer(126))[0].contains("too deeply"));
            let error = check(&schema(5_000)).unwrap_err();
            assert!(error.contains("too many schemas"), "{error}");
        });
    }
}
