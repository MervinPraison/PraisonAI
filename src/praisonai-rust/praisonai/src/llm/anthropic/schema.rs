//! What Claude's structured outputs take of JSON Schema.
//!
//! A schema is changed only where every answer to the new one is an answer to
//! the old one too. Anything else that the API would refuse, or ignore, is an
//! error here that names the place.
//! See <https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules>.

use std::collections::HashSet;

use serde_json::{Map, Value};

use super::refused;
use crate::error::LlmFailure;

const ANNOTATIONS: &[&str] = &[
    "$schema",
    "$id",
    "$comment",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
];

const STRING_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// The schema as the API takes it, or why it does not.
pub(super) fn for_claude(schema: &Value) -> Result<Value, LlmFailure> {
    check_references(schema, schema, &mut vec!["#"], &mut HashSet::new())?;
    convert(schema, schema, "#")
}

fn unusable(at: &str, why: &str) -> LlmFailure {
    refused(format!(
        "Claude cannot be held to this output schema: at {at}, {why}"
    ))
}

/// Names in `$ref` have to lead somewhere, and not in a circle.
fn check_references<'a>(
    root: &'a Value,
    schema: &'a Value,
    open: &mut Vec<&'a str>,
    done: &mut HashSet<&'a str>,
) -> Result<(), LlmFailure> {
    let Some(fields) = schema.as_object() else {
        return Ok(());
    };
    for (name, value) in fields {
        match (name.as_str(), value) {
            ("$ref", Value::String(name)) => {
                if open.contains(&name.as_str()) {
                    return Err(unusable(name, "the schema contains itself"));
                }
                if done.contains(name.as_str()) {
                    continue;
                }
                let target = name.strip_prefix('#').filter(|path| path.starts_with('/'));
                let Some(target) = target.and_then(|path| root.pointer(path)) else {
                    return Err(unusable(name, "$ref does not lead to a part of the schema"));
                };
                open.push(name);
                check_references(root, target, open, done)?;
                open.pop();
                done.insert(name);
            }
            ("properties" | "$defs" | "definitions", Value::Object(parts)) => {
                for part in parts.values() {
                    check_references(root, part, open, done)?;
                }
            }
            ("anyOf" | "allOf" | "oneOf", Value::Array(parts)) => {
                for part in parts {
                    check_references(root, part, open, done)?;
                }
            }
            ("items", part) => check_references(root, part, open, done)?,
            _ => {}
        }
    }
    Ok(())
}

fn convert(root: &Value, schema: &Value, at: &str) -> Result<Value, LlmFailure> {
    let Some(fields) = schema.as_object() else {
        return Err(unusable(at, "a schema has to be a JSON object"));
    };
    let mut new = Map::new();
    for (name, value) in fields {
        let at = format!("{at}/{name}");
        let error = |why: &str| Err(unusable(&at, why));
        let each = |parts: &Value| -> Result<Value, LlmFailure> {
            let Some(parts) = parts.as_array() else {
                return Err(unusable(&at, "there has to be a list"));
            };
            let parts = parts.iter().enumerate();
            parts
                .map(|(i, part)| convert(root, part, &format!("{at}/{i}")))
                .collect()
        };
        let value = match name.as_str() {
            // Lengths are taken but not enforced, as the provider's docs say.
            "type" | "required" | "minLength" | "maxLength" => value.clone(),
            "$ref" => {
                check_combined(root, schema, &at)?;
                value.clone()
            }
            name if ANNOTATIONS.contains(&name) => value.clone(),
            "enum" | "const" => {
                let values = value.as_array().filter(|_| name == "enum");
                let values = values.map_or(std::slice::from_ref(value), Vec::as_slice);
                if values.iter().any(|v| v.is_object() || v.is_array()) {
                    return error("only strings, numbers, booleans and null are supported");
                }
                value.clone()
            }
            "properties" | "$defs" | "definitions" => {
                let Some(parts) = value.as_object() else {
                    return error("there has to be a JSON object");
                };
                let mut converted = Map::new();
                for (key, part) in parts {
                    converted.insert(key.clone(), convert(root, part, &format!("{at}/{key}"))?);
                }
                converted.into()
            }
            "items" => convert(root, value, &at)?,
            "anyOf" => each(value)?,
            "allOf" => {
                check_all_of(value, &at)?;
                check_combined(root, schema, &at)?;
                each(value)?
            }
            "oneOf" => {
                let parts = value.as_array().map_or(&[][..], Vec::as_slice);
                let exclusive = parts.iter().enumerate().all(|(i, part)| {
                    let others = &parts[i + 1..];
                    let excludes = |other| exclude(root, part, other, &mut HashSet::new());
                    others.iter().all(excludes)
                });
                if !exclusive || fields.contains_key("anyOf") {
                    return error("oneOf is not supported. Use anyOf if several may match");
                }
                // No value can match two of them, so this says the same.
                new.insert("anyOf".into(), each(value)?);
                continue;
            }
            "additionalProperties" if *value == Value::Bool(false) => value.clone(),
            "additionalProperties" => {
                return error("only false is supported. List all keys, or use an array of pairs")
            }
            "format" => {
                let format = value.as_str().unwrap_or_default();
                if STRING_FORMATS.contains(&format) {
                    value.clone()
                } else if is_number_format(format) && !types(schema).contains(&"string") {
                    // OpenAPI's. In JSON Schema it has no meaning.
                    continue;
                } else {
                    return error("this format is not supported");
                }
            }
            "pattern" => {
                if value.as_str().is_none_or(has_unsupported_regex) {
                    return error("lookaround, backreferences and \\b are not supported");
                }
                value.clone()
            }
            "minItems" if matches!(value.as_u64(), Some(0 | 1)) => value.clone(),
            "minItems" => return error("only 0 and 1 are supported"),
            _ => return error("this keyword is not supported"),
        };
        new.insert(name.clone(), value);
    }

    let beside_any_of = |name: &str| {
        ANNOTATIONS.contains(&name) || matches!(name, "anyOf" | "$defs" | "definitions")
    };
    if new.contains_key("anyOf") {
        if let Some(name) = new.keys().find(|name| !beside_any_of(name)) {
            let why = format!("{name} beside anyOf is not supported. Move it into the choices");
            return Err(unusable(at, &why));
        }
    }
    if is_open_object(schema) {
        let known = fields.get("properties").and_then(Value::as_object);
        let known = known.filter(|known| !known.is_empty());
        let Some(known) = known else {
            let why = "the object lists no keys, so it would always be empty";
            return Err(unusable(at, why));
        };
        let required = fields.get("required").and_then(Value::as_array);
        let mut required = required.into_iter().flatten().filter_map(Value::as_str);
        if let Some(name) = required.find(|name| !known.contains_key(*name)) {
            let why = format!("{name:?} is required but not in properties");
            return Err(unusable(at, &why));
        }
        // Demanded by the API. An answer without other keys is still right.
        new.insert("additionalProperties".into(), false.into());
    }
    Ok(new.into())
}

fn check_all_of(parts: &Value, at: &str) -> Result<(), LlmFailure> {
    let parts = parts.as_array().map_or(&[][..], Vec::as_slice);
    let nests = |part: &Value| {
        ["$ref", "anyOf", "allOf", "oneOf"]
            .iter()
            .any(|k| part.get(k).is_some())
    };
    if parts.len() > 1 && parts.iter().any(nests) {
        let why = "allOf of several schemas cannot have $ref, anyOf, allOf or oneOf in them";
        return Err(unusable(at, why));
    }
    let mut kinds = parts.iter().map(types).filter(|kinds| !kinds.is_empty());
    let first = kinds.next();
    if kinds.any(|kinds| Some(kinds) != first) {
        return Err(unusable(at, "the schemas have different types"));
    }
    Ok(())
}

/// Several schemas that hold for the same object cannot be closed: each would
/// forbid the keys of the others.
fn check_combined(root: &Value, schema: &Value, at: &str) -> Result<(), LlmFailure> {
    let mut own = Vec::new();
    if is_object(schema) {
        own.push(schema);
    }
    let parts = schema.get("allOf").and_then(Value::as_array);
    let parts = parts.into_iter().flatten().chain(referenced(root, schema));
    let groups = std::iter::once(own).chain(parts.map(|part| {
        let mut found = Vec::new();
        find_objects(root, part, &mut HashSet::new(), &mut found);
        found
    }));
    let groups: Vec<_> = groups.filter(|objects| !objects.is_empty()).collect();
    if groups.len() > 1 && groups.iter().flatten().any(|object| is_open_object(object)) {
        return Err(unusable(at, "write the combined objects as one"));
    }
    Ok(())
}

/// All objects that `schema` can stand for. Each part is visited once, however
/// many references lead to it.
fn find_objects<'a>(
    root: &'a Value,
    schema: &'a Value,
    seen: &mut HashSet<*const Value>,
    found: &mut Vec<&'a Value>,
) {
    if !seen.insert(schema) {
        return;
    }
    if is_object(schema) {
        found.push(schema);
    }
    let choices = ["anyOf", "allOf", "oneOf"].into_iter();
    let choices = choices.filter_map(|name| schema.get(name)?.as_array());
    for part in choices.flatten().chain(referenced(root, schema)) {
        find_objects(root, part, seen, found);
    }
}

fn is_object(schema: &Value) -> bool {
    let has = |name: &str| schema.get(name).is_some();
    types(schema).contains(&"object") || has("properties") || has("required")
}

/// Whether this is an object that does not say if it may have other keys.
fn is_open_object(schema: &Value) -> bool {
    is_object(schema) && schema.get("additionalProperties").is_none()
}

fn referenced<'a>(root: &'a Value, schema: &Value) -> Option<&'a Value> {
    root.pointer(schema.get("$ref")?.as_str()?.strip_prefix('#')?)
}

/// What `$ref` stands for. Ends, because references are not circular.
fn target<'a>(root: &'a Value, mut schema: &'a Value) -> &'a Value {
    while let Some(next) = referenced(root, schema) {
        schema = next;
    }
    schema
}

fn types(schema: &Value) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(name)) => vec![name],
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// Whether it is certain that no value matches both schemas.
///
/// `seen` has the pairs that were looked at. They need no second look: one pair
/// that excludes each other settles it for all that lead to it.
fn exclude(
    root: &Value,
    a: &Value,
    b: &Value,
    seen: &mut HashSet<(*const Value, *const Value)>,
) -> bool {
    let (a, b) = (target(root, a), target(root, b));
    if !seen.insert((a, b)) {
        return false;
    }
    if let (Some(a), Some(b)) = (values(a), values(b)) {
        let same = |a: &Value, b: &Value| match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => a == b,
        };
        return !a.iter().any(|a| b.iter().any(|b| same(a, b)));
    }
    let (kinds_a, kinds_b) = (types(a), types(b));
    if kinds_a.is_empty() || kinds_b.is_empty() {
        return false;
    }
    let number = |kind: &str| matches!(kind, "integer" | "number");
    let overlap = |a: &str, b: &str| a == b || (number(a) && number(b));
    if !(kinds_a.iter()).any(|a| kinds_b.iter().any(|b| overlap(a, b))) {
        return true;
    }
    // Objects that are told apart by a key that both must have.
    let object = |kinds: &[&str]| kinds == ["object"];
    let required = |schema: &Value, key: &str| {
        let keys = schema.get("required").and_then(Value::as_array);
        keys.is_some_and(|keys| keys.iter().any(|k| k == key))
    };
    let (Some(in_a), Some(in_b)) = (properties(a), properties(b)) else {
        return false;
    };
    object(&kinds_a)
        && object(&kinds_b)
        && in_a.iter().any(|(key, a_value)| {
            let b_value = in_b
                .get(key)
                .filter(|_| required(a, key) && required(b, key));
            b_value.is_some_and(|b_value| exclude(root, a_value, b_value, seen))
        })
}

fn properties(schema: &Value) -> Option<&Map<String, Value>> {
    schema.get("properties")?.as_object()
}

/// The only values that a schema allows, if it lists them.
fn values(schema: &Value) -> Option<&[Value]> {
    match schema.get("const") {
        Some(value) => Some(std::slice::from_ref(value)),
        None => schema.get("enum")?.as_array().map(Vec::as_slice),
    }
}

/// `int32`, `uint8`, `float` and the like.
fn is_number_format(format: &str) -> bool {
    let size = format.trim_start_matches('u').strip_prefix("int");
    size.is_some_and(|size| size.chars().all(|c| c.is_ascii_digit()))
        || matches!(format, "float" | "double")
}

fn has_unsupported_regex(pattern: &str) -> bool {
    let mut rest = pattern;
    while let Some(at) = rest.find(['\\', '(']) {
        let (escape, after) = (rest[at..].starts_with('\\'), &rest[at + 1..]);
        if escape {
            if after.starts_with(['b', 'B', '1', '2', '3', '4', '5', '6', '7', '8', '9']) {
                return true;
            }
            let escaped = after.chars().next().map_or(0, char::len_utf8);
            rest = &after[escaped..];
        } else {
            if ["?=", "?!", "?<=", "?<!"]
                .iter()
                .any(|look| after.starts_with(look))
            {
                return true;
            }
            rest = after;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[track_caller]
    fn refuses(schema: Value, at: &str) {
        let error = for_claude(&schema).expect_err("should be refused");
        assert_eq!(error.kind, crate::error::LlmErrorKind::InvalidRequest);
        assert!(error.message.contains(&format!("at {at},")), "{error:?}");
    }

    /// An object with one property.
    fn with(property: Value) -> Value {
        with_key("x", property)
    }

    fn with_key(key: &str, property: Value) -> Value {
        json!({"type": "object", "properties": {key: property}, "required": [key]})
    }

    #[test]
    fn supported_schemas_are_sent_as_they_are() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "T", "description": "d",
            "type": "object",
            "properties": {
                "s": {"type": ["string", "null"], "minLength": 1, "pattern": "^a\\d+\\\\b$"},
                "e": {"enum": ["a", 1, true, null]},
                "d": {"type": "string", "format": "date-time", "default": "x"},
                "l": {"type": "array", "items": {"$ref": "#/$defs/P"}, "minItems": 1},
                "o": {"anyOf": [{"$ref": "#/$defs/P"}, {"type": "null"}], "default": null},
                "r": {"allOf": [{"$ref": "#/$defs/P"}], "description": "one"},
                // Names of properties are not keywords.
                "minimum": {"type": "integer"}, "$ref": {"type": "string"},
            },
            "required": ["s"],
            "additionalProperties": false,
            "$defs": {"P": {"type": "object", "properties": {"n": {"type": "number"}},
                            "additionalProperties": false}},
        });
        assert_eq!(for_claude(&schema).unwrap(), schema);
    }

    /// Each level refers twice to the next: 2^64 ways through few definitions.
    #[test]
    fn shared_references_are_followed_once() {
        let levels = |name: &str, level: &dyn Fn(Value) -> Value| {
            let mut defs = Map::new();
            defs.insert(format!("{name}0"), json!({"type": "string"}));
            for n in 1..=64 {
                let below = json!({"$ref": format!("#/$defs/{name}{}", n - 1)});
                defs.insert(format!("{name}{n}"), level(below));
            }
            defs
        };
        let choices = levels("S", &|below| json!({"anyOf": [below, below]}));
        let schema = json!({"allOf": [{"$ref": "#/$defs/S64"}], "$defs": choices});
        assert!(for_claude(&schema).is_ok());

        let pair = |below: Value| {
            json!({"type": "object", "properties": {"l": below, "r": below},
                   "required": ["l", "r"], "additionalProperties": false})
        };
        let mut defs = levels("A", &pair);
        defs.extend(levels("B", &pair));
        let either = json!([{"$ref": "#/$defs/A64"}, {"$ref": "#/$defs/B64"}]);
        refuses(json!({"oneOf": either, "$defs": defs}), "#/oneOf");
    }

    #[test]
    fn objects_are_closed_at_every_depth() {
        let schema = json!({
            "type": "object",
            "properties": {"a": {"type": "array", "items": with(json!({"type": "string"}))}},
            "$defs": {"D": with(json!({"type": "integer"}))},
        });
        let sent = for_claude(&schema).unwrap();
        for at in ["", "/properties/a/items", "/$defs/D"] {
            let part = sent.pointer(at).unwrap();
            assert_eq!(part["additionalProperties"], false, "{at}");
        }
    }

    #[test]
    fn what_cannot_be_enforced_is_refused_with_its_place() {
        for (keyword, value) in [
            ("minimum", json!(0)),
            ("exclusiveMaximum", json!(9)),
            ("multipleOf", json!(2)),
            ("maxItems", json!(3)),
            ("uniqueItems", json!(true)),
            ("minItems", json!(2)),
            ("not", json!({})),
            ("if", json!({})),
            ("patternProperties", json!({})),
            ("nullable", json!(true)),
            ("format", json!("regex")),
            ("pattern", json!("(?=a)")),
            ("pattern", json!("(a)\\1")),
            ("pattern", json!("\\bword")),
            ("const", json!({"a": 1})),
            ("enum", json!([["a"]])),
            ("items", json!(true)),
        ] {
            let property = json!({"type": "string", keyword: value});
            refuses(with(property), &format!("#/properties/x/{keyword}"));
        }
        refuses(json!(true), "#");
        // Free keys, which would silently come back empty.
        refuses(with(json!({"type": "object"})), "#/properties/x");
        let map = json!({"type": "object", "additionalProperties": {"type": "string"}});
        refuses(with(map), "#/properties/x/additionalProperties");
        let missing = json!({"type": "object", "properties": {"a": {}}, "required": ["b"]});
        refuses(missing, "#");
        let beside = json!({"type": "string", "anyOf": [{"minLength": 1}]});
        refuses(with(beside), "#/properties/x");
    }

    #[test]
    fn references_must_be_local_and_not_circular() {
        let recursive = json!({
            "type": "object",
            "properties": {"tree": {"$ref": "#/$defs/N"}},
            "$defs": {"N": {"type": "object", "properties": {
                "next": {"anyOf": [{"$ref": "#/$defs/N"}, {"type": "null"}]}}}},
        });
        refuses(recursive, "#/$defs/N");
        refuses(with(json!({"$ref": "#"})), "#");
        refuses(with(json!({"$ref": "http://x/y"})), "http://x/y");
        refuses(with(json!({"$ref": "#/$defs/None"})), "#/$defs/None");
    }

    #[test]
    fn one_of_becomes_any_of_only_if_the_choices_exclude_each_other() {
        let tagged = |tag: &str| {
            json!({"type": "object", "properties": {"kind": {"const": tag}, "v": {"type": "string"}},
                   "required": ["kind"], "additionalProperties": false})
        };
        for choices in [
            json!([{"const": "a"}, {"enum": ["b", "c"]}]),
            json!([{"type": "string"}, {"type": ["integer", "null"]}]),
            json!([tagged("a"), tagged("b"), {"type": "string", "enum": ["c"]}]),
        ] {
            let sent = for_claude(&with(json!({"oneOf": choices, "title": "t"}))).unwrap();
            let expected = json!({"anyOf": choices, "title": "t"});
            assert_eq!(sent["properties"]["x"], expected);
        }
        for choices in [
            json!([{"const": 1}, {"const": 1.0}]),
            json!([{"type": "integer"}, {"type": "number"}]),
            json!([{"type": "string"}, {"minLength": 3}]),
            json!([tagged("a"), tagged("a")]),
        ] {
            refuses(with(json!({ "oneOf": choices })), "#/properties/x/oneOf");
        }
        let optional = json!({"type": "object", "properties": {"kind": {"const": "z"}}});
        let choices = json!({"oneOf": [tagged("a"), optional]});
        refuses(with(choices), "#/properties/x/oneOf");
    }

    #[test]
    fn all_of_is_refused_where_closing_the_objects_would_change_it() {
        let a = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        let b = json!({"type": "object", "properties": {"b": {"type": "string"}}});
        refuses(json!({ "allOf": [a, b] }), "#/allOf");
        let extended = json!({"type": "object", "properties": {"b": {}}, "allOf": [a]});
        refuses(extended, "#/allOf");
        let types = json!({"allOf": [{"type": "string"}, {"type": "integer"}]});
        refuses(types, "#/allOf");
        let nested = json!({"allOf": [{"anyOf": [{"type": "string"}]}, {"type": "string"}]});
        refuses(nested, "#/allOf");
        let choice = json!({"oneOf": [{"const": "a"}, {"const": "b"}]});
        let nested = json!({"allOf": [choice, {"description": "d"}]});
        refuses(with(nested), "#/properties/x/allOf");
    }

    #[test]
    fn objects_that_are_combined_are_refused_unless_all_are_closed() {
        let object = |key: &str| with_key(key, json!({"type": "string"}));
        let closed = |key: &str| {
            let mut object = object(key);
            object["additionalProperties"] = json!(false);
            object
        };
        let beside = |mut object: Value, name: &str, value: Value| {
            object[name] = value;
            object["$defs"] = json!({"B": with_key("b", json!({}))});
            object
        };
        let choice = |name: &str| json!([{name: [object("b"), object("c")]}]);
        refuses(beside(object("a"), "allOf", choice("anyOf")), "#/allOf");
        refuses(beside(object("a"), "allOf", choice("oneOf")), "#/allOf");
        // Closing only the outer one would forbid the key that the inner needs.
        let inner = json!([{"anyOf": [closed("b")]}]);
        refuses(beside(object("a"), "allOf", inner), "#/allOf");
        let reference = json!("#/$defs/B");
        refuses(beside(object("a"), "$ref", reference.clone()), "#/$ref");
        let parts = json!([{"anyOf": [{"$ref": reference}]}]);
        refuses(beside(closed("a"), "allOf", parts), "#/allOf");

        // One object alone, and objects that were closed by their author.
        let alone = json!({"allOf": [{"anyOf": [object("b"), {"type": "null"}]}]});
        assert!(for_claude(&with(alone)).is_ok());
        let same = json!([{"anyOf": [closed("a"), closed("a")]}]);
        assert!(for_claude(&beside(closed("a"), "allOf", same)).is_ok());
    }

    #[test]
    fn number_formats_mean_nothing_and_are_left_out() {
        for format in ["int32", "uint8", "double"] {
            let sent = for_claude(&with(json!({"type": "number", "format": format}))).unwrap();
            assert_eq!(sent["properties"]["x"], json!({"type": "number"}));
        }
        let text = json!({"type": "string", "format": "int32"});
        refuses(with(text), "#/properties/x/format");
    }
}
