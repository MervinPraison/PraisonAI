//! Which schemas OpenAI's strict mode takes.
//!
//! Rules: <https://developers.openai.com/api/docs/guides/structured-outputs>.
//! Azure's are tighter:
//! <https://learn.microsoft.com/azure/ai-foundry/openai/how-to/structured-outputs>.

use serde_json::Value;

use super::schema::children;

/// In all of a schema.
struct Limits {
    properties: usize,
    nesting: usize,
}

/// The characters of all names, enum values and constants.
const MAX_CHARACTERS: usize = 120_000;
const MAX_ENUM_VALUES: usize = 1_000;

const FORMATS: [&str; 9] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
];

#[derive(Default)]
struct Count {
    properties: usize,
    characters: usize,
    enum_values: usize,
}

/// Whether `schema` can be sent with `strict: true`. When in doubt it cannot:
/// a refused request is worse than an answer that only the agent checks.
///
/// `at_openai`: other servers get only what Azure takes, too.
pub(super) fn is_strict(schema: &Value, at_openai: bool) -> bool {
    let limits = if at_openai {
        Limits {
            properties: 5_000,
            nesting: 10,
        }
    } else {
        Limits {
            properties: 100,
            nesting: 5,
        }
    };
    let mut count = Count::default();
    schema.get("type").is_some_and(|kind| kind == "object")
        && schema.get("anyOf").is_none()
        && fits(schema, 0, at_openai, &limits, &mut count)
        && count.properties <= limits.properties
        && count.characters <= MAX_CHARACTERS
        && count.enum_values <= MAX_ENUM_VALUES
}

fn fits(node: &Value, depth: usize, at_openai: bool, limits: &Limits, count: &mut Count) -> bool {
    let Some(fields) = node.as_object() else {
        return false;
    };
    if depth > limits.nesting {
        return false;
    }
    for (keyword, value) in fields {
        let is_known = match keyword.as_str() {
            "type"
            | "anyOf"
            | "properties"
            | "required"
            | "additionalProperties"
            | "items"
            | "$defs"
            | "definitions"
            | "title"
            | "description"
            | "const" => true,
            "enum" => {
                let values = value.as_array().map_or(&[][..], Vec::as_slice);
                let characters: usize = values.iter().map(length).sum();
                count.enum_values += values.len();
                count.characters += characters;
                values.len() <= 250 || characters <= 15_000
            }
            // Nothing may stand beside it.
            "$ref" => fields.len() == 1,
            "$schema" => depth == 0,
            "format" => at_openai && value.as_str().is_some_and(|name| FORMATS.contains(&name)),
            "pattern" | "minLength" | "maxLength" | "minimum" | "maximum" | "exclusiveMinimum"
            | "exclusiveMaximum" | "multipleOf" | "minItems" | "maxItems" => at_openai,
            _ => false,
        };
        if !is_known {
            return false;
        }
    }
    if !["type", "anyOf", "$ref"]
        .iter()
        .any(|k| fields.contains_key(*k))
    {
        return false;
    }
    count.characters += fields.get("const").map_or(0, length);
    for names in ["$defs", "definitions"] {
        let names = fields.get(names).and_then(Value::as_object);
        count.characters += names.map_or(0, |names| names.keys().map(String::len).sum());
    }

    let is = |kind: &str| match fields.get("type") {
        Some(Value::Array(kinds)) => kinds.iter().any(|one| one == kind),
        one => one.is_some_and(|one| one == kind),
    };
    if is("object") || fields.contains_key("properties") {
        let Some(Value::Object(properties)) = fields.get("properties") else {
            return false;
        };
        count.properties += properties.len();
        count.characters += properties.keys().map(String::len).sum::<usize>();
        let required = fields.get("required").and_then(Value::as_array);
        let required = required.map_or(&[][..], Vec::as_slice);
        // All of them, and nothing else.
        let all_required = required.len() == properties.len()
            && (properties.keys()).all(|name| required.iter().any(|r| r == name));
        if !all_required || fields.get("additionalProperties") != Some(&Value::Bool(false)) {
            return false;
        }
    }
    if is("array") && !fields.contains_key("items") {
        return false;
    }
    children(node)
        .into_iter()
        .filter(|(path, _)| path != "additionalProperties")
        .all(|(path, child)| {
            // Only going into the value is nesting.
            let deeper = path == "items" || path.starts_with("properties/");
            fits(child, depth + usize::from(deeper), at_openai, limits, count)
        })
}

fn length(value: &Value) -> usize {
    value
        .as_str()
        .map_or_else(|| value.to_string().len(), str::len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn object(properties: Value) -> Value {
        let required: Vec<_> = properties.as_object().unwrap().keys().cloned().collect();
        json!({"type": "object", "properties": properties, "required": required,
               "additionalProperties": false})
    }

    #[test]
    fn schemas_that_follow_the_rules_are_strict() {
        for schema in [
            object(json!({"a": {"type": ["string", "null"], "description": "x"}})),
            object(
                json!({"a": {"type": "array", "items": object(json!({"b": {"type": "null"}}))}}),
            ),
            object(json!({"next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}})),
        ] {
            assert!(
                is_strict(&schema, true) && is_strict(&schema, false),
                "{schema}"
            );
        }
        // OpenAI takes these, Azure does not.
        for field in [
            json!({"type": "string", "format": "date"}),
            json!({"type": "integer", "minimum": 1}),
        ] {
            let schema = object(json!({ "a": field }));
            assert!(
                is_strict(&schema, true) && !is_strict(&schema, false),
                "{schema}"
            );
        }
    }

    #[test]
    fn anything_else_is_not() {
        let mut deep = json!({"type": "string"});
        for _ in 0..11 {
            deep = object(json!({ "a": deep }));
        }
        let mut open = object(json!({"a": {"type": "string"}}));
        open["additionalProperties"] = json!(true);
        let mut optional = object(json!({"a": {"type": "string"}}));
        optional["required"] = json!([]);
        let mut unknown = optional.clone();
        unknown["required"] = json!(["a", "ghost"]);
        let mut any = object(json!({}));
        any["anyOf"] = json!([{"type": "object"}]);
        let values: Vec<_> = (0..1001).map(|n| n.to_string()).collect();
        for schema in [
            deep,
            open,
            optional,
            unknown,
            any,
            json!({"type": "array", "items": {"type": "string"}}),
            json!({"type": "object"}),
            object(json!({"a": true})),
            object(json!({"a": {}})),
            object(json!({"a": {"type": "array"}})),
            object(json!({"a": {"type": "object"}})),
            object(json!({"a": {"type": "string", "default": "x"}})),
            object(json!({"a": {"$ref": "#", "description": "x"}})),
            object(json!({"a": {"oneOf": [{"type": "string"}]}})),
            object(json!({"a": {"type": "integer", "format": "uint32"}})),
            object(json!({"a": {"type": "string", "enum": values}})),
        ] {
            assert!(!is_strict(&schema, true), "{schema}");
        }
    }
}
