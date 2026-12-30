//! The HTTP headers of the stateless revision, which repeat parts of a request
//! so that proxies can route it without reading the body.

use std::collections::{HashMap, HashSet};

use base64::Engine as _;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;

use super::jsonrpc::META_VERSION;

const PROTOCOL_VERSION: &str = "mcp-protocol-version";
const METHOD: &str = "mcp-method";
const NAME: &str = "mcp-name";
/// In a tool's schema: the parameter goes into the header `Mcp-Param-<value>`.
const ANNOTATION: &str = "x-mcp-header";

/// A tool parameter that is sent as a header too.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ParamHeader {
    header: HeaderName,
    /// Property names from the top of the arguments down to the value
    path: Vec<String>,
}

/// By tool name
pub(super) type ParamHeaders = HashMap<String, Vec<ParamHeader>>;

/// The headers for a message, or `None` when it is not a stateless request.
pub(super) fn for_message(message: &Value, tools: &ParamHeaders) -> Option<HeaderMap> {
    let params = &message["params"];
    let version = params["_meta"][META_VERSION].as_str()?;
    let method = message["method"].as_str()?;
    let mut headers = HeaderMap::new();
    headers.insert(PROTOCOL_VERSION, encode(version));
    headers.insert(METHOD, encode(method));
    let name = match method {
        "tools/call" | "prompts/get" => params["name"].as_str(),
        "resources/read" => params["uri"].as_str(),
        _ => None,
    };
    if let Some(name) = name {
        headers.insert(NAME, encode(name));
    }
    if let ("tools/call", Some(tool)) = (method, name.and_then(|name| tools.get(name))) {
        for ParamHeader { header, path } in tool {
            let value = path
                .iter()
                .try_fold(&params["arguments"], |value, key| value.get(key));
            let text = match value {
                Some(Value::String(text)) => text.clone(),
                Some(value @ (Value::Number(_) | Value::Bool(_))) => value.to_string(),
                _ => continue,
            };
            headers.insert(header.clone(), encode(&text));
        }
    }
    Some(headers)
}

/// The value as it is if a header can hold it, else in base64 with a mark.
fn encode(text: &str) -> HeaderValue {
    let plain = text.bytes().all(|b| matches!(b, b' '..=b'~' | b'\t'))
        && text.trim_matches([' ', '\t']) == text
        && !(text.starts_with("=?base64?") && text.ends_with("?="));
    let value = if plain {
        HeaderValue::from_str(text)
    } else {
        let encoded = base64::engine::general_purpose::STANDARD.encode(text);
        HeaderValue::from_str(&format!("=?base64?{encoded}?="))
    };
    value.unwrap_or_else(|_| HeaderValue::from_static(""))
}

/// Read the header names out of a tool's input schema. An error says why the
/// tool must not be used.
pub(super) fn of_schema(schema: &Value) -> Result<Vec<ParamHeader>, String> {
    let mut found = Vec::new();
    walk(schema, Some(&mut Vec::new()), &mut found)?;
    let mut names = HashSet::new();
    match found.iter().find(|param| !names.insert(&param.header)) {
        Some(twice) => Err(format!("two parameters use the header {}", twice.header)),
        None => Ok(found),
    }
}

/// `path` is `None` where the place in the arguments is not fixed, such as in
/// the items of a list.
fn walk(
    schema: &Value,
    mut path: Option<&mut Vec<String>>,
    found: &mut Vec<ParamHeader>,
) -> Result<(), String> {
    if let Value::Array(schemas) = schema {
        return schemas.iter().try_for_each(|s| walk(s, None, found));
    }
    let Value::Object(object) = schema else {
        return Ok(());
    };
    for (key, value) in object {
        match key.as_str() {
            ANNOTATION => match path.as_deref() {
                Some(path) if !path.is_empty() => found.push(ParamHeader {
                    header: header_name(value, schema)?,
                    path: path.clone(),
                }),
                _ => return Err(format!("{ANNOTATION} at a place without a fixed path")),
            },
            "properties" => {
                for (name, property) in value.as_object().into_iter().flatten() {
                    match path.as_deref_mut() {
                        Some(path) => {
                            path.push(name.clone());
                            walk(property, Some(path), found)?;
                            path.pop();
                        }
                        None => walk(property, None, found)?,
                    }
                }
            }
            // Data, not schemas.
            "const" | "default" | "enum" | "examples" => {}
            _ => walk(value, None, found)?,
        }
    }
    Ok(())
}

fn header_name(value: &Value, schema: &Value) -> Result<HeaderName, String> {
    let types = match &schema["type"] {
        Value::Array(types) => types.as_slice(),
        one => std::slice::from_ref(one),
    };
    let fits = |t: &Value| matches!(t.as_str(), Some("string" | "integer" | "boolean" | "null"));
    if !types.iter().all(fits) {
        return Err(format!(
            "{ANNOTATION} on a parameter of type {}",
            schema["type"]
        ));
    }
    value
        .as_str()
        .filter(|name| !name.is_empty())
        .and_then(|name| HeaderName::from_bytes(format!("mcp-param-{name}").as_bytes()).ok())
        .ok_or_else(|| format!("{ANNOTATION} {value} is not a header name"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn values_are_encoded_as_the_protocol_says() {
        // The examples of the specification.
        for (value, header) in [
            ("us-west1", "us-west1"),
            ("Hello, 世界", "=?base64?SGVsbG8sIOS4lueVjA==?="),
            (" padded ", "=?base64?IHBhZGRlZCA=?="),
            ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
            ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
            ("", ""),
        ] {
            assert_eq!(encode(value), header, "{value:?}");
        }
    }

    #[test]
    fn annotated_parameters_become_headers() {
        let schema = json!({"type": "object", "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "page": {"type": "object", "properties": {
                "size": {"type": ["integer", "null"], "x-mcp-header": "Size"},
                "last": {"type": "boolean", "x-mcp-header": "Last"},
            }},
            // A parameter that only has the name of the annotation.
            "x-mcp-header": {"type": "array", "items": {"type": "string"}},
            "free": {"default": {"x-mcp-header": 1}},
        }});
        let tools = HashMap::from([("t".to_string(), of_schema(&schema).unwrap())]);
        let message = |method: &str, arguments: Value| {
            json!({"method": method, "params": {
                "name": "t", "arguments": arguments,
                "_meta": {META_VERSION: "2026-07-28"},
            }})
        };
        let sent = |message: Value| {
            let headers = for_message(&message, &tools).unwrap();
            let mut headers: Vec<_> = headers
                .iter()
                .map(|(name, value)| format!("{name}: {}", value.to_str().unwrap()))
                .filter(|line| !line.starts_with("mcp-protocol-version: 2026-07-28"))
                .collect();
            headers.sort();
            headers
        };
        let arguments = json!({"region": "eu", "page": {"size": 7, "last": false}});
        assert_eq!(
            sent(message("tools/call", arguments.clone())),
            [
                "mcp-method: tools/call",
                "mcp-name: t",
                "mcp-param-last: false",
                "mcp-param-region: eu",
                "mcp-param-size: 7",
            ]
        );
        // What is missing or null has no header.
        assert_eq!(
            sent(message("tools/call", json!({"page": {"size": null}}))),
            ["mcp-method: tools/call", "mcp-name: t"]
        );
        assert_eq!(
            sent(message("prompts/get", arguments)),
            ["mcp-method: prompts/get", "mcp-name: t"]
        );
        let old = json!({"method": "tools/list", "params": {}});
        assert!(for_message(&old, &tools).is_none());
    }

    #[test]
    fn unusable_annotations_are_refused() {
        let text = json!({"type": "string", "x-mcp-header": "A"});
        for schema in [
            json!({"x-mcp-header": "A", "type": "string"}),
            json!({"properties": {"a": {"type": "number", "x-mcp-header": "A"}}}),
            json!({"properties": {"a": {"x-mcp-header": "A"}}}),
            json!({"properties": {"a": {"type": "string", "x-mcp-header": ""}}}),
            json!({"properties": {"a": {"type": "string", "x-mcp-header": "a b"}}}),
            json!({"properties": {"a": {"type": "string", "x-mcp-header": 1}}}),
            json!({"properties": {"a": text, "b": {"type": "string", "x-mcp-header": "a"}}}),
            json!({"properties": {"a": {"type": "array", "items": text}}}),
            json!({"anyOf": [{"properties": {"a": text}}]}),
            json!({"$defs": {"a": text}}),
        ] {
            assert!(of_schema(&schema).is_err(), "{schema}");
        }
    }
}
