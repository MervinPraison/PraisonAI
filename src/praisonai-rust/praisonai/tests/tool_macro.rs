//! `#[tool]` end to end: what it generates must compile, describe itself and
//! run. Deliberately without importing `serde_json` or `async_trait` traits
//! into the tools' scope.

use std::collections::{BTreeMap, HashMap};

use praisonai::{tool, Tool, ToolRegistry};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Look something up.
///
/// Second paragraph.
#[tool]
fn lookup(query: String) -> String {
    format!("found {query}")
}

#[tool(description = "No arguments")]
async fn ping() -> &'static str {
    "pong"
}

#[tool(description = "x")]
async fn fallible(ok: bool) -> praisonai::Result<i64> {
    if ok {
        Ok(7)
    } else {
        Err(praisonai::Error::config("typed"))
    }
}

#[tool]
fn string_error() -> Result<(), String> {
    Err("disk full".into())
}

#[tool]
fn anyhow_error() -> anyhow::Result<u8> {
    Err(anyhow::anyhow!("root cause").context("while reading"))
}

type Outcome = Result<u8, OnlySerialize>;

#[derive(Serialize)]
enum OnlySerialize {
    NoSpace,
}

#[tool]
fn serialize_error() -> Outcome {
    Err(OnlySerialize::NoSpace)
}

#[tool]
fn borrowed(
    text: &str,
    items: &[i32],
    point: &Point,
    note: Option<&str>,
    at: Option<&Point>,
    more: Option<&[u8]>,
) -> String {
    format!(
        "{text} {} {} {note:?} {:?} {more:?}",
        items.len(),
        point.x,
        at.map(|p| p.x)
    )
}

#[derive(Debug, Clone, Deserialize)]
struct Point {
    x: i32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Unit {
    Celsius,
}

#[allow(clippy::too_many_arguments)]
#[tool]
fn types(
    int: i64,
    unsigned: u8,
    big: i128,
    float: f32,
    flag: bool,
    list: Vec<Vec<String>>,
    map: HashMap<String, Option<f64>>,
    sorted: BTreeMap<String, Point>,
    pair: (i32, String),
    fixed: [u8; 2],
    /// Where to look
    place: Point,
    unit: Unit,
    any: Value,
    maybe: std::option::Option<std::vec::Vec<u32>>,
) -> bool {
    let _ = (
        int, unsigned, big, float, list, map, sorted, pair, fixed, place,
    );
    flag && matches!(unit, Unit::Celsius) && any.is_null() && maybe.is_none()
}

/// Names that collide with names in the generated code.
#[tool]
fn args(args: i32, mut result: i32, r#type: i32, self_: Option<i32>) -> i32 {
    result += args + r#type;
    result + self_.unwrap_or(0)
}

#[tool(name = "3d-print", description = "Print")]
pub(crate) fn printer() {}

#[tool]
#[cfg(any())]
fn compiled_out(x: Missing) {}

mod renamed {
    pub use ::praisonai as engine;
    /// Local names must not confuse the generated code.
    #[allow(dead_code)]
    pub struct Result;

    #[allow(clippy::needless_lifetimes)] // a named lifetime must work too
    #[engine::tool(crate = "engine")]
    pub async fn via_reexport<'a>(q: &'a str) -> usize {
        q.len()
    }
}

macro_rules! make_tool {
    ($name:ident, $ty:ty) => {
        #[tool]
        fn $name(value: $ty) -> bool {
            value.is_none()
        }
    };
}
make_tool!(from_macro, Option<u8>);

#[test]
fn schema_describes_every_type() {
    let schema = TypesTool.parameters_schema();
    let string = json!({"type": "string"});
    assert_eq!(
        schema["properties"],
        json!({
            "int": {"type": "integer"},
            "unsigned": {"type": "integer", "minimum": 0},
            "big": {"type": "integer"},
            "float": {"type": "number"},
            "flag": {"type": "boolean"},
            "list": {"type": "array", "items": {"type": "array", "items": string}},
            "map": {"type": "object", "additionalProperties":
                {"anyOf": [{"type": "number"}, {"type": "null"}]}},
            "sorted": {"type": "object", "additionalProperties": {}},
            "pair": {"type": "array", "items": {}, "minItems": 2, "maxItems": 2},
            "fixed": {"type": "array", "items": {"type": "integer", "minimum": 0},
                "minItems": 2, "maxItems": 2},
            "place": {"description": "Where to look"},
            "unit": {},
            "any": {},
            "maybe": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        })
    );
    let required = schema["required"].as_array().unwrap();
    assert_eq!(required.len(), 13);
    assert!(!required.contains(&json!("maybe")));
}

#[test]
fn names_and_descriptions() {
    assert_eq!(LookupTool.name(), "lookup");
    assert_eq!(
        LookupTool.description(),
        "Look something up.\n\nSecond paragraph."
    );
    assert_eq!(StringErrorTool.description(), "Tool: string_error");
    assert_eq!(_3dPrintTool.name(), "3d-print");
    assert_eq!(
        ArgsTool.parameters_schema()["required"],
        json!(["args", "result", "type"])
    );
    assert_eq!(FromMacroTool.parameters_schema()["required"], json!([]));
    assert_eq!(
        PingTool.parameters_schema(),
        json!({"type": "object", "properties": {}, "required": []})
    );
}

#[tokio::test]
async fn tools_run() {
    let run = |tool: &'static dyn Tool, args| async move { tool.execute(args).await.unwrap() };

    assert_eq!(run(&LookupTool, json!({"query": "a"})).await, "found a");
    assert_eq!(run(&PingTool, json!({})).await, "pong");
    assert_eq!(run(&PingTool, Value::Null).await, "pong");
    assert_eq!(run(&FallibleTool, json!({"ok": true})).await, 7);
    assert_eq!(
        run(
            &ArgsTool,
            json!({"args": 1, "result": 2, "type": 4, "self_": null})
        )
        .await,
        7
    );
    assert_eq!(run(&renamed::ViaReexportTool, json!({"q": "abc"})).await, 3);
    assert_eq!(run(&_3dPrintTool, json!({})).await, Value::Null);
    assert_eq!(run(&FromMacroTool, json!({})).await, true);
    assert_eq!(
        run(
            &BorrowedTool,
            json!({"text": "t", "items": [1, 2], "point": {"x": 3}, "note": "n", "more": [9]})
        )
        .await,
        "t 2 3 Some(\"n\") None Some([9])"
    );
    assert_eq!(
        run(
            &TypesTool,
            json!({
                "int": -1, "unsigned": 1, "big": 5, "float": 2, "flag": true, "list": [["a"]],
                "map": {"k": null}, "sorted": {"p": {"x": 1}}, "pair": [1, "b"],
                "fixed": [1, 2], "place": {"x": 1}, "unit": "celsius", "any": null
            })
        )
        .await,
        true
    );
    // The function itself is still there.
    assert_eq!(lookup("b".into()), "found b");
}

#[tokio::test]
async fn an_err_is_a_failed_call() {
    let mut registry = ToolRegistry::new();
    registry.try_register(FallibleTool).unwrap();
    registry.try_register(StringErrorTool).unwrap();
    registry.try_register(AnyhowErrorTool).unwrap();
    registry.try_register(SerializeErrorTool).unwrap();

    for (name, args, expected) in [
        ("fallible", json!({"ok": false}), "Config error: typed"),
        ("string_error", json!({}), "Tool error: disk full"),
        (
            "anyhow_error",
            json!({}),
            "Tool error: while reading: root cause",
        ),
        ("serialize_error", json!({}), "Tool error: \"NoSpace\""),
    ] {
        let result = registry.execute(name, args).await.unwrap();
        assert!(
            !result.success,
            "{name} reported success: {:?}",
            result.value
        );
        assert_eq!(result.error.as_deref(), Some(expected));
    }
    let error = FallibleTool
        .execute(json!({"ok": false}))
        .await
        .unwrap_err();
    assert!(
        matches!(error, praisonai::Error::Config(_)),
        "type was lost"
    );
}

#[tokio::test]
async fn argument_errors_name_the_parameter() {
    for (args, expected) in [
        (json!({}), "missing required argument `query`"),
        (json!({"query": 3}), "invalid argument `query`"),
        (json!({"query": null}), "invalid argument `query`"),
        (json!([1]), "must be a JSON object, got an array"),
        (json!("{}"), "must be a JSON object, got a string"),
    ] {
        let error = LookupTool.execute(args).await.unwrap_err();
        assert!(matches!(error, praisonai::Error::Tool(_)));
        assert!(error.to_string().contains(expected), "{error}");
    }
    let error = FromMacroTool
        .execute(json!({"value": 300}))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("`value`"), "{error}");
}

/// Expansion must not depend on how many parameters there are.
#[allow(clippy::too_many_arguments)]
#[tool]
#[rustfmt::skip]
fn many(
    a0: u8, a1: u8, a2: u8, a3: u8, a4: u8, a5: u8, a6: u8, a7: u8, a8: u8, a9: u8,
    b0: u8, b1: u8, b2: u8, b3: u8, b4: u8, b5: u8, b6: u8, b7: u8, b8: u8, b9: u8,
    c0: u8, c1: u8, c2: u8, c3: u8, c4: u8, c5: u8, c6: u8, c7: u8, c8: u8, c9: u8,
    d0: u8, d1: u8, d2: u8, d3: u8, d4: u8, d5: u8, d6: u8, d7: u8, d8: u8, d9: u8,
) {
    let _ = (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
    let _ = (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9);
    let _ = (c0, c1, c2, c3, c4, c5, c6, c7, c8, c9);
    let _ = (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9);
}

/// Hygiene: names in the user's scope that the expansion must not pick up.
mod shadowing {
    #![deny(missing_docs, unused_qualifications)]
    #![allow(dead_code, non_camel_case_types)]
    pub struct Vec;
    pub struct String;
    pub struct Value;
    pub struct Error;
    pub fn required() {}
    pub fn optional() {}

    #[praisonai::tool]
    pub fn output(name: &str, ty: Option<&[u8]>, support: bool) -> usize {
        name.len() + ty.map_or(0, <[u8]>::len) + usize::from(support)
    }
}

/// Functions named like the variables of the expansion.
mod same_names {
    #[praisonai::tool]
    pub async fn __praisonai_args(value: i32) -> i32 {
        value + 1
    }

    #[praisonai::tool]
    pub fn __praisonai_arg_0(__praisonai_args: i32, value: i32) -> i32 {
        __praisonai_args - value
    }
}

#[tokio::test]
async fn a_tool_may_be_named_like_a_variable_of_the_expansion() {
    let args = json!({"value": 1});
    assert_eq!(
        same_names::PraisonaiArgsTool.execute(args).await.unwrap(),
        2
    );
    let args = json!({"__praisonai_args": 5, "value": 2});
    assert_eq!(
        same_names::PraisonaiArg0Tool.execute(args).await.unwrap(),
        3
    );
}

#[tokio::test]
async fn shadowed_names_do_not_reach_the_expansion() {
    let args = json!({"name": "ab", "ty": [1], "support": true});
    assert_eq!(shadowing::OutputTool.execute(args).await.unwrap(), 4);
    assert_eq!(
        ManyTool.parameters_schema()["required"]
            .as_array()
            .unwrap()
            .len(),
        40
    );
}
