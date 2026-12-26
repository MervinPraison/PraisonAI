//! Small helpers for the types that are exchanged as dictionaries.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

/// The fields of a struct, under their names in JSON. Only for structs of which
/// every field can be written as JSON.
pub(crate) fn to_map<T: Serialize>(value: &T) -> HashMap<String, Value> {
    match serde_json::to_value(value) {
        Ok(Value::Object(fields)) => fields.into_iter().collect(),
        _ => HashMap::new(),
    }
}

/// Get current timestamp in seconds since UNIX epoch.
pub(crate) fn current_timestamp() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
