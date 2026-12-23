//! Parameter Resolver
//!
//! Unified parameter resolution following precedence rules:
//! Instance > Config > Dict > Array > String > Bool > Default

use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;

use crate::presets;

pub use super::parse_utils::{detect_url_scheme, is_path_like};

// =============================================================================
// Array Modes
// =============================================================================

/// Array parsing modes for parameter resolution
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArrayMode {
    /// Return list as-is (e.g., hooks)
    #[default]
    Passthrough,
    /// List of source paths/URLs
    Sources,
    /// Sources + optional config dict at end
    SourcesWithConfig,
    /// [preset, {overrides}]
    PresetOverride,
    /// Single item treated as scalar, else list
    SingleOrList,
    /// List of step names (workflow context/routing)
    StepNames,
}

// =============================================================================
// Resolved Value
// =============================================================================

/// Result of parameter resolution
#[derive(Debug, Clone)]
pub enum ResolvedValue {
    /// No value (disabled or unset)
    None,
    /// Boolean value
    Bool(bool),
    /// String value
    String(String),
    /// List of strings
    List(Vec<String>),
    /// Dictionary/object value
    Dict(HashMap<String, serde_json::Value>),
    /// JSON value (for complex configs)
    Json(serde_json::Value),
}

impl ResolvedValue {
    /// Check if value is none/disabled
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Check if value is enabled (not none)
    pub fn is_some(&self) -> bool {
        !self.is_none()
    }

    /// Get as bool
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Get as string
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Get as list
    pub fn as_list(&self) -> Option<&[String]> {
        match self {
            Self::List(l) => Some(l),
            _ => None,
        }
    }

    /// Convert to JSON value
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            Self::None => serde_json::Value::Null,
            Self::Bool(b) => serde_json::Value::Bool(*b),
            Self::String(s) => serde_json::Value::String(s.clone()),
            Self::List(l) => serde_json::json!(l),
            Self::Dict(d) => serde_json::json!(d),
            Self::Json(v) => v.clone(),
        }
    }
}

impl Default for ResolvedValue {
    fn default() -> Self {
        Self::None
    }
}

// =============================================================================
// Resolution Options
// =============================================================================

/// Options for parameter resolution
#[derive(Debug, Clone, Default)]
pub struct ResolveOptions {
    /// Parameter name (for error messages)
    pub param_name: String,
    /// Valid presets
    pub presets: HashMap<String, serde_json::Value>,
    /// URL schemes mapping
    pub url_schemes: HashMap<String, String>,
    /// Array handling mode
    pub array_mode: ArrayMode,
    /// String handling mode
    pub string_mode: Option<StringMode>,
    /// Default value
    pub default: Option<ResolvedValue>,
}

/// String handling modes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringMode {
    /// Treat path-like strings as sources
    PathAsSource,
    /// Treat string as LLM model name
    LlmModel,
    /// Treat string as LLM prompt
    LlmPrompt,
}

// =============================================================================
// Main Resolver Function
// =============================================================================

/// Resolve a parameter value following precedence rules
///
/// Precedence: Instance > Config > Array > Dict > String > Bool > Default
///
/// This cannot fail. A value that does not fit `options`, such as an unknown
/// preset with overrides or a list of mixed types, is returned as it was given,
/// so that nothing is lost and the config it is for can refuse it.
pub fn resolve(value: &serde_json::Value, options: &ResolveOptions) -> ResolvedValue {
    // 1. None/null -> Default
    if value.is_null() {
        return options.default.clone().unwrap_or(ResolvedValue::None);
    }

    // 2. Array handling
    if let Some(arr) = value.as_array() {
        return resolve_array(arr, options);
    }

    // 3. Dict/Object handling
    if let Some(obj) = value.as_object() {
        let dict: HashMap<String, serde_json::Value> = obj
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        return ResolvedValue::Dict(dict);
    }

    // 4. String handling
    if let Some(s) = value.as_str() {
        return resolve_string(s, options);
    }

    // 5. Bool handling
    if let Some(b) = value.as_bool() {
        if b {
            // True -> return default config or true
            return options.default.clone().unwrap_or(ResolvedValue::Bool(true));
        } else {
            // False -> disabled
            return ResolvedValue::None;
        }
    }

    // 6. Number or other -> wrap as JSON
    ResolvedValue::Json(value.clone())
}

/// Resolve array value based on array_mode
fn resolve_array(arr: &[Value], options: &ResolveOptions) -> ResolvedValue {
    // Empty array -> disabled
    let Some(first) = arr.first() else {
        return ResolvedValue::None;
    };
    let as_given = || ResolvedValue::Json(Value::Array(arr.to_vec()));
    let resolved = match options.array_mode {
        ArrayMode::Passthrough => None,
        ArrayMode::Sources | ArrayMode::StepNames => strings(arr).map(ResolvedValue::List),
        ArrayMode::SourcesWithConfig => sources_with_config(arr),
        ArrayMode::SingleOrList if arr.len() == 1 => Some(resolve(first, options)),
        ArrayMode::SingleOrList => strings(arr).map(ResolvedValue::List),
        ArrayMode::PresetOverride => preset_with_overrides(arr, options),
    };
    resolved.unwrap_or_else(as_given)
}

/// The items as strings, or `None` if one is something else.
fn strings<'a>(items: impl IntoIterator<Item = &'a Value>) -> Option<Vec<String>> {
    items.into_iter().map(|v| v.as_str().map(String::from)).collect()
}

/// Sources, and config maps among them
fn sources_with_config(arr: &[Value]) -> Option<ResolvedValue> {
    let (maps, sources): (Vec<_>, Vec<_>) = arr.iter().partition(|v| v.is_object());
    let sources = strings(sources)?;
    if maps.is_empty() {
        return Some(ResolvedValue::List(sources));
    }
    let mut config: HashMap<String, Value> =
        maps.into_iter().filter_map(Value::as_object).flat_map(|map| map.clone()).collect();
    config.insert("sources".to_string(), json!(sources));
    Some(ResolvedValue::Dict(config))
}

/// Two names of one setting of a parameter: in its presets, and in the config
/// that they are for. A config with both cannot be read, so an override replaces
/// either.
fn same_setting(param_name: &str) -> Option<[&'static str; 2]> {
    match param_name {
        "execution" => Some(["max_iter", "max_iterations"]),
        "web" => Some(["provider", "search_provider"]),
        _ => None,
    }
}

/// `[preset]` or `[preset, {overrides}]`
fn preset_with_overrides(arr: &[Value], options: &ResolveOptions) -> Option<ResolvedValue> {
    match arr {
        [Value::String(name)] => Some(resolve_string(name, options)),
        [Value::String(name), Value::Object(overrides)] => {
            // Also merges with what a string alone stands for, e.g. a model name.
            let mut config = match resolve_string(name, options).to_json() {
                Value::Object(config) => config,
                _ => return None,
            };
            if let Some(names) = same_setting(&options.param_name) {
                if names.iter().any(|name| overrides.contains_key(*name)) {
                    names.iter().for_each(|name| drop(config.remove(*name)));
                }
            }
            config.extend(overrides.clone());
            Some(ResolvedValue::Dict(config.into_iter().collect()))
        }
        _ => None,
    }
}

/// Resolve string value
fn resolve_string(s: &str, options: &ResolveOptions) -> ResolvedValue {
    // Check for URL
    if let Some(scheme) = detect_url_scheme(s) {
        if let Some(backend) = options.url_schemes.get(&scheme) {
            let mut config = HashMap::new();
            config.insert("backend".to_string(), serde_json::json!(backend));
            config.insert("url".to_string(), serde_json::json!(s));
            return ResolvedValue::Dict(config);
        }
    }

    // Check for preset, as `presets` does: case and separators do not count
    let key = presets::preset_key(s);
    for (preset_name, preset_value) in &options.presets {
        if presets::preset_key(preset_name) == key {
            return ResolvedValue::Json(preset_value.clone());
        }
    }

    // Handle string modes
    if let Some(mode) = options.string_mode {
        match mode {
            StringMode::PathAsSource => {
                if is_path_like(s) {
                    return ResolvedValue::List(vec![s.to_string()]);
                }
            }
            StringMode::LlmModel => {
                let mut config = HashMap::new();
                config.insert("llm".to_string(), serde_json::json!(s));
                return ResolvedValue::Dict(config);
            }
            StringMode::LlmPrompt => {
                let mut config = HashMap::new();
                config.insert("llm_validator".to_string(), serde_json::json!(s));
                return ResolvedValue::Dict(config);
            }
        }
    }

    // Return as string
    ResolvedValue::String(s.to_string())
}

// =============================================================================
// Convenience Resolver Functions
// =============================================================================

/// The presets of [`crate::presets`] as JSON, by name.
pub(super) fn preset_values<T: Serialize>(
    presets: &HashMap<&'static str, T>,
) -> HashMap<String, Value> {
    presets.iter().map(|(name, preset)| (name.to_string(), json!(preset))).collect()
}

fn options_for<T: Serialize>(
    param_name: &str,
    array_mode: ArrayMode,
    presets: &HashMap<&'static str, T>,
) -> ResolveOptions {
    ResolveOptions {
        param_name: param_name.to_string(),
        array_mode,
        presets: preset_values(presets),
        ..Default::default()
    }
}

/// Options for a parameter without presets
fn plain_options(param_name: &str, array_mode: ArrayMode) -> ResolveOptions {
    options_for(param_name, array_mode, &HashMap::<&'static str, Value>::new())
}

/// Resolve memory parameter
pub fn resolve_memory(value: &Value) -> ResolvedValue {
    let mut options =
        options_for("memory", ArrayMode::SingleOrList, &presets::MEMORY_PRESETS);
    options.presets.extend([
        ("default".to_string(), json!({"enabled": true})),
        ("long_term".to_string(), json!({"enabled": true, "use_long_term": true})),
    ]);
    options.url_schemes = presets::MEMORY_URL_SCHEMES
        .iter()
        .map(|(scheme, backend)| (scheme.trim_end_matches("://").to_string(), backend.to_string()))
        .collect();
    resolve(value, &options)
}

/// Resolve knowledge parameter
pub fn resolve_knowledge(value: &Value) -> ResolvedValue {
    let mut options =
        options_for("knowledge", ArrayMode::SourcesWithConfig, &presets::KNOWLEDGE_PRESETS);
    options.string_mode = Some(StringMode::PathAsSource);
    resolve(value, &options)
}

/// Resolve output parameter
pub fn resolve_output(value: &Value) -> ResolvedValue {
    let mut options =
        options_for("output", ArrayMode::PresetOverride, &presets::OUTPUT_PRESETS);
    options.presets.insert("markdown".to_string(), json!({"markdown": true}));
    resolve(value, &options)
}

/// Resolve execution parameter
pub fn resolve_execution(value: &Value) -> ResolvedValue {
    resolve(value, &options_for("execution", ArrayMode::PresetOverride, &presets::EXECUTION_PRESETS))
}

/// Resolve planning parameter
pub fn resolve_planning(value: &Value) -> ResolvedValue {
    let mut options =
        options_for("planning", ArrayMode::PresetOverride, &presets::PLANNING_PRESETS);
    options.string_mode = Some(StringMode::LlmModel);
    resolve(value, &options)
}

/// Resolve reflection parameter
pub fn resolve_reflection(value: &Value) -> ResolvedValue {
    resolve(value, &options_for("reflection", ArrayMode::PresetOverride, &presets::REFLECTION_PRESETS))
}

/// Resolve context parameter: a preset, or a list of step names
pub fn resolve_context(value: &Value) -> ResolvedValue {
    resolve(value, &options_for("context", ArrayMode::StepNames, &presets::CONTEXT_PRESETS))
}

/// Resolve routing parameter
pub fn resolve_routing(value: &Value) -> ResolvedValue {
    resolve(value, &plain_options("routing", ArrayMode::StepNames))
}

/// Resolve hooks parameter
pub fn resolve_hooks(value: &Value) -> ResolvedValue {
    resolve(value, &plain_options("hooks", ArrayMode::Passthrough))
}

/// Resolve guardrails parameter
pub fn resolve_guardrails(value: &Value) -> ResolvedValue {
    let mut options =
        options_for("guardrails", ArrayMode::PresetOverride, &presets::GUARDRAIL_PRESETS);
    options.string_mode = Some(StringMode::LlmPrompt);
    resolve(value, &options)
}

/// Resolve web parameter
pub fn resolve_web(value: &Value) -> ResolvedValue {
    resolve(value, &options_for("web", ArrayMode::PresetOverride, &presets::WEB_PRESETS))
}

/// Resolve autonomy parameter
pub fn resolve_autonomy(value: &Value) -> ResolvedValue {
    let mut options =
        options_for("autonomy", ArrayMode::PresetOverride, &presets::AUTONOMY_PRESETS);
    for (alias, name) in [("full", "full_auto"), ("limited", "auto_edit")] {
        if let Some(preset) = options.presets.get(name).cloned() {
            options.presets.insert(alias.to_string(), preset);
        }
    }
    resolve(value, &options)
}

/// Resolve caching parameter
pub fn resolve_caching(value: &Value) -> ResolvedValue {
    resolve(value, &options_for("caching", ArrayMode::Passthrough, &presets::CACHING_PRESETS))
}

/// Resolve skills parameter
pub fn resolve_skills(value: &Value) -> ResolvedValue {
    let mut options = plain_options("skills", ArrayMode::Sources);
    options.string_mode = Some(StringMode::PathAsSource);
    resolve(value, &options)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_null() {
        let options = ResolveOptions::default();
        let result = resolve(&serde_json::Value::Null, &options);
        assert!(result.is_none());
    }

    #[test]
    fn test_resolve_bool_true() {
        let options = ResolveOptions {
            default: Some(ResolvedValue::Dict(HashMap::new())),
            ..Default::default()
        };
        let result = resolve(&serde_json::json!(true), &options);
        assert!(result.is_some());
    }

    #[test]
    fn test_resolve_bool_false() {
        let options = ResolveOptions::default();
        let result = resolve(&serde_json::json!(false), &options);
        assert!(result.is_none());
    }

    #[test]
    fn test_resolve_string() {
        let options = ResolveOptions::default();
        let result = resolve(&serde_json::json!("test"), &options);
        assert_eq!(result.as_str(), Some("test"));
    }

    #[test]
    fn test_resolve_array_passthrough() {
        let options = ResolveOptions {
            array_mode: ArrayMode::Passthrough,
            ..Default::default()
        };
        let result = resolve(&serde_json::json!(["a", "b", "c"]), &options);
        assert!(matches!(result, ResolvedValue::Json(_)));
    }

    #[test]
    fn test_resolve_array_sources() {
        let options = ResolveOptions {
            array_mode: ArrayMode::Sources,
            ..Default::default()
        };
        let result = resolve(&serde_json::json!(["file1.txt", "file2.txt"]), &options);
        assert_eq!(result.as_list(), Some(&["file1.txt".to_string(), "file2.txt".to_string()][..]));
    }

    #[test]
    fn test_detect_url_scheme() {
        assert_eq!(detect_url_scheme("postgresql://localhost/db"), Some("postgresql".to_string()));
        assert_eq!(detect_url_scheme("redis://localhost:6379"), Some("redis".to_string()));
        assert_eq!(detect_url_scheme("not a url"), None);
    }

    #[test]
    fn test_is_path_like() {
        assert!(is_path_like("./data.txt"));
        assert!(is_path_like("../file.pdf"));
        assert!(is_path_like("/absolute/path.json"));
        assert!(is_path_like("docs/"));
        assert!(!is_path_like("verbose"));
    }

    #[test]
    fn test_resolve_memory_url() {
        let result = resolve_memory(&serde_json::json!("postgresql://localhost/db"));
        if let ResolvedValue::Dict(d) = result {
            assert_eq!(d.get("backend").and_then(|v| v.as_str()), Some("postgres"));
        } else {
            panic!("Expected Dict");
        }
    }

    #[test]
    fn lists_of_mixed_types_are_returned_as_given() {
        for value in [json!(["a.md", 3]), json!(["a.md", {"k": 1}, 3])] {
            assert_eq!(resolve_knowledge(&value).to_json(), value);
        }
        let with_config = resolve_knowledge(&json!(["a.md", {"rerank": true}])).to_json();
        assert_eq!(with_config, json!({"rerank": true, "sources": ["a.md"]}));
        let model = resolve_planning(&json!(["gpt-x", {"read_only": true}])).to_json();
        assert_eq!(model, json!({"llm": "gpt-x", "read_only": true}));
    }

    /// "read-only" used to be taken for the name of a model, which lost the
    /// restriction.
    #[test]
    fn preset_names_ignore_separators_as_in_presets() {
        for name in ["read-only", " Read Only ", "READ_ONLY"] {
            let planning = resolve_planning(&json!(name)).to_json();
            assert_eq!(planning["read_only"], true, "{name}: {planning}");
        }
        let guardrails = resolve_guardrails(&json!(["pii-safe", {"max_retries": 1}])).to_json();
        assert_eq!(guardrails["policies"][0], "pii:redact");
        let model = resolve_planning(&json!("gpt-6-luna")).to_json();
        assert_eq!(model, json!({"llm": "gpt-6-luna"}));
    }

    /// What a preset says must arrive in the config that it is for.
    #[test]
    fn resolved_presets_can_be_read_as_configs() {
        use crate::config::*;
        fn read<T: serde::de::DeserializeOwned>(value: ResolvedValue) -> T {
            serde_json::from_value(value.to_json()).unwrap()
        }
        let memory: MemoryConfig = read(resolve_memory(&json!("sqlite")));
        assert_eq!(memory.provider, "sqlite");
        let execution: ExecutionConfig = read(resolve_execution(&json!("fast")));
        assert_eq!(execution.max_iterations, 5);
        let web: WebConfig = read(resolve_web(&json!("tavily")));
        assert_eq!(web.search_provider, WebSearchProvider::Tavily);
    }

    /// Reading the config used to fail with "duplicate field".
    #[test]
    fn an_override_replaces_the_preset_under_either_name() {
        use crate::config::{ExecutionConfig, WebConfig, WebSearchProvider};
        for name in ["max_iter", "max_iterations"] {
            let value = resolve_execution(&json!(["fast", {name: 7}])).to_json();
            assert_eq!(value["timeout_secs"], 60, "the rest of the preset stays");
            let execution: ExecutionConfig = serde_json::from_value(value).unwrap();
            assert_eq!(execution.max_iterations, 7, "{name}");
        }
        for name in ["provider", "search_provider"] {
            let value = resolve_web(&json!(["tavily", {name: "bing"}])).to_json();
            let web: WebConfig = serde_json::from_value(value).unwrap();
            assert_eq!(web.search_provider, WebSearchProvider::Bing, "{name}");
            assert_eq!(web.max_results, 10);
        }
    }

    #[test]
    fn settings_that_only_share_a_name_elsewhere_are_kept() {
        let mut options = plain_options("mine", ArrayMode::PresetOverride);
        let preset = json!({"provider": "openai", "search_provider": "tavily"});
        options.presets.insert("both".to_string(), preset);
        let value = resolve(&json!(["both", {"provider": "groq"}]), &options).to_json();
        assert_eq!(value, json!({"provider": "groq", "search_provider": "tavily"}));
    }

    #[test]
    fn test_resolve_output_preset() {
        let result = resolve_output(&serde_json::json!("silent"));
        if let ResolvedValue::Json(v) = result {
            assert_eq!(v.get("verbose").and_then(|v| v.as_bool()), Some(false));
        } else {
            panic!("Expected Json");
        }
    }
}
