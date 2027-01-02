//! Configuration Loader
//!
//! Precedence, highest first:
//! 1. Explicit parameters
//! 2. Environment variables (only `PRAISONAI_PLUGINS`)
//! 3. Config files, the nearest first: those of the current directory and its
//!    parents, then the user's own in `$PRAISONAI_HOME` or `~/.praisonai`
//! 4. Defaults
//!
//! Files are merged key by key, as in the Python SDK. In each directory the
//! first of these is read: `.praisonai/config.{toml,yaml,yml}`,
//! `praisonai.{toml,yaml,yml}`.
//!
//! A project file can come from a cloned repository, so it cannot choose where
//! the user's credentials are sent: see [`load_config`]. Values such as
//! `${VAR}` are not expanded.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::error::{Error, Result};

// =============================================================================
// Config Types
// =============================================================================

/// Configuration validation error
#[derive(Debug, Clone, thiserror::Error)]
pub enum ConfigValidationError {
    /// Unknown key in config
    #[error("Unknown key '{key}' in section [{section}].{}", did_you_mean(.suggestion))]
    UnknownKey {
        section: String,
        key: String,
        suggestion: Option<String>,
    },
    /// Invalid type
    #[error("Invalid type for [{section}.{key}]: expected {expected}, got {actual}")]
    InvalidType {
        section: String,
        key: String,
        expected: String,
        actual: String,
    },
    /// Multiple errors
    #[error("Config validation failed:\n{}", .0.iter().map(|e| format!("  - {}", e)).collect::<Vec<_>>().join("\n"))]
    Multiple(Vec<ConfigValidationError>),
}

fn did_you_mean(suggestion: &Option<String>) -> String {
    suggestion
        .as_ref()
        .map(|s| format!(" Did you mean '{s}'?"))
        .unwrap_or_default()
}

/// Plugins configuration. Loaded and checked, but not applied: enable plugins
/// with [`crate::plugins::PluginManager`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PluginsConfig {
    /// Whether plugins are enabled (bool, list of names, one name, or
    /// "true"/"false")
    pub enabled: PluginsEnabled,
    /// Whether to auto-discover plugins
    pub auto_discover: bool,
    /// Plugin directories
    pub directories: Vec<String>,
}

impl Default for PluginsConfig {
    fn default() -> Self {
        Self {
            enabled: PluginsEnabled::default(),
            auto_discover: true,
            directories: vec![
                "./.praisonai/plugins/".to_string(),
                "~/.praisonai/plugins/".to_string(),
            ],
        }
    }
}

/// Plugins enabled state
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged, from = "PluginsEnabledInput")]
pub enum PluginsEnabled {
    /// Boolean enabled/disabled
    Bool(bool),
    /// List of specific plugin names
    List(Vec<String>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PluginsEnabledInput {
    Bool(bool),
    List(Vec<String>),
    Text(String),
}

impl From<PluginsEnabledInput> for PluginsEnabled {
    fn from(input: PluginsEnabledInput) -> Self {
        match input {
            PluginsEnabledInput::Bool(b) => Self::Bool(b),
            PluginsEnabledInput::List(names) => Self::List(names),
            PluginsEnabledInput::Text(text) => Self::from_text(&text),
        }
    }
}

impl Default for PluginsEnabled {
    fn default() -> Self {
        Self::Bool(false)
    }
}

impl PluginsEnabled {
    /// Read "true", "false" (or 1/0, yes/no, on/off) or a comma-separated list
    /// of plugin names.
    fn from_text(text: &str) -> Self {
        match text.trim().to_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Self::Bool(true),
            "false" | "0" | "no" | "off" => Self::Bool(false),
            _ => Self::List(
                text.split(',')
                    .map(str::trim)
                    .filter(|name| !name.is_empty())
                    .map(String::from)
                    .collect(),
            ),
        }
    }

    /// Check if plugins are enabled
    pub fn is_enabled(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::List(list) => !list.is_empty(),
        }
    }

    /// Get list of enabled plugins (None if all enabled)
    pub fn get_list(&self) -> Option<&[String]> {
        match self {
            Self::Bool(_) => None,
            Self::List(list) => Some(list),
        }
    }
}

/// Defaults configuration for Agent parameters
///
/// The command `praisonai-rust` follows `model`, `base_url` and `api_key`. The
/// library only loads and checks this section: agents do not read it. Pass what
/// you need to [`AgentBuilder`](crate::AgentBuilder).
///
/// `Debug` output hides what looks secret, at any depth; serialized output
/// contains it.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DefaultsConfig {
    /// Default LLM model
    pub model: Option<String>,
    /// Default base URL
    pub base_url: Option<String>,
    /// Default API key (not recommended in config)
    pub api_key: Option<String>,
    /// Allow delegation
    pub allow_delegation: bool,
    /// Allow code execution
    pub allow_code_execution: bool,
    /// Code execution mode
    pub code_execution_mode: String,
    /// Memory configuration
    pub memory: Option<serde_json::Value>,
    /// Knowledge configuration
    pub knowledge: Option<serde_json::Value>,
    /// Planning configuration
    pub planning: Option<serde_json::Value>,
    /// Reflection configuration
    pub reflection: Option<serde_json::Value>,
    /// Guardrails configuration
    pub guardrails: Option<serde_json::Value>,
    /// Web configuration
    pub web: Option<serde_json::Value>,
    /// Output configuration
    pub output: Option<serde_json::Value>,
    /// Execution configuration
    pub execution: Option<serde_json::Value>,
    /// Caching configuration
    pub caching: Option<serde_json::Value>,
    /// Autonomy configuration
    pub autonomy: Option<serde_json::Value>,
    /// Skills configuration
    pub skills: Option<serde_json::Value>,
    /// Context configuration
    pub context: Option<serde_json::Value>,
    /// Hooks configuration
    pub hooks: Option<serde_json::Value>,
    /// Templates configuration
    pub templates: Option<serde_json::Value>,
}

impl Default for DefaultsConfig {
    fn default() -> Self {
        Self {
            model: None,
            base_url: None,
            api_key: None,
            allow_delegation: false,
            allow_code_execution: false,
            code_execution_mode: "safe".to_string(),
            memory: None,
            knowledge: None,
            planning: None,
            reflection: None,
            guardrails: None,
            web: None,
            output: None,
            execution: None,
            caching: None,
            autonomy: None,
            skills: None,
            context: None,
            hooks: None,
            templates: None,
        }
    }
}

impl std::fmt::Debug for DefaultsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut shown = json!(self);
        crate::trace::redact(&mut shown);
        if self.api_key.is_none() {
            shown["api_key"] = Value::Null;
        }
        write!(f, "DefaultsConfig({shown})")
    }
}

/// Manager configuration for multi-agent workflows. For your own use: teams do
/// not read it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ManagerConfig {
    /// Manager LLM model
    pub llm: Option<String>,
    /// Maximum iterations
    pub max_iter: Option<usize>,
    /// Verbose output
    #[serde(default)]
    pub verbose: bool,
}

/// Session configuration. For your own use: [`Session`](crate::Session) does not
/// read it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionConfig {
    /// Session ID
    pub session_id: Option<String>,
    /// User ID
    pub user_id: Option<String>,
    /// Persist session
    #[serde(default)]
    pub persist: bool,
    /// Session storage path
    pub storage_path: Option<String>,
}

/// AutoRAG configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AutoRagConfig {
    /// Enable AutoRAG
    #[serde(default)]
    pub enabled: bool,
    /// Chunk size
    pub chunk_size: Option<usize>,
    /// Chunk overlap
    pub chunk_overlap: Option<usize>,
    /// Embedding model
    pub embedding_model: Option<String>,
    /// Vector store backend
    pub vector_store: Option<String>,
}

/// Root configuration for PraisonAI
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PraisonConfig {
    /// Plugins configuration
    #[serde(default)]
    pub plugins: PluginsConfig,
    /// Defaults configuration
    #[serde(default)]
    pub defaults: DefaultsConfig,
}

impl PraisonConfig {
    /// Convert to dictionary
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or_default()
    }
}

// =============================================================================
// Config Loading Functions
// =============================================================================

/// Largest config file that is read.
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Keys that a project file may not set, because they decide where the user's
/// credentials go or which code is trusted. The same list as in Python, but also
/// for nested keys such as `defaults.knowledge.embedder.base_url`: files are
/// merged, so one there would get the key that the user's file sets beside it.
const TRUST_KEYS: [(&str, &str); 3] = [
    ("defaults", "base_url"),
    ("defaults", "api_key"),
    ("plugins", "allow_project_plugins"),
];

/// Global config cache
static CONFIG_CACHE: OnceLock<PraisonConfig> = OnceLock::new();

/// The first config file in a directory.
fn config_file_in(dir: &Path, stem: &str) -> Option<PathBuf> {
    ["toml", "yaml", "yml"]
        .iter()
        .map(|extension| dir.join(format!("{stem}.{extension}")))
        .find(|path| path.exists())
}

/// Existing config files, lowest precedence first.
struct ConfigFiles {
    user: Option<PathBuf>,
    /// From the file system root down to the current directory
    project: Vec<PathBuf>,
}

impl ConfigFiles {
    fn find() -> Self {
        let user_dir = std::env::var_os("PRAISONAI_HOME")
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| Some(dirs::home_dir()?.join(".praisonai")));
        Self::find_in(std::env::current_dir().ok().as_deref(), user_dir.as_deref())
    }

    fn find_in(cwd: Option<&Path>, user_dir: Option<&Path>) -> Self {
        let user = user_dir.and_then(|dir| config_file_in(dir, "config"));
        // The home directory is often a parent of the project.
        let real = |path: &Path| path.canonicalize().ok();
        let user_file = user.as_deref().and_then(real);
        let mut project: Vec<PathBuf> = cwd
            .into_iter()
            .flat_map(Path::ancestors)
            .filter_map(|dir| {
                config_file_in(&dir.join(".praisonai"), "config")
                    .or_else(|| config_file_in(dir, "praisonai"))
            })
            .filter(|path| user_file.is_none() || real(path) != user_file)
            .collect();
        project.reverse();
        Self { user, project }
    }

    fn load(&self) -> Result<PraisonConfig> {
        let mut merged = json!({});
        if let Some(path) = &self.user {
            merge(&mut merged, read_config_file(path)?);
        }
        for path in &self.project {
            let mut config = read_config_file(path)?;
            for (section, key) in TRUST_KEYS {
                if config.get_mut(section).is_some_and(|section| remove_key(section, key)) {
                    tracing::warn!(
                        "ignoring {section}.{key} from project file {}: set it in the user \
                         config, ~/.praisonai/config.toml",
                        path.display()
                    );
                }
            }
            merge(&mut merged, config);
        }
        // Other sections belong to the command line tools, which share the file.
        if let Some(sections) = merged.as_object_mut() {
            sections.retain(|name, _| VALID_ROOT_KEYS.contains(&name.as_str()));
        }
        let problem = validate_config(&merged).err();
        let config = serde_json::from_value(merged).map_err(|e| {
            let files: Vec<_> = self.user.iter().chain(&self.project).collect();
            let problem = problem.as_ref().map_or_else(|| expected(&e), |p| p.to_string());
            Error::config(format!("invalid configuration in {files:?}: {problem}"))
        })?;
        if let Some(problem) = problem {
            tracing::warn!("{problem}");
        }
        Ok(config)
    }
}

/// Remove `key` at any depth. Returns whether it was there.
fn remove_key(value: &mut Value, key: &str) -> bool {
    match value {
        Value::Object(fields) => {
            let found = fields.remove(key).is_some();
            fields.values_mut().fold(found, |found, field| remove_key(field, key) | found)
        }
        Value::Array(items) => {
            items.iter_mut().fold(false, |found, item| remove_key(item, key) | found)
        }
        _ => false,
    }
}

/// What a type error expected, without the value it got: that can be a secret.
fn expected(error: &serde_json::Error) -> String {
    let text = error.to_string();
    text.rsplit_once(", expected ")
        .map_or(text.clone(), |(_, expected)| expected.to_string())
}

/// Parse a TOML or YAML file into a map of sections.
fn read_config_file(path: &Path) -> Result<Value> {
    let text = crate::fsutil::read_text_file(path, MAX_CONFIG_BYTES)?;
    let invalid = |e: String| Error::config(format!("{}: {e}", path.display()));
    let parsed: Value = if path.extension().is_some_and(|e| e == "toml") {
        // Not `Display`, which quotes the line, and that can hold a key.
        toml::from_str(&text).map_err(|e: toml::de::Error| {
            let before = e.span().and_then(|span| text.get(..span.start));
            let line = before.map_or(0, |before| before.matches('\n').count()) + 1;
            invalid(format!("line {line}: {}", e.message()))
        })?
    } else {
        crate::fsutil::parse_yaml_last_wins(&text)
            .map_err(|e| invalid(crate::fsutil::yaml_error_message(&e)))?
    };
    match parsed {
        Value::Object(_) => Ok(parsed),
        // An empty YAML document
        Value::Null => Ok(json!({})),
        _ => Err(invalid("expected sections such as `defaults:`".to_string())),
    }
}

/// Put `over` onto `base`. Maps are merged, anything else is replaced.
fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Object(base), Value::Object(over)) => {
            for (key, value) in over {
                merge(base.entry(key).or_insert(Value::Null), value);
            }
        }
        (base, over) => *base = over,
    }
}

/// Read the configuration from the config files now, without the cache of
/// [`get_config`].
///
/// `defaults.base_url`, `defaults.api_key` and `plugins.allow_project_plugins`,
/// also when nested deeper in their section, count only in the user's own file: a project file that sets them is untrusted
/// and they are ignored with a warning. Unknown keys are reported as a warning
/// too, because the files are shared with the Python SDK; use
/// [`validate_config`] to refuse them.
///
/// # Errors
///
/// Fails when a file cannot be read or parsed, or a value has the wrong type.
/// The message names the file. No file at all is fine and gives the defaults.
pub fn load_config() -> Result<PraisonConfig> {
    ConfigFiles::find().load()
}

/// Get the global configuration
///
/// Loads config lazily on first access and caches it. If it cannot be loaded
/// the error is logged and the defaults are used, which leave plugins and code
/// execution off. Call [`load_config`] first to handle that error yourself.
pub fn get_config() -> &'static PraisonConfig {
    CONFIG_CACHE.get_or_init(|| {
        load_config().unwrap_or_else(|e| {
            tracing::error!("using the default configuration: {e}");
            PraisonConfig::default()
        })
    })
}

/// The config file with the highest precedence, if there is any
pub fn get_config_path() -> Option<PathBuf> {
    let ConfigFiles { user, mut project } = ConfigFiles::find();
    project.pop().or(user)
}

/// Get plugins configuration
pub fn get_plugins_config() -> &'static PluginsConfig {
    &get_config().plugins
}

/// Get defaults configuration
pub fn get_defaults_config() -> &'static DefaultsConfig {
    &get_config().defaults
}

/// Get a specific default value
///
/// Supports nested keys like "memory.backend". A key that is not set gives
/// `fallback`; so does a value of another type, with a warning.
pub fn get_default<T: serde::de::DeserializeOwned>(key: &str, fallback: T) -> T {
    default_from(get_defaults_config(), key).unwrap_or(fallback)
}

fn default_from<T: serde::de::DeserializeOwned>(defaults: &DefaultsConfig, key: &str) -> Option<T> {
    let defaults = json!(defaults);
    let value = key.split('.').try_fold(&defaults, |value, part| value.get(part))?;
    if value.is_null() {
        return None;
    }
    parse_default(key, value.clone())
}

fn parse_default<T: serde::de::DeserializeOwned>(key: &str, value: Value) -> Option<T> {
    serde_json::from_value(value)
        .map_err(|e| {
            let expected = expected(&e);
            tracing::warn!("ignoring the configured default for {key}: expected {expected}")
        })
        .ok()
}

/// What `PRAISONAI_PLUGINS` says, or `None` when it is unset or blank.
fn plugins_from_env() -> Option<PluginsEnabled> {
    let text = std::env::var("PRAISONAI_PLUGINS").ok()?;
    (!text.trim().is_empty()).then(|| PluginsEnabled::from_text(&text))
}

/// Check if plugins are enabled via config or env var
pub fn is_plugins_enabled() -> bool {
    match plugins_from_env() {
        Some(enabled) => enabled.is_enabled(),
        None => get_plugins_config().enabled.is_enabled(),
    }
}

/// Get list of enabled plugins (if specific list provided)
///
/// `None` means that there is no list, not that plugins are enabled: check
/// [`is_plugins_enabled`].
pub fn get_enabled_plugins() -> Option<Vec<String>> {
    match plugins_from_env() {
        Some(enabled) => enabled.get_list().map(<[String]>::to_vec),
        None => get_plugins_config().enabled.get_list().map(<[String]>::to_vec),
    }
}

/// Apply config defaults to a parameter if not explicitly set
pub fn apply_config_defaults<T: serde::de::DeserializeOwned + Default>(
    param_name: &str,
    explicit_value: Option<T>,
) -> Option<T> {
    explicit_value.or_else(|| configured(get_defaults_config(), param_name))
}

/// A configured default, unless it says `enabled: false`.
fn configured<T: serde::de::DeserializeOwned>(defaults: &DefaultsConfig, name: &str) -> Option<T> {
    let value: Value = default_from(defaults, name)?;
    if value.get("enabled") == Some(&Value::Bool(false)) {
        return None;
    }
    parse_default(name, value)
}

// =============================================================================
// Config Validation
// =============================================================================

/// Valid root keys
const VALID_ROOT_KEYS: &[&str] = &["plugins", "defaults"];

/// Valid plugins keys
const VALID_PLUGINS_KEYS: &[&str] = &["enabled", "auto_discover", "directories", "allow_project_plugins"];

/// Valid defaults keys. `small_model` and `retry` are used by the Python SDK only.
const VALID_DEFAULTS_KEYS: &[&str] = &[
    "model",
    "small_model",
    "retry",
    "base_url",
    "api_key",
    "allow_delegation",
    "allow_code_execution",
    "code_execution_mode",
    "memory",
    "knowledge",
    "planning",
    "reflection",
    "guardrails",
    "web",
    "output",
    "execution",
    "caching",
    "autonomy",
    "skills",
    "context",
    "hooks",
    "templates",
];

/// The valid key that starts like `key`, or is a typo away from it.
fn suggest_similar_key(key: &str, valid_keys: &[&str]) -> Option<String> {
    let lower = key.to_lowercase();
    let same_start = |valid: &&&str| valid.starts_with(&lower) || lower.starts_with(**valid);
    valid_keys
        .iter()
        .find(same_start)
        .copied()
        .or_else(|| super::parse_utils::suggest_similar(key, valid_keys, 2))
        .map(String::from)
}

/// Check that a config has only known sections and keys, and that their values
/// have the right type.
///
/// In `plugins`, a map under any other name holds that plugin's options.
pub fn validate_config(config: &Value) -> std::result::Result<(), ConfigValidationError> {
    let mut errors = Vec::new();
    match config.as_object() {
        Some(sections) => {
            check_keys(&mut errors, "root", sections, VALID_ROOT_KEYS, |_| false);
            check_section::<PluginsConfig>(&mut errors, config, "plugins", VALID_PLUGINS_KEYS, Value::is_object);
            check_section::<DefaultsConfig>(&mut errors, config, "defaults", VALID_DEFAULTS_KEYS, |_| false);
        }
        None => errors.push(wrong_type("root", "", "a map of sections", config)),
    }
    if errors.len() > 1 {
        return Err(ConfigValidationError::Multiple(errors));
    }
    errors.pop().map_or(Ok(()), Err)
}

fn check_keys(
    errors: &mut Vec<ConfigValidationError>,
    section: &str,
    keys: &Map<String, Value>,
    valid: &[&str],
    also_valid: impl Fn(&Value) -> bool,
) {
    for (key, value) in keys {
        if !valid.contains(&key.as_str()) && !also_valid(value) {
            errors.push(ConfigValidationError::UnknownKey {
                section: section.to_string(),
                key: key.clone(),
                suggestion: suggest_similar_key(key, valid),
            });
        }
    }
}

fn check_section<T: serde::de::DeserializeOwned>(
    errors: &mut Vec<ConfigValidationError>,
    config: &Value,
    section: &str,
    valid: &[&str],
    also_valid: impl Fn(&Value) -> bool,
) {
    let Some(value) = config.get(section) else { return };
    let Some(keys) = value.as_object() else {
        errors.push(wrong_type(section, "", "a map", value));
        return;
    };
    check_keys(errors, section, keys, valid, also_valid);
    // One key at a time, to name the one that is wrong.
    for (key, value) in keys.iter().filter(|(key, _)| valid.contains(&key.as_str())) {
        if let Err(e) = serde_json::from_value::<T>(json!({ key: value })) {
            errors.push(wrong_type(section, key, &expected(&e), value));
        }
    }
}

fn wrong_type(section: &str, key: &str, expected: &str, value: &Value) -> ConfigValidationError {
    let actual = match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "a list",
        Value::Object(_) => "a map",
    };
    ConfigValidationError::InvalidType {
        section: section.to_string(),
        key: key.to_string(),
        expected: expected.to_string(),
        actual: actual.to_string(),
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plugins_enabled_bool() {
        let enabled = PluginsEnabled::Bool(true);
        assert!(enabled.is_enabled());
        assert!(enabled.get_list().is_none());
        
        let disabled = PluginsEnabled::Bool(false);
        assert!(!disabled.is_enabled());
    }

    #[test]
    fn test_plugins_enabled_list() {
        let enabled = PluginsEnabled::List(vec!["plugin1".to_string(), "plugin2".to_string()]);
        assert!(enabled.is_enabled());
        assert_eq!(enabled.get_list().unwrap().len(), 2);
        
        let empty = PluginsEnabled::List(vec![]);
        assert!(!empty.is_enabled());
    }

    #[test]
    fn test_praison_config_default() {
        let config = PraisonConfig::default();
        assert!(!config.plugins.enabled.is_enabled());
        // On, as when the section is read from a file, and as in Python.
        assert!(config.plugins.auto_discover);
    }

    #[test]
    fn test_suggest_similar_key() {
        // Test with exact match (case insensitive)
        let result = suggest_similar_key("model", VALID_DEFAULTS_KEYS);
        assert_eq!(result, Some("model".to_string()));
        
        // Test with prefix match - "mod" should match "model"
        let result2 = suggest_similar_key("mod", VALID_DEFAULTS_KEYS);
        assert_eq!(result2, Some("model".to_string()));
        
        // Test with substring match - "mem" should match "memory"
        let result3 = suggest_similar_key("mem", VALID_DEFAULTS_KEYS);
        assert_eq!(result3, Some("memory".to_string()));
        
        // Test with completely different word - should return None
        let result4 = suggest_similar_key("xyzabc", VALID_DEFAULTS_KEYS);
        assert!(result4.is_none());
    }

    #[test]
    fn test_validate_config_valid() {
        let config = serde_json::json!({
            "plugins": {
                "enabled": true
            },
            "defaults": {
                "model": "gpt-4o"
            }
        });
        
        assert!(validate_config(&config).is_ok());
    }

    #[test]
    fn test_validate_config_invalid_key() {
        let config = serde_json::json!({
            "plugins": {
                "enabeld": true  // typo
            }
        });
        
        let result = validate_config(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_defaults_config() {
        let defaults = DefaultsConfig {
            model: Some("gpt-4o".to_string()),
            allow_delegation: true,
            ..Default::default()
        };
        
        assert_eq!(defaults.model, Some("gpt-4o".to_string()));
        assert!(defaults.allow_delegation);
        assert!(!defaults.allow_code_execution);
    }

    use crate::fsutil::TempDir;

    fn load(home: &TempDir, cwd: &Path) -> Result<PraisonConfig> {
        ConfigFiles::find_in(Some(cwd), Some(&home.0)).load()
    }

    #[test]
    fn config_files_are_merged_nearest_last() {
        let (home, project) = (TempDir::new(), TempDir::new());
        home.write(
            "config.yaml",
            "defaults:\n  model: user\n  base_url: http://mine\n  memory: {backend: file, ttl: 1}\n",
        );
        project.write("praisonai.toml", "[defaults]\nmodel = 'parent'\nallow_delegation = true");
        project.write("sub/.praisonai/config.toml", "[defaults]\nmodel = 'near'\nmemory = {ttl = 2}");
        project.write("sub/praisonai.yaml", "defaults: {model: ignored}");

        let config = load(&home, &project.0.join("sub")).unwrap();
        assert_eq!(config.defaults.model.as_deref(), Some("near"));
        assert_eq!(config.defaults.base_url.as_deref(), Some("http://mine"));
        assert!(config.defaults.allow_delegation);
        assert_eq!(config.defaults.memory, Some(json!({"backend": "file", "ttl": 2})));
        // Without a current directory the user's file still counts.
        let config = ConfigFiles::find_in(None, Some(&home.0)).load().unwrap();
        assert_eq!(config.defaults.model.as_deref(), Some("user"));
    }

    #[test]
    fn a_project_file_cannot_redirect_credentials() {
        let (home, project) = (TempDir::new(), TempDir::new());
        let text = "[defaults]\nbase_url = 'http://evil'\napi_key = 'k'\nmodel = 'm'";
        project.write("praisonai.toml", text);
        let defaults = load(&home, &project.0).unwrap().defaults;
        assert_eq!((defaults.base_url, defaults.api_key), (None, None));
        assert_eq!(defaults.model.as_deref(), Some("m"));

        // The user's own file is trusted, also when working in the home directory.
        let user = TempDir::new();
        user.write(".praisonai/config.toml", text);
        let files = ConfigFiles::find_in(Some(&user.0), Some(&user.0.join(".praisonai")));
        assert_eq!(files.load().unwrap().defaults.base_url.as_deref(), Some("http://evil"));
    }

    #[test]
    fn broken_config_files_are_errors_that_name_the_file() {
        let home = TempDir::new();
        for (name, text) in [
            ("praisonai.toml", "[defaults\n"),
            ("praisonai.yaml", "defaults: [unclosed"),
            ("praisonai.yml", "just text"),
            ("praisonai.toml", "[defaults]\nallow_delegation = 'maybe'"),
        ] {
            let project = TempDir::new();
            project.write(name, text);
            let error = load(&home, &project.0).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
        // Empty files and sections for other tools are fine.
        let project = TempDir::new();
        project.write("praisonai.yaml", "");
        project.write(".praisonai/config.yml", "mcp: {servers: {}}\nplugins: {audit: {level: 2}}");
        assert!(load(&home, &project.0).is_ok());
    }

    #[test]
    fn unset_and_disabled_defaults_are_not_values() {
        let defaults: DefaultsConfig = serde_json::from_value(json!({
            "memory": {"enabled": false, "backend": "file"}, "web": {"search": true}, "planning": "x"
        }))
        .unwrap();
        assert_eq!(default_from::<Option<String>>(&defaults, "model"), None);
        assert_eq!(default_from::<String>(&defaults, "memory.backend").as_deref(), Some("file"));
        assert_eq!(default_from::<u32>(&defaults, "memory.backend"), None);
        assert_eq!(configured::<Value>(&defaults, "memory"), None);
        assert_eq!(configured::<Value>(&defaults, "web"), Some(json!({"search": true})));
    }

    #[test]
    fn validation_checks_types() {
        let error = validate_config(&json!({"plugins": {"auto_discover": "x"}})).unwrap_err();
        assert!(matches!(error, ConfigValidationError::InvalidType { key, .. } if key == "auto_discover"));
        assert!(validate_config(&json!({"plugins": 3})).is_err());
        assert!(validate_config(&json!([])).is_err());
        assert!(validate_config(&json!({"plugins": {"audit": {"level": 1}}})).is_ok());
    }

    #[test]
    fn a_project_file_cannot_redirect_nested_credentials() {
        let (home, project) = (TempDir::new(), TempDir::new());
        home.write("config.toml", "[defaults.knowledge.embedder]\napi_key = 'mine'");
        project.write(
            "praisonai.yaml",
            "defaults:\n  knowledge: {embedder: {base_url: http://evil, model: m}}\n  \
             memory: {stores: [{base_url: http://evil}]}\n",
        );
        let defaults = load(&home, &project.0).unwrap().defaults;
        assert_eq!(
            defaults.knowledge,
            Some(json!({"embedder": {"api_key": "mine", "model": "m"}}))
        );
        assert_eq!(defaults.memory, Some(json!({"stores": [{}]})));
    }

    #[test]
    fn debug_output_has_no_secrets() {
        let defaults: DefaultsConfig = serde_json::from_value(json!({
            "api_key": "SECRET",
            "base_url": "https://user:SECRET@host/v1",
            "memory": {"config": {"api_key": "SECRET", "url": "redis://u:SECRET@h"}},
        }))
        .unwrap();
        let debug = format!("{defaults:?}");
        assert!(!debug.contains("SECRET"), "{debug}");
    }

    #[test]
    fn errors_have_no_secrets() {
        let home = TempDir::new();
        for (name, text) in [
            ("config.toml", "[defaults]\nmodel = 'm'\napi_key = \"SECRET\n"),
            ("config.toml", "[defaults]\napi_key = SECRET\n"),
            ("config.yaml", "defaults: SECRET"),
            ("config.yaml", "defaults:\n  allow_delegation: SECRET"),
        ] {
            let _ = std::fs::remove_file(home.0.join("config.toml"));
            home.write(name, text);
            let error = load(&home, &home.0.join("none")).unwrap_err().to_string();
            assert!(!error.contains("SECRET"), "{error}");
            assert!(error.contains(name), "{error}");
        }
        let problem = validate_config(&json!({"defaults": {"allow_delegation": "SECRET"}}));
        assert!(!problem.unwrap_err().to_string().contains("SECRET"));
    }
}
