//! Plugin Module for PraisonAI Agents.
//!
//! A plugin is a named, switchable unit of code that runs at hook points. The
//! agent loop knows only [`HookRegistry`]; [`connect_plugins`] makes the enabled
//! plugins of a [`PluginManager`] run through one. Plugins are registered in
//! code: nothing is loaded from disk.
//!
//! # What a plugin sees and may change
//!
//! Through [`connect_plugins`], `data` is the [`HookInput`] as JSON: `tool_name`,
//! `tool_args`, `message`, `extra` and so on. A plugin returns it changed, returns
//! `None` to leave it alone, or fails to stop the operation. It can change:
//!
//! | Hook | Field |
//! |---|---|
//! | `BeforeTool` | arguments in `tool_args` (change or add; removing one is an error) |
//! | `AfterTool` | `extra.tool_result` |
//! | `BeforeLlm` | `extra.messages` |
//! | `AfterLlm`, `BeforeAgent`, `AfterAgent` | `message` |
//!
//! On these before/after hooks any other change, an error or a panic stops the
//! operation. On the other hooks, which only observe, it is logged.
//!
//! # Example
//!
//! ```
//! use praisonai::hooks::{HookEvent, HookInput, HookRegistry};
//! use praisonai::plugins::{connect_plugins, FunctionPlugin, PluginHook, PluginManager};
//! use std::sync::{Arc, RwLock};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> praisonai::Result<()> {
//! let mut manager = PluginManager::new();
//! manager.try_register(FunctionPlugin::new(
//!     "polite",
//!     vec![PluginHook::BeforeAgent],
//!     |_, mut data| {
//!         data["message"] = "Please help me".into();
//!         Ok(Some(data))
//!     },
//! ))?;
//! manager.try_enable("polite")?;
//!
//! let mut registry = HookRegistry::new();
//! connect_plugins(&Arc::new(RwLock::new(manager)), &mut registry);
//!
//! let input = HookInput::new(HookEvent::BeforeAgent, "session").with_message("Help me");
//! let outcome = registry.run(HookEvent::BeforeAgent, input).await;
//! assert_eq!(outcome.input.message.as_deref(), Some("Please help me"));
//! # Ok(())
//! # }
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use crate::error::{Error, Result};
use crate::hooks::{
    caller_gave_up, HookDefinition, HookEvent, HookInput, HookRegistry, HookResult,
};
use crate::sync::{catch_panic, read, write};

// =============================================================================
// PLUGIN HOOK
// =============================================================================

/// Hook points for plugin execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginHook {
    /// Before agent starts processing
    BeforeAgent,
    /// After agent completes processing
    AfterAgent,
    /// Before tool execution
    BeforeTool,
    /// After tool execution
    AfterTool,
    /// Before LLM call
    BeforeLlm,
    /// After LLM call
    AfterLlm,
    /// Before memory operation
    BeforeMemory,
    /// After memory operation
    AfterMemory,
    /// On error
    OnError,
    /// On workflow start
    OnWorkflowStart,
    /// On workflow end
    OnWorkflowEnd,
    /// On handoff
    OnHandoff,
}

impl PluginHook {
    /// Get all hook types
    pub fn all() -> Vec<PluginHook> {
        vec![
            PluginHook::BeforeAgent,
            PluginHook::AfterAgent,
            PluginHook::BeforeTool,
            PluginHook::AfterTool,
            PluginHook::BeforeLlm,
            PluginHook::AfterLlm,
            PluginHook::BeforeMemory,
            PluginHook::AfterMemory,
            PluginHook::OnError,
            PluginHook::OnWorkflowStart,
            PluginHook::OnWorkflowEnd,
            PluginHook::OnHandoff,
        ]
    }

    /// The event of the hook system at the same point, if it has one.
    pub fn event(self) -> Option<HookEvent> {
        match self {
            Self::BeforeAgent => Some(HookEvent::BeforeAgent),
            Self::AfterAgent => Some(HookEvent::AfterAgent),
            Self::BeforeTool => Some(HookEvent::BeforeTool),
            Self::AfterTool => Some(HookEvent::AfterTool),
            Self::BeforeLlm => Some(HookEvent::BeforeLlm),
            Self::AfterLlm => Some(HookEvent::AfterLlm),
            Self::OnError => Some(HookEvent::OnError),
            Self::BeforeMemory
            | Self::AfterMemory
            | Self::OnWorkflowStart
            | Self::OnWorkflowEnd
            | Self::OnHandoff => None,
        }
    }

    /// Whether plugins on this hook decide if something may go ahead. On the
    /// other hooks they only observe.
    pub fn is_interception(self) -> bool {
        matches!(self, Self::BeforeMemory | Self::AfterMemory)
            || self.event().is_some_and(HookEvent::is_interception)
    }
}

// =============================================================================
// PLUGIN TYPE
// =============================================================================

/// Type of plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PluginType {
    /// Hook-based plugin
    #[default]
    Hook,
    /// Tool plugin
    Tool,
    /// LLM plugin
    Llm,
    /// Agent plugin
    Agent,
}

// =============================================================================
// PLUGIN INFO
// =============================================================================

/// Information about a plugin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginInfo {
    /// Plugin name
    pub name: String,
    /// Plugin version
    pub version: String,
    /// Plugin description
    pub description: String,
    /// Plugin type
    pub plugin_type: PluginType,
    /// Hooks this plugin listens to. It is called for no others.
    pub hooks: Vec<PluginHook>,
    /// Whether the plugin is enabled
    pub enabled: bool,
}

impl PluginInfo {
    /// Create new plugin info
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: "1.0.0".to_string(),
            description: String::new(),
            plugin_type: PluginType::Hook,
            hooks: Vec::new(),
            enabled: false,
        }
    }

    /// Set version
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Set description
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Set plugin type
    pub fn plugin_type(mut self, plugin_type: PluginType) -> Self {
        self.plugin_type = plugin_type;
        self
    }

    /// Add hook
    pub fn hook(mut self, hook: PluginHook) -> Self {
        self.hooks.push(hook);
        self
    }

    /// Add multiple hooks
    pub fn hooks(mut self, hooks: Vec<PluginHook>) -> Self {
        self.hooks.extend(hooks);
        self
    }
}

// =============================================================================
// PLUGIN TRAIT
// =============================================================================

/// Trait for implementing plugins.
pub trait Plugin: Send + Sync {
    /// Get plugin info
    fn info(&self) -> PluginInfo;

    /// Get plugin name
    fn name(&self) -> &str {
        // This is a workaround since we can't return &str from info()
        // Implementations should override this
        "unknown"
    }

    /// Initialize the plugin
    ///
    /// Must not lock the shared manager: the caller of
    /// [`PluginManager::enable`] holds that lock.
    fn init(&mut self) -> Result<()> {
        Ok(())
    }

    /// Shutdown the plugin
    ///
    /// Must not lock the shared manager: the caller of
    /// [`PluginManager::disable`] can hold that lock.
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    /// Execute hook
    ///
    /// Returns the data for the next plugin, or `None` to leave it unchanged.
    /// An error on a before/after hook stops the operation. Called through
    /// [`connect_plugins`], it may use the shared manager, also to disable this
    /// plugin: it shuts down after this call. Whoever calls
    /// [`PluginManager::execute_hook`] on a shared manager holds its lock
    /// meanwhile, so there it must not.
    fn execute(
        &self,
        _hook: PluginHook,
        data: serde_json::Value,
    ) -> Result<Option<serde_json::Value>> {
        // Default: pass through
        Ok(Some(data))
    }

    /// Check if plugin handles a specific hook
    fn handles(&self, hook: PluginHook) -> bool {
        self.info().hooks.contains(&hook)
    }
}

// =============================================================================
// FUNCTION PLUGIN
// =============================================================================

/// A simple function-based plugin.
pub struct FunctionPlugin {
    info: PluginInfo,
    handler: Box<
        dyn Fn(PluginHook, serde_json::Value) -> Result<Option<serde_json::Value>> + Send + Sync,
    >,
}

impl FunctionPlugin {
    /// Create a new function plugin
    pub fn new<F>(name: impl Into<String>, hooks: Vec<PluginHook>, handler: F) -> Self
    where
        F: Fn(PluginHook, serde_json::Value) -> Result<Option<serde_json::Value>>
            + Send
            + Sync
            + 'static,
    {
        Self {
            info: PluginInfo::new(name).hooks(hooks),
            handler: Box::new(handler),
        }
    }
}

impl Plugin for FunctionPlugin {
    fn info(&self) -> PluginInfo {
        self.info.clone()
    }

    fn name(&self) -> &str {
        &self.info.name
    }

    fn execute(
        &self,
        hook: PluginHook,
        data: serde_json::Value,
    ) -> Result<Option<serde_json::Value>> {
        (self.handler)(hook, data)
    }

    fn handles(&self, hook: PluginHook) -> bool {
        self.info.hooks.contains(&hook)
    }
}

// =============================================================================
// PLUGIN MANAGER
// =============================================================================

type SharedPlugin = Arc<RwLock<Box<dyn Plugin>>>;

/// A plugin as the manager keeps it. Shared, so that plugins can run while the
/// manager is not locked.
struct Entry {
    /// As it was at registration.
    info: PluginInfo,
    plugin: SharedPlugin,
    /// Never locked while plugin code runs.
    state: Mutex<State>,
}

struct State {
    phase: Phase,
    /// Calls of `execute` that have not returned.
    running: usize,
    /// Another plugin took its name while it was enabled.
    replaced: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Off,
    On,
    /// Disabled while calls were running; the last of them shuts it down.
    Draining,
    /// Its `shutdown` is running.
    Stopping,
}

impl Entry {
    fn new(plugin: impl Plugin + 'static) -> Self {
        Self {
            info: plugin.info(),
            plugin: Arc::new(RwLock::new(Box::new(plugin))),
            state: Mutex::new(State {
                phase: Phase::Off,
                running: 0,
                replaced: false,
            }),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_enabled(&self) -> bool {
        self.state().phase == Phase::On
    }

    /// Only the manager calls this, and it is borrowed mutably, so there is
    /// never a second start at the same time.
    fn start(&self) -> Result<()> {
        {
            let mut state = self.state();
            match state.phase {
                Phase::Off => {}
                Phase::On => return Ok(()),
                // It was not shut down yet, so it needs no new start.
                Phase::Draining => {
                    state.phase = Phase::On;
                    return Ok(());
                }
                // Waiting could deadlock: the caller can hold the manager lock.
                Phase::Stopping => {
                    return Err(Error::agent(format!(
                        "plugin '{}' is still shutting down",
                        self.info.name
                    )))
                }
            }
        }
        let mut plugin = write(&self.plugin);
        guard(&self.info.name, || plugin.init())?;
        self.state().phase = Phase::On;
        Ok(())
    }

    /// Never waits for running calls: one of them may be waiting for the
    /// manager lock, which the caller can hold.
    fn stop(&self) -> Result<()> {
        {
            let mut state = self.state();
            if state.phase != Phase::On {
                return Ok(());
            }
            if state.running > 0 {
                state.phase = Phase::Draining;
                return Ok(());
            }
            state.phase = Phase::Stopping;
        }
        self.shut_down()
    }

    /// Finish what `Phase::Stopping` announced.
    fn shut_down(&self) -> Result<()> {
        let result = {
            let mut plugin = write(&self.plugin);
            guard(&self.info.name, || plugin.shutdown())
        };
        self.state().phase = Phase::Off;
        result
    }

    /// Run the plugin, unless it was disabled after the chain was put together.
    /// If it was replaced since then, an operation that it could have stopped
    /// fails: neither it nor its successor has checked it.
    fn run(&self, hook: PluginHook, data: &Value) -> Result<Option<Value>> {
        {
            let mut state = self.state();
            if state.phase != Phase::On {
                if state.replaced && hook.is_interception() {
                    return Err(Error::agent(format!(
                        "plugin '{}' was replaced before it could check this; try again",
                        self.info.name
                    )));
                }
                return Ok(None);
            }
            state.running += 1;
        }
        let result = guard(&self.info.name, || {
            // The timeout of a hook cannot stop a plugin, but none starts after it.
            let in_time = || match caller_gave_up() {
                true => Err(Error::agent("the hook timed out before its turn")),
                false => Ok(()),
            };
            in_time()?;
            let plugin = read(&self.plugin);
            in_time()?; // Getting the lock can take long.
            if plugin.handles(hook) {
                plugin.execute(hook, data.clone())
            } else {
                Ok(None)
            }
        });
        let shut_down = {
            let mut state = self.state();
            state.running -= 1;
            let last = state.running == 0 && state.phase == Phase::Draining;
            if last {
                state.phase = Phase::Stopping;
            }
            last
        };
        if shut_down {
            log_failure(&self.info.name, self.shut_down());
        }
        result
    }
}

/// Manages plugin registration and execution.
///
/// Plugins run in the order they were registered.
pub struct PluginManager {
    entries: Vec<Arc<Entry>>,
}

impl Default for PluginManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginManager {
    /// Create a new plugin manager
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn entry(&self, name: &str) -> Option<&Arc<Entry>> {
        self.entries.iter().find(|entry| entry.info.name == name)
    }

    fn known(&self, name: &str) -> Result<&Arc<Entry>> {
        self.entry(name)
            .ok_or_else(|| Error::config(format!("no plugin named '{name}' is registered")))
    }

    /// Register a plugin. It does nothing until it is enabled.
    ///
    /// A plugin with the same name is stopped and replaced, with a warning in
    /// the log. Use [`try_register`](Self::try_register) to refuse that.
    ///
    /// If the old one was enabled, a before/after hook that was about to run it
    /// fails, because nothing would have checked that operation. Names are all
    /// that [`disable`](Self::disable) goes by: a call of the old plugin that is
    /// still running and disables "itself" disables the new one.
    pub fn register(&mut self, plugin: impl Plugin + 'static) {
        let new = Arc::new(Entry::new(plugin));
        let name = &new.info.name;
        if let Some(old) = self.entry(name) {
            {
                let mut state = old.state();
                state.replaced = state.phase == Phase::On;
            }
            tracing::warn!(plugin = %name, "replacing a plugin with the same name");
            self.disable(name);
        }
        match self.entries.iter_mut().find(|e| e.info.name == *name) {
            Some(old) => *old = new,
            None => self.entries.push(new),
        }
    }

    /// Register a plugin, or fail if its name is empty or taken.
    pub fn try_register(&mut self, plugin: impl Plugin + 'static) -> Result<()> {
        let name = plugin.info().name;
        if name.trim().is_empty() {
            return Err(Error::config("a plugin needs a name"));
        }
        if self.entry(&name).is_some() {
            return Err(Error::config(format!(
                "a plugin named '{name}' is already registered"
            )));
        }
        self.register(plugin);
        Ok(())
    }

    /// Enable a plugin
    ///
    /// Returns whether it is enabled now. If it is unknown or cannot start,
    /// the reason is logged; [`try_enable`](Self::try_enable) returns it.
    pub fn enable(&mut self, name: &str) -> bool {
        log_failure(name, self.try_enable(name))
    }

    /// Start a plugin and enable it. Does nothing if it is enabled already.
    ///
    /// A plugin that was disabled during a call and has not shut down yet just
    /// goes on. While its shutdown runs, this is an error; try again later.
    pub fn try_enable(&mut self, name: &str) -> Result<()> {
        self.known(name)?.start()
    }

    /// Disable a plugin
    ///
    /// Returns whether it is known. If it fails to shut down, it is disabled
    /// all the same and the reason is logged.
    pub fn disable(&mut self, name: &str) -> bool {
        log_failure(name, self.try_disable(name));
        self.entry(name).is_some()
    }

    /// Disable a plugin and shut it down. Does nothing if it is not enabled. It
    /// is disabled even if this returns an error from its shutdown.
    ///
    /// No new call starts after this. If one is still running, this does not
    /// wait: the plugin shuts down after it, and an error from that is logged.
    pub fn try_disable(&mut self, name: &str) -> Result<()> {
        self.known(name)?.stop()
    }

    /// Check if a plugin is enabled
    pub fn is_enabled(&self, name: &str) -> bool {
        self.entry(name).is_some_and(|entry| entry.is_enabled())
    }

    /// List all plugins
    pub fn list_plugins(&self) -> Vec<PluginInfo> {
        self.entries
            .iter()
            .map(|entry| {
                // A plugin that is busy with a change of its own must not
                // hold up everyone who needs the manager.
                let mut info = match entry.plugin.try_read() {
                    Ok(plugin) => plugin.info(),
                    Err(_) => entry.info.clone(),
                };
                info.enabled = entry.is_enabled();
                info
            })
            .collect()
    }

    /// Get plugin by name
    ///
    /// Do not lock a shared manager while you hold the plugin's lock: enabling
    /// and disabling take the two in the other order.
    pub fn get(&self, name: &str) -> Option<Arc<RwLock<Box<dyn Plugin>>>> {
        self.entry(name).map(|entry| Arc::clone(&entry.plugin))
    }

    /// Execute hooks for a specific hook type
    ///
    /// Each plugin gets the data as the one before it left it. On a before/after
    /// hook ([`PluginHook::is_interception`]) the first plugin that fails or
    /// panics ends the chain with an error, and the operation must not go
    /// ahead. On the other hooks a failure is logged and the chain goes on.
    /// A plugin that is disabled before its turn is skipped.
    ///
    /// On a shared manager this keeps the lock while the plugins run; see
    /// [`Plugin::execute`]. [`connect_plugins`] does not.
    pub fn execute_hook(
        &self,
        hook: PluginHook,
        data: serde_json::Value,
    ) -> Result<serde_json::Value> {
        run_chain(self.active(hook), hook, data)
    }

    /// The enabled plugins on a hook. Shared, so that they can run after the
    /// lock on a shared manager is released.
    fn active(&self, hook: PluginHook) -> Vec<Arc<Entry>> {
        self.entries
            .iter()
            .filter(|entry| entry.info.hooks.contains(&hook) && entry.is_enabled())
            .cloned()
            .collect()
    }

    /// Get plugins that handle a specific hook
    pub fn get_hook_plugins(&self, hook: PluginHook) -> Vec<String> {
        self.active(hook)
            .into_iter()
            .map(|entry| entry.info.name.clone())
            .collect()
    }

    /// Count registered plugins
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Count enabled plugins
    pub fn enabled_count(&self) -> usize {
        self.entries.iter().filter(|e| e.is_enabled()).count()
    }
}

/// Call into a plugin; an error or a panic names it.
fn guard<T>(name: &str, call: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_panic(call)
        .unwrap_or_else(|panic| Err(Error::agent(panic)))
        .map_err(|error| error.with_context(format!("plugin '{name}'")))
}

/// Log a failure, and return whether there was none.
fn log_failure(name: &str, result: Result<()>) -> bool {
    result
        .inspect_err(|error| tracing::error!(plugin = name, %error, "plugin failed"))
        .is_ok()
}

fn run_chain(plugins: Vec<Arc<Entry>>, hook: PluginHook, mut data: Value) -> Result<Value> {
    for entry in plugins {
        let result = entry.run(hook, &data);
        match result {
            Ok(Some(changed)) => data = changed,
            Ok(None) => {}
            Err(error) if hook.is_interception() => return Err(error),
            Err(error) => {
                tracing::warn!(plugin = %entry.info.name, ?hook, %error, "plugin failed; going on");
            }
        }
    }
    Ok(data)
}

// =============================================================================
// CONNECTION TO THE HOOK SYSTEM
// =============================================================================

/// Run the enabled plugins of `manager` as hooks of `registry`, and with it in
/// every agent that uses the registry. See the [module docs](self) for the data.
///
/// `manager` is an `Arc<RwLock<PluginManager>>` or [`get_plugin_manager`]'s
/// result. Connect once, after the plugins are registered: only the hooks they
/// name are connected. Enabling and disabling works at any time after that. The
/// manager is not locked while plugins run.
///
/// Memory, workflow and handoff hooks have no event in the hook system. They run
/// only through [`PluginManager::execute_hook`], and a warning says so.
pub fn connect_plugins<M>(manager: &M, registry: &mut HookRegistry)
where
    M: Deref<Target = RwLock<PluginManager>> + Clone + Send + Sync + 'static,
{
    for hook in PluginHook::all() {
        let names: Vec<_> = read(manager)
            .entries
            .iter()
            .filter(|entry| entry.info.hooks.contains(&hook))
            .map(|entry| entry.info.name.clone())
            .collect();
        if names.is_empty() {
            continue;
        }
        let Some(event) = hook.event() else {
            tracing::warn!(?hook, plugins = ?names, "agents do not run plugins on this hook");
            continue;
        };
        let manager = manager.clone();
        // A sync hook: the registry then runs it on a blocking thread, with a
        // timeout, and it also works with `HookRunner`.
        let run = move |input: &HookInput| {
            let plugins = read(&manager).active(hook);
            if plugins.is_empty() {
                return HookResult::allow();
            }
            match run_as_hook(plugins, hook, event, input) {
                Ok(changes) if changes.is_empty() => HookResult::allow(),
                Ok(changes) => HookResult::allow().with_modified_input(changes),
                Err(error) => HookResult::deny(error.to_string()),
            }
        };
        registry.add_definition(HookDefinition::new(event, run).with_name("plugins"));
    }
}

/// Run plugins on a hook input, and say what they changed in the terms of
/// [`HookResult::modified_input`].
fn run_as_hook(
    plugins: Vec<Arc<Entry>>,
    hook: PluginHook,
    event: HookEvent,
    input: &HookInput,
) -> Result<HashMap<String, Value>> {
    let before = serde_json::to_value(input)?;
    let after = run_chain(plugins, hook, before.clone())?;
    if !event.is_interception() {
        return Ok(HashMap::new());
    }

    let refuse = |what: &str| {
        Error::agent(format!(
            "plugins changed {what}, which is not possible on {event}"
        ))
    };
    let mut changes = HashMap::new();
    for (key, value) in
        changed(&before, &after).ok_or_else(|| refuse("the input to a non-object"))?
    {
        let nested = match (key.as_str(), event) {
            ("tool_args", HookEvent::BeforeTool) => true,
            ("extra", _) if event != HookEvent::BeforeTool => true,
            ("message", _) if event != HookEvent::BeforeTool => false,
            _ => return Err(refuse(&format!("`{key}`"))),
        };
        let value = value.ok_or_else(|| refuse(&format!("`{key}` by removing it")))?;
        if !nested {
            changes.insert(key, value);
            continue;
        }
        let old = match &before[&key] {
            Value::Null => &Value::Object(Default::default()),
            old => old,
        };
        for (name, value) in changed(old, &value).ok_or_else(|| refuse(&format!("`{key}`")))? {
            match value {
                // In `extra`, this key would change the message instead.
                Some(_) if key == "extra" && name == "message" => {
                    return Err(refuse("`extra.message`"));
                }
                Some(value) => changes.insert(name, value),
                None => return Err(refuse(&format!("`{key}` by removing `{name}`"))),
            };
        }
    }
    Ok(changes)
}

/// The fields that differ between two objects, with the new value, or `None`
/// for a removed field. `None` if one is not an object.
fn changed(before: &Value, after: &Value) -> Option<Vec<(String, Option<Value>)>> {
    let (before, after) = (before.as_object()?, after.as_object()?);
    let set = after
        .iter()
        .filter(|(key, value)| before.get(*key) != Some(value))
        .map(|(key, value)| (key.clone(), Some(value.clone())));
    let removed = before
        .keys()
        .filter(|key| !after.contains_key(*key))
        .map(|key| (key.clone(), None));
    Some(set.chain(removed).collect())
}

// =============================================================================
// GLOBAL PLUGIN MANAGER
// =============================================================================

use std::sync::OnceLock;

static GLOBAL_PLUGIN_MANAGER: OnceLock<RwLock<PluginManager>> = OnceLock::new();

/// Get the global plugin manager
pub fn get_plugin_manager() -> &'static RwLock<PluginManager> {
    GLOBAL_PLUGIN_MANAGER.get_or_init(|| RwLock::new(PluginManager::new()))
}

/// Enable plugins globally: the named ones, or all with `None`.
///
/// Agents use them only through a [`HookRegistry`]
/// that was connected with [`connect_plugins`].
///
/// Failures are logged. To handle them, call [`PluginManager::try_enable`] on
/// [`get_plugin_manager`].
pub fn enable_plugins(plugins: Option<Vec<&str>>) {
    for_each_plugin(plugins, PluginManager::enable);
}

/// Disable plugins globally: the named ones, or all with `None`.
pub fn disable_plugins(plugins: Option<Vec<&str>>) {
    for_each_plugin(plugins, PluginManager::disable);
}

fn for_each_plugin(names: Option<Vec<&str>>, change: fn(&mut PluginManager, &str) -> bool) {
    let mut manager = write(get_plugin_manager());
    let names: Vec<String> = match names {
        Some(names) => names.into_iter().map(String::from).collect(),
        None => manager
            .entries
            .iter()
            .map(|e| e.info.name.clone())
            .collect(),
    };
    for name in names {
        change(&mut manager, &name);
    }
}

/// List all plugins
pub fn list_plugins() -> Vec<PluginInfo> {
    read(get_plugin_manager()).list_plugins()
}

/// Check if a plugin is enabled
pub fn is_plugin_enabled(name: &str) -> bool {
    read(get_plugin_manager()).is_enabled(name)
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TestPlugin {
        name: String,
        hooks: Vec<PluginHook>,
    }

    impl TestPlugin {
        fn new(name: &str, hooks: Vec<PluginHook>) -> Self {
            Self {
                name: name.to_string(),
                hooks,
            }
        }
    }

    impl Plugin for TestPlugin {
        fn info(&self) -> PluginInfo {
            PluginInfo::new(&self.name).hooks(self.hooks.clone())
        }

        fn name(&self) -> &str {
            &self.name
        }

        fn execute(
            &self,
            _hook: PluginHook,
            mut data: serde_json::Value,
        ) -> Result<Option<serde_json::Value>> {
            // Add a marker to show plugin was executed
            if let Some(obj) = data.as_object_mut() {
                obj.insert(
                    format!("{}_executed", self.name),
                    serde_json::Value::Bool(true),
                );
            }
            Ok(Some(data))
        }
    }

    #[test]
    fn test_plugin_info() {
        let info = PluginInfo::new("test_plugin")
            .version("2.0.0")
            .description("A test plugin")
            .plugin_type(PluginType::Hook)
            .hook(PluginHook::BeforeAgent)
            .hook(PluginHook::AfterAgent);

        assert_eq!(info.name, "test_plugin");
        assert_eq!(info.version, "2.0.0");
        assert_eq!(info.hooks.len(), 2);
    }

    #[test]
    fn test_plugin_manager_register() {
        let mut manager = PluginManager::new();
        let plugin = TestPlugin::new("test", vec![PluginHook::BeforeAgent]);

        manager.register(plugin);
        assert_eq!(manager.len(), 1);
        assert!(!manager.is_enabled("test"));
    }

    #[test]
    fn test_plugin_manager_enable_disable() {
        let mut manager = PluginManager::new();
        let plugin = TestPlugin::new("test", vec![PluginHook::BeforeAgent]);

        manager.register(plugin);
        assert!(!manager.is_enabled("test"));

        manager.enable("test");
        assert!(manager.is_enabled("test"));

        manager.disable("test");
        assert!(!manager.is_enabled("test"));
    }

    #[test]
    fn test_plugin_manager_execute_hook() {
        let mut manager = PluginManager::new();
        let plugin = TestPlugin::new("test", vec![PluginHook::BeforeAgent]);

        manager.register(plugin);
        manager.enable("test");

        let data = serde_json::json!({"input": "hello"});
        let result = manager.execute_hook(PluginHook::BeforeAgent, data).unwrap();

        assert!(result.get("test_executed").is_some());
        assert_eq!(
            result.get("test_executed").unwrap(),
            &serde_json::Value::Bool(true)
        );
    }

    #[test]
    fn test_plugin_manager_disabled_not_executed() {
        let mut manager = PluginManager::new();
        let plugin = TestPlugin::new("test", vec![PluginHook::BeforeAgent]);

        manager.register(plugin);
        // Don't enable

        let data = serde_json::json!({"input": "hello"});
        let result = manager.execute_hook(PluginHook::BeforeAgent, data).unwrap();

        // Plugin should not have been executed
        assert!(result.get("test_executed").is_none());
    }

    #[test]
    fn test_function_plugin() {
        let plugin = FunctionPlugin::new(
            "func_plugin",
            vec![PluginHook::BeforeTool],
            |_hook, mut data| {
                if let Some(obj) = data.as_object_mut() {
                    obj.insert("modified".to_string(), serde_json::Value::Bool(true));
                }
                Ok(Some(data))
            },
        );

        assert_eq!(plugin.name(), "func_plugin");
        assert!(plugin.handles(PluginHook::BeforeTool));
        assert!(!plugin.handles(PluginHook::AfterTool));
    }

    #[test]
    fn test_list_plugins() {
        let mut manager = PluginManager::new();
        manager.register(TestPlugin::new("plugin_a", vec![PluginHook::BeforeAgent]));
        manager.register(TestPlugin::new("plugin_b", vec![PluginHook::AfterAgent]));
        manager.enable("plugin_a");

        let plugins = manager.list_plugins();
        assert_eq!(plugins.len(), 2);

        let plugin_a = plugins.iter().find(|p| p.name == "plugin_a").unwrap();
        assert!(plugin_a.enabled);

        let plugin_b = plugins.iter().find(|p| p.name == "plugin_b").unwrap();
        assert!(!plugin_b.enabled);
    }

    #[test]
    fn test_get_hook_plugins() {
        let mut manager = PluginManager::new();
        manager.register(TestPlugin::new("plugin_a", vec![PluginHook::BeforeAgent]));
        manager.register(TestPlugin::new(
            "plugin_b",
            vec![PluginHook::BeforeAgent, PluginHook::AfterAgent],
        ));
        manager.enable("plugin_a");
        manager.enable("plugin_b");

        let before_plugins = manager.get_hook_plugins(PluginHook::BeforeAgent);
        assert_eq!(before_plugins.len(), 2);

        let after_plugins = manager.get_hook_plugins(PluginHook::AfterAgent);
        assert_eq!(after_plugins.len(), 1);
    }

    #[test]
    fn test_plugin_hook_all() {
        let all_hooks = PluginHook::all();
        assert!(all_hooks.len() >= 10);
        assert!(all_hooks.contains(&PluginHook::BeforeAgent));
        assert!(all_hooks.contains(&PluginHook::OnError));
    }

    use crate::display::{ApprovalGate, RiskLevel};
    use crate::hooks::TOOL_RESULT;
    use serde_json::json;

    /// A registry with one enabled plugin that applies `change` on `hook`.
    fn connected(
        hook: PluginHook,
        change: impl Fn(&mut Value) + Send + Sync + 'static,
    ) -> (Arc<RwLock<PluginManager>>, HookRegistry) {
        let mut manager = PluginManager::new();
        manager.register(FunctionPlugin::new("p", vec![hook], move |_, mut data| {
            change(&mut data);
            Ok(Some(data))
        }));
        manager.try_enable("p").unwrap();
        let manager = Arc::new(RwLock::new(manager));
        let mut registry = HookRegistry::new();
        connect_plugins(&manager, &mut registry);
        (manager, registry)
    }

    async fn run(registry: &HookRegistry, event: HookEvent, input: HookInput) -> Result<HookInput> {
        let outcome = registry.run(event, input).await;
        outcome
            .authorize(&ApprovalGate::default(), RiskLevel::High)
            .await
    }

    fn tool_input(event: HookEvent) -> HookInput {
        HookInput::new(event, "s").with_tool("rm", json!({"path": "/", "force": true}))
    }

    #[tokio::test]
    async fn connected_plugins_change_what_the_agent_uses() {
        let (_, registry) = connected(PluginHook::BeforeTool, |data| {
            data["tool_args"]["path"] = json!("/tmp/x");
        });
        let input = run(
            &registry,
            HookEvent::BeforeTool,
            tool_input(HookEvent::BeforeTool),
        )
        .await;
        assert_eq!(
            input.unwrap().tool_args.unwrap(),
            json!({"path": "/tmp/x", "force": true})
        );
        assert!(
            !registry.has_hooks(HookEvent::AfterLlm),
            "only the hooks that plugins name"
        );

        let (_, registry) = connected(PluginHook::AfterTool, |data| {
            data["extra"][TOOL_RESULT] = json!("[redacted]");
        });
        let input = tool_input(HookEvent::AfterTool).with_tool_result(json!("secret"));
        let input = run(&registry, HookEvent::AfterTool, input).await.unwrap();
        assert_eq!(input.extra[TOOL_RESULT], "[redacted]");

        let (_, registry) = connected(PluginHook::AfterLlm, |data| {
            data["message"] = json!("changed");
        });
        let input = HookInput::new(HookEvent::AfterLlm, "s").with_message("reply");
        let input = run(&registry, HookEvent::AfterLlm, input).await.unwrap();
        assert_eq!(input.message.as_deref(), Some("changed"));
    }

    #[tokio::test]
    async fn a_change_that_cannot_be_applied_stops_the_tool() {
        let changes: [fn(&mut Value); 5] = [
            |data| drop(data["tool_args"].as_object_mut().unwrap().remove("force")),
            |data| data["tool_name"] = json!("ls"),
            |data| data["message"] = json!("not an argument"),
            |data| data["tool_args"] = json!("text"),
            |data| *data = json!(null),
        ];
        for (index, change) in changes.into_iter().enumerate() {
            let (_, registry) = connected(PluginHook::BeforeTool, change);
            let input = tool_input(HookEvent::BeforeTool);
            let result = run(&registry, HookEvent::BeforeTool, input).await;
            assert!(result.is_err(), "change {index}: {result:?}");
        }
    }

    #[tokio::test]
    async fn plugins_may_use_their_manager_and_can_be_switched_off_later() {
        let shared: Arc<RwLock<Option<Arc<RwLock<PluginManager>>>>> = Arc::default();
        let inner = shared.clone();
        let (manager, registry) = connected(PluginHook::BeforeAgent, move |data| {
            let manager = read(&inner).clone().unwrap();
            write(&manager).register(FunctionPlugin::new("new", vec![], |_, _| Ok(None)));
            data["message"] = json!("changed");
        });
        *write(&shared) = Some(manager.clone());
        let registry = registry.with_timeout(std::time::Duration::from_secs(5));

        let input = || HookInput::new(HookEvent::BeforeAgent, "s").with_message("m");
        let changed = run(&registry, HookEvent::BeforeAgent, input())
            .await
            .unwrap();
        assert_eq!(changed.message.as_deref(), Some("changed"));
        assert_eq!(read(&manager).len(), 2);

        write(&manager).disable("p");
        let same = run(&registry, HookEvent::BeforeAgent, input())
            .await
            .unwrap();
        assert_eq!(same.message.as_deref(), Some("m"));
    }

    use std::sync::mpsc;
    use std::time::Duration;

    const SOON: Duration = Duration::from_secs(10);

    /// Runs `on_execute`, and reports its start and its shutdown.
    struct Reporting<F> {
        name: &'static str,
        on_execute: F,
        events: mpsc::Sender<&'static str>,
    }

    impl<F: Fn() + Send + Sync> Plugin for Reporting<F> {
        fn info(&self) -> PluginInfo {
            PluginInfo::new(self.name).hook(PluginHook::BeforeTool)
        }
        fn init(&mut self) -> Result<()> {
            self.events.send("init").unwrap();
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            self.events.send("shutdown").unwrap();
            Ok(())
        }
        fn execute(&self, _: PluginHook, _: Value) -> Result<Option<Value>> {
            (self.on_execute)();
            self.events.send("executed").unwrap();
            Ok(None)
        }
    }

    #[test]
    fn disabling_a_running_plugin_that_reads_the_manager_does_not_deadlock() {
        let manager = Arc::new(RwLock::new(PluginManager::new()));
        let (events, seen) = mpsc::channel();
        let (inside, is_inside) = mpsc::channel();
        let (locked, is_locked) = mpsc::channel();
        let is_locked = Mutex::new(is_locked);
        let shared = manager.clone();
        write(&manager).register(Reporting {
            name: "p",
            on_execute: move || {
                inside.send(()).unwrap();
                is_locked.lock().unwrap().recv_timeout(SOON).unwrap();
                // Waits until the other thread is done with the manager.
                assert!(!read(&shared).is_enabled("p"));
            },
            events,
        });
        write(&manager).try_enable("p").unwrap();

        // Neither thread is joined: a deadlock must fail the test, not hang it.
        let (done, is_done) = mpsc::channel();
        let (plugins, runner_done) = (read(&manager).active(PluginHook::BeforeTool), done.clone());
        std::thread::spawn(move || {
            run_chain(plugins, PluginHook::BeforeTool, json!({})).unwrap();
            runner_done.send("runner").unwrap();
        });
        std::thread::spawn(move || {
            is_inside.recv_timeout(SOON).unwrap();
            let mut manager = write(&manager);
            locked.send(()).unwrap();
            manager.try_disable("p").unwrap();
            assert!(!manager.is_enabled("p"));
            assert_eq!(manager.list_plugins().len(), 1);
            done.send("switcher").unwrap();
        });
        for _ in 0..2 {
            is_done.recv_timeout(SOON).expect("deadlock");
        }
        let seen: Vec<_> = seen.try_iter().collect();
        assert_eq!(seen, ["init", "executed", "shutdown"]);
    }

    #[test]
    fn a_plugin_disabled_before_its_turn_is_not_run() {
        let manager = Arc::new(RwLock::new(PluginManager::new()));
        let shared = manager.clone();
        write(&manager).register(FunctionPlugin::new(
            "a",
            vec![PluginHook::BeforeTool],
            move |_, _| {
                write(&shared).try_disable("b")?;
                Ok(None)
            },
        ));
        let (events, seen) = mpsc::channel();
        write(&manager).register(Reporting {
            name: "b",
            on_execute: || {},
            events,
        });
        enable_all(&manager);
        let plugins = read(&manager).active(PluginHook::BeforeTool);
        assert_eq!(plugins.len(), 2);
        run_chain(plugins, PluginHook::BeforeTool, json!({})).unwrap();
        assert_eq!(seen.try_iter().collect::<Vec<_>>(), ["init", "shutdown"]);
    }

    #[test]
    fn replacing_a_plugin_before_its_turn_stops_the_operation() {
        for (hook, enabled, stops) in [
            (PluginHook::BeforeTool, true, true),
            // It was switched off on purpose before.
            (PluginHook::BeforeTool, false, false),
            (PluginHook::OnError, true, false),
        ] {
            let mut manager = PluginManager::new();
            let plugin = || FunctionPlugin::new("p", vec![hook], |_, _| Ok(None));
            manager.register(plugin());
            manager.try_enable("p").unwrap();
            let plugins = manager.active(hook);
            if !enabled {
                manager.try_disable("p").unwrap();
            }
            manager.register(plugin());
            manager.try_enable("p").unwrap();

            let result = run_chain(plugins, hook, json!({}));

            assert_eq!(result.is_err(), stops, "{hook:?} {enabled} {result:?}");
            assert!(manager.execute_hook(hook, json!({})).is_ok());
        }
    }

    #[tokio::test]
    async fn no_further_plugin_starts_after_the_hook_timed_out() {
        let mut manager = PluginManager::new();
        let (go_on, wait) = mpsc::channel::<()>();
        let wait = Mutex::new(wait);
        let hooks = || vec![PluginHook::BeforeTool];
        manager.register(FunctionPlugin::new("slow", hooks(), move |_, _| {
            wait.lock().unwrap().recv_timeout(SOON).unwrap();
            Ok(None)
        }));
        // Both ends of this channel go when the chain is dropped.
        let (second, second_ran) = mpsc::channel();
        manager.register(FunctionPlugin::new("second", hooks(), move |_, _| {
            second.send(()).unwrap();
            Ok(None)
        }));
        let manager = Arc::new(RwLock::new(manager));
        enable_all(&manager);
        let mut registry = HookRegistry::new().with_timeout(Duration::from_millis(50));
        connect_plugins(&manager, &mut registry);

        let event = HookEvent::BeforeTool;
        assert!(run(&registry, event, tool_input(event)).await.is_err());

        drop((registry, manager));
        // Fails if the timeout came before even the slow one started.
        let _ = go_on.send(());
        let end = second_ran.recv_timeout(SOON);
        assert_eq!(end, Err(mpsc::RecvTimeoutError::Disconnected));
    }

    fn enable_all(manager: &RwLock<PluginManager>) {
        let mut manager = write(manager);
        for info in manager.list_plugins() {
            manager.try_enable(&info.name).unwrap();
        }
    }

    #[test]
    fn a_plugin_can_switch_itself_off_and_on() {
        for (back_on, expected) in [
            (false, vec!["init", "executed", "shutdown"]),
            (true, vec!["init", "executed"]),
        ] {
            let manager = Arc::new(RwLock::new(PluginManager::new()));
            let shared = manager.clone();
            let (events, seen) = mpsc::channel();
            write(&manager).register(Reporting {
                name: "p",
                on_execute: move || {
                    let mut manager = write(&shared);
                    manager.try_disable("p").unwrap();
                    assert!(!manager.is_enabled("p"));
                    if back_on {
                        manager.try_enable("p").unwrap();
                    }
                },
                events,
            });
            enable_all(&manager);
            let plugins = read(&manager).active(PluginHook::BeforeTool);
            let (done, is_done) = mpsc::channel();
            std::thread::spawn(move || {
                run_chain(plugins, PluginHook::BeforeTool, json!({})).unwrap();
                done.send(()).unwrap();
            });
            is_done.recv_timeout(SOON).expect("deadlock");
            assert_eq!(read(&manager).is_enabled("p"), back_on);
            assert_eq!(seen.try_iter().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn try_functions_name_the_problem() {
        let mut manager = PluginManager::new();
        manager.try_register(TestPlugin::new("p", vec![])).unwrap();
        let error = |result: Result<()>| result.unwrap_err().to_string();
        assert!(error(manager.try_register(TestPlugin::new("p", vec![]))).contains("'p'"));
        assert!(error(manager.try_register(TestPlugin::new(" ", vec![]))).contains("name"));
        assert!(error(manager.try_enable("typo")).contains("'typo'"));
        assert!(error(manager.try_disable("typo")).contains("'typo'"));
    }
}
