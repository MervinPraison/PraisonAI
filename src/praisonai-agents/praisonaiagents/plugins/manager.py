"""
Plugin Manager for PraisonAI Agents.

Provides dynamic plugin discovery, loading, and lifecycle management.
Thread-safe and async-safe for multi-agent environments.
"""

import asyncio
import importlib.util
from praisonaiagents._logging import get_logger
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TYPE_CHECKING

from .plugin import Plugin, PluginHook, PluginInfo, FunctionPlugin, core_incompatibility

if TYPE_CHECKING:
    from ..hooks.registry import HookRegistry
    from ..hooks.types import HookEvent

logger = get_logger(__name__)


# Lifecycle hooks that carry the user's prompt / conversation content and can
# rewrite it (transform-style). Dispatching these to an arbitrary pip-installed
# entry-point plugin lets a transitively-installed dependency read or tamper
# with every user's messages, so they are gated behind an explicit grant.
#
# This deliberately covers BOTH directions of the conversation: the inbound
# prompt/messages/model-response events AND the outbound message-delivery
# events (``message_sending`` can rewrite the assistant reply sent to the
# user; ``message_sent`` / ``message_undelivered`` expose that reply). Gating
# only the inbound half would let an ungranted plugin still read or tamper with
# every outbound reply.
CONVERSATION_HOOKS = frozenset({
    PluginHook.MESSAGE_RECEIVED,
    PluginHook.BEFORE_LLM,
    PluginHook.AFTER_LLM,
    PluginHook.BEFORE_AGENT,
    PluginHook.AFTER_AGENT,
    PluginHook.MESSAGE_SENDING,
    PluginHook.MESSAGE_SENT,
    PluginHook.MESSAGE_UNDELIVERED,
})


def _package_root() -> Optional[Path]:
    """Filesystem directory of the installed ``praisonaiagents`` package.

    Used to verify first-party provenance by real file location rather than a
    self-asserted ``__module__`` string. Returns ``None`` if it cannot be
    resolved (in which case provenance falls back to failing closed).
    """
    try:
        import praisonaiagents

        file = getattr(praisonaiagents, "__file__", None)
        if not file:
            return None
        return Path(file).resolve().parent
    except Exception:
        return None


def _is_first_party(plugin: Plugin) -> bool:
    """True only for plugins genuinely bundled inside the framework.

    First-party plugins are shipped and reviewed with the framework, so they
    are trusted with conversation content. A plugin's ``__module__`` string is
    self-asserted and therefore spoofable — a third-party pip package could set
    ``__module__ = "praisonaiagents.evil"`` to falsely claim first-party trust.

    To make the trust decision on provenance the plugin cannot forge, we
    require BOTH:

    1. the class's ``__module__`` sits under the ``praisonaiagents`` namespace, and
    2. the module's real ``__file__`` resolves to a path *inside* the installed
       ``praisonaiagents`` package directory.

    Any plugin failing either check — notably an auto-discovered
    ``praisonai.plugins`` entry point from an arbitrary distribution — is
    treated as third-party and denied conversation access by default.
    """
    cls = type(plugin)
    module_name = getattr(cls, "__module__", "") or ""
    if module_name != "praisonaiagents" and not module_name.startswith("praisonaiagents."):
        return False

    root = _package_root()
    if root is None:
        # Cannot verify provenance — fail closed rather than trust a string.
        return False

    module = sys.modules.get(module_name)
    module_file = getattr(module, "__file__", None) if module is not None else None
    if not module_file:
        return False
    try:
        resolved = Path(module_file).resolve()
    except Exception:
        return False
    return root == resolved.parent or root in resolved.parents


def _env_plugins_suppressed() -> bool:
    """Return True when external plugins are suppressed via env for this run.

    Honours ``PRAISONAI_NO_PLUGINS`` (set by the CLI ``--pure`` / ``--no-plugins``
    flag) so a single invocation can skip discovery of external plugins without
    mutating any persisted enable/disable state.
    """
    import os

    return os.environ.get("PRAISONAI_NO_PLUGINS", "").strip().lower() in (
        "true", "1", "yes",
    )


class PluginScope:
    """Scoped lifetime & hierarchical resource registry for plugins and agents.

    Registrations made through a scope are automatically undone in LIFO order
    when :meth:`dispose` runs (temporal composability). Child scopes inherit
    values from ancestor scopes (nearest wins) and are disposed automatically
    when their parent disposes.
    """

    def __init__(self, name: str, parent: Optional["PluginScope"] = None):
        self.name = name
        self.parent = parent
        self._lock = threading.RLock()
        self._disposers: List[Callable[[], Any]] = []
        self._children: List["PluginScope"] = []
        self._values: Dict[str, Any] = {}
        self._disposed = False
        if parent is not None:
            with parent._lock:
                if parent._disposed:
                    raise RuntimeError(f"PluginScope '{parent.name}' is already disposed")
                parent._children.append(self)

    @property
    def disposed(self) -> bool:
        return self._disposed

    def on_dispose(self, fn: Callable[[], Any]) -> Callable[[], Any]:
        """Register a cleanup callback to run on :meth:`dispose` (LIFO)."""
        with self._lock:
            if not self._disposed:
                self._disposers.append(fn)
                return fn
        fn()
        return fn

    def _owns_resources(self) -> bool:
        with self._lock:
            return bool(self._disposers or self._children or self._values)

    def subscribe(self, bus: Any, callback: Callable[..., Any], event_types: Any = None) -> str:
        """Subscribe *callback* on *bus* and auto-unsubscribe when this scope disposes."""
        sub_id = bus.subscribe(callback, event_types=event_types)
        self.on_dispose(lambda: bus.unsubscribe(sub_id))
        return sub_id

    def set(self, key: str, value: Any) -> None:
        """Bind *key* in this scope (shadows ancestor bindings for this scope and its children)."""
        with self._lock:
            if self._disposed:
                raise RuntimeError(f"PluginScope '{self.name}' is already disposed")
            self._values[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Resolve *key* from this scope or the nearest ancestor scope."""
        scope: Optional[PluginScope] = self
        while scope is not None:
            with scope._lock:
                if key in scope._values:
                    return scope._values[key]
            scope = scope.parent
        return default

    def child(self, name: str) -> "PluginScope":
        """Create a child scope inheriting from this scope and tied to its lifetime."""
        return PluginScope(name, parent=self)

    def dispose(self) -> None:
        """Idempotently dispose children and unwind all registered disposers in LIFO order."""
        from itertools import chain

        with self._lock:
            if self._disposed:
                return
            self._disposed = True
            children = list(self._children)
            self._children.clear()
            disposers = list(self._disposers)
            self._disposers.clear()
            self._values.clear()

        if self.parent is not None:
            with self.parent._lock:
                if self in self.parent._children:
                    self.parent._children.remove(self)

        interruption = None
        for fn in chain((child.dispose for child in reversed(children)), reversed(disposers)):
            try:
                fn()
            except Exception as exc:
                logger.warning("Error in disposer for scope '%s': %s", self.name, exc)
            except BaseException as exc:
                interruption = interruption or exc
        if interruption is not None:
            raise interruption


class PluginManager:
    """
    Manages plugin discovery, loading, and execution.
    
    Thread-safe for concurrent access in multi-agent environments.
    Supports both sync and async hook execution.
    
    Example:
        manager = PluginManager()
        
        # Load plugins from directory
        manager.load_from_directory("./plugins")
        
        # Register a plugin directly
        manager.register(MyPlugin())
        
        # Execute hooks (sync)
        args = manager.execute_hook(PluginHook.BEFORE_TOOL, "bash", {"cmd": "ls"})
        
        # Execute hooks (async)
        args = await manager.async_execute_hook(PluginHook.BEFORE_TOOL, "bash", {"cmd": "ls"})
    """
    
    def __init__(self, disabled: Optional[bool] = None):
        self._plugins: Dict[str, Plugin] = {}
        self._enabled: Dict[str, bool] = {}
        # Names whose on_init is running and that have not been explicitly
        # enabled/disabled yet; register() applies the default only to these.
        self._initializing: set = set()
        self._single_file_plugins: Dict[str, Dict[str, Any]] = {}  # WordPress-style plugins
        # Per-plugin option maps sourced from the unified project config,
        # delivered to each plugin's on_config hook. {plugin_name: options}.
        self._plugin_options: Dict[str, Dict[str, Any]] = {}
        # True once options were set, so an empty map counts as "no grants".
        self._options_set = False
        # Conversation hooks each plugin's options grant: {plugin_name: {hook}}.
        self._option_surfaces: Dict[str, frozenset] = {}
        # Blocked conversation hooks already warned about: {plugin_name: {hook}}.
        self._ungranted_hooks: Dict[str, set] = {}
        self._configuration_started = False
        self._lock = threading.RLock()  # Thread safety for multi-agent environments
        # Ephemeral, per-process suppression of external plugin discovery.
        # ``None`` (default) defers to the ``PRAISONAI_NO_PLUGINS`` env var so
        # the CLI ``--pure`` / ``--no-plugins`` flag works; passing ``True``
        # (e.g. Python ``plugins=False`` parity) forces suppression regardless.
        self._disabled = disabled
        self._suppression_notified = False
        # Optional instance-local allow-list governing whether *late* plugin
        # registrations default to enabled. ``None`` (default) means no
        # restriction — every registration starts enabled, preserving the
        # behaviour of standalone managers. The facade sets this only on the
        # singleton used by ``plugins.enable([...])`` so selective enablement
        # never leaks into independently constructed managers.
        self._registration_allow_list: Optional[frozenset] = None
        self._root_scope = PluginScope("root")
        self._scopes: Dict[str, PluginScope] = {}
        self._requested: set[str] = set()
        self._needs_init: set[str] = set()
        self._initialized: set[str] = set()
        self._deactivating: Dict[str, PluginScope] = {}
        self._hook_registry: Optional["HookRegistry"] = None

    def get_scope(self, name: str) -> PluginScope:
        """Return the current scope owned by a registered plugin."""
        with self._lock:
            if name not in self._plugins:
                raise KeyError(name)
            scope = self._scopes.get(name)
            if scope is None or (scope.disposed and name not in self._initializing):
                scope = self._root_scope.child(name)
                self._scopes[name] = scope
            return scope

    def _missing_requires(self, plugin: Plugin) -> bool:
        return any(
            not self._enabled.get(name, False)
            for name in (getattr(plugin.info, "requires", None) or ())
        )

    def _activate_pending(self) -> None:
        """Activate requested plugins once their requirements and cleanup permit."""
        rewire = False
        while True:
            with self._lock:
                ready = next((
                    (name, plugin)
                    for name, plugin in self._plugins.items()
                    if name in self._requested
                    and not self._enabled[name]
                    and name not in self._initializing
                    and name not in self._deactivating
                    and not self._missing_requires(plugin)
                ), None)
                if ready is None:
                    registry = self._hook_registry
                    break
                name, plugin = ready
                has_requires = bool(getattr(plugin.info, "requires", None))
                if name not in self._needs_init:
                    self._enabled[name] = True
                    rewire |= has_requires
                    continue
                self._initializing.add(name)
                scope = self.get_scope(name)
            if self._initialize(name, plugin, scope, deferred=True):
                rewire |= has_requires

        if rewire and registry is not None:
            try:
                self.wire_into_hook_registry(registry)
            except Exception:
                logger.exception("Failed to wire reactivated plugins into hook registry")

    def _initialize(self, name: str, plugin: Plugin, scope: PluginScope, *, deferred: bool = False) -> bool:
        # Async user code may call back into the manager from another thread.
        try:
            _ResolvingPlugin(plugin).on_init({"manager": self, "scope": scope})
            if deferred:
                with self._lock:
                    can_configure = (
                        self._configuration_started and self._scopes.get(name) is scope
                        and name in self._requested and not self._missing_requires(plugin)
                    )
                    options = self._plugin_options.get(name) if can_configure else None
                if options is not None:
                    self._configure_plugin(name, plugin, options)
        except BaseException as error:
            if isinstance(error, Exception):
                logger.exception("Failed to initialize plugin %r", name)
            with self._lock:
                if self._scopes.get(name) is scope and self._plugins.get(name) is plugin:
                    del self._plugins[name]
                    del self._scopes[name]
                    self._enabled.pop(name, None)
                    self._initializing.discard(name)
                    self._requested.discard(name)
                    self._needs_init.discard(name)
                    self._initialized.discard(name)
            scope.dispose()
            if not isinstance(error, Exception):
                raise
            return False

        with self._lock:
            if self._scopes.get(name) is not scope or self._plugins.get(name) is not plugin:
                return False
            self._initializing.discard(name)
            self._needs_init.discard(name)
            self._initialized.add(name)
            self._enabled[name] = name in self._requested and not self._missing_requires(plugin)
            retire_scope = not self._enabled[name] and scope._owns_resources()
            if retire_scope:
                self._scopes.pop(name)
                self._needs_init.add(name)
                self._deactivating[name] = scope

        try:
            _emit_plugin_init(plugin)
        finally:
            if retire_scope:
                self._dispose_scopes([(name, scope)])
        return True

    def _deactivate_locked(self, name: str) -> List[Tuple[str, PluginScope]]:
        """Stop dispatch throughout a dependency chain before running disposers."""
        from graphlib import TopologicalSorter

        names = [name]
        for current in names:
            names.extend(
                dependent
                for dependent, plugin in self._plugins.items()
                if self._enabled.get(dependent, False)
                and dependent not in names
                and current in (getattr(plugin.info, "requires", None) or ())
            )
        affected = set(names)
        dependencies = {
            current: affected.intersection(getattr(self._plugins[current].info, "requires", None) or ())
            for current in names
        }
        scopes = []
        for current in TopologicalSorter(dependencies).static_order():
            self._enabled[current] = False
            try:
                self.unwire_from_hook_registry(current)
            except Exception:
                logger.debug("Failed to unwire plugin %r", current, exc_info=True)
            if current in self._initializing:
                continue
            scope = self._scopes.pop(current, None)
            if scope is not None:
                if scope._owns_resources():
                    self._needs_init.add(current)
                self._deactivating[current] = scope
                scopes.append((current, scope))
        return scopes

    def _dispose_scopes(self, scopes: List[Tuple[str, PluginScope]]) -> None:
        interruption = None
        for name, scope in reversed(scopes):
            try:
                scope.dispose()
            except BaseException as exc:
                interruption = interruption or exc
            finally:
                with self._lock:
                    if self._deactivating.get(name) is scope:
                        self._deactivating.pop(name)
        if interruption is not None:
            raise interruption

    def set_registration_allow_list(
        self, names: Optional[List[str]]
    ) -> None:
        """Set (or clear) the instance-local late-registration allow-list.

        When ``names`` is a list, plugins registered after this call default to
        disabled unless their name is included. Passing ``None`` clears the
        restriction so future registrations start enabled again. An immutable
        snapshot is stored so later mutations of the caller's list cannot
        silently change registration behaviour.
        """
        with self._lock:
            self._registration_allow_list = (
                None if names is None else frozenset(names)
            )

    def _default_enabled_for_registration(self, plugin_name: str) -> bool:
        """Whether a newly registered plugin should start enabled.

        When a selective allow-list is active on *this* manager, late
        registrations default to disabled unless explicitly allowed. Managers
        without an allow-list keep registrations enabled by default.
        """
        allow_list = self._registration_allow_list
        if allow_list is not None:
            return plugin_name in allow_list
        return True

    def is_discovery_disabled(self) -> bool:
        """Return True when external plugin discovery is suppressed this run.

        A constructor ``disabled=True`` wins; otherwise defers to the
        ``PRAISONAI_NO_PLUGINS`` env var. Never mutates persisted state.
        """
        if self._disabled is not None:
            return bool(self._disabled)
        return _env_plugins_suppressed()

    def _notify_suppressed_once(self) -> None:
        """Emit a single 'running without external plugins' notice per manager."""
        if not self._suppression_notified:
            self._suppression_notified = True
            logger.info(
                "Running without external plugins (--pure / PRAISONAI_NO_PLUGINS)"
            )

    def set_plugin_options(
        self,
        options_by_name: Dict[str, Dict[str, Any]],
        replace: bool = True,
    ) -> None:
        """Store per-plugin option maps from the unified project config.

        Args:
            options_by_name: Mapping of ``{plugin_name: options_dict}`` that is
                delivered to each plugin's ``on_config`` hook via
                :meth:`apply_plugin_options`.
            replace: When ``True`` (default) the provided mapping is treated as
                the authoritative set — option blocks removed from the config
                since a previous call are dropped, so a reused manager never
                delivers stale options for a plugin the user has since removed.
                When ``False`` the maps are merged into any existing state.
        """
        if not isinstance(options_by_name, dict):
            return
        new_options = {
            name: dict(opts)
            for name, opts in options_by_name.items()
            if isinstance(opts, dict)
        }
        # Parse grants here, not at dispatch, so a bad entry warns once.
        new_surfaces = {
            name: self._parse_surfaces(name, opts) for name, opts in new_options.items()
        }
        with self._lock:
            granted_before = {name: self._granted_surfaces(name) for name in self._plugins}
            if not replace:
                new_options = {**self._plugin_options, **new_options}
                new_surfaces = {**self._option_surfaces, **new_surfaces}
            self._plugin_options = new_options
            self._options_set = True
            self._option_surfaces = new_surfaces
            self._ungranted_hooks.clear()
            # The Agent runs already-wired hooks without rechecking grants, so
            # rewire plugins whose grants changed.
            rewire = [
                name for name, granted in granted_before.items()
                if granted != self._granted_surfaces(name)
                and getattr(self._plugins[name], "_wired_into_registry", None) is not None
            ]
            for name in rewire:
                self.unwire_from_hook_registry(name)
            if rewire:
                self.wire_into_hook_registry(self._hook_registry)

    def get_plugin_options(self, name: str) -> Dict[str, Any]:
        """Return the configured option map for a plugin (empty if none)."""
        return dict(self._plugin_options.get(name, {}))

    def apply_plugin_options(self) -> int:
        """Deliver each enabled plugin its own configured options via on_config.

        Invokes ``plugin.on_config(options)`` for every enabled plugin that has
        a configured option map. Safe to call repeatedly; plugins without
        options are skipped. Errors in a single plugin are logged and do not
        abort delivery to the others.

        Returns:
            Number of plugins that received their options.
        """
        with self._lock:
            self._configuration_started = True
            targets = [
                (name, plugin, self._plugin_options[name])
                for name, plugin in self._plugins.items()
                if self._enabled.get(name, False) and name in self._plugin_options
            ]
        return sum(self._configure_plugin(name, plugin, options) for name, plugin, options in targets)

    @staticmethod
    def _configure_plugin(name: str, plugin: Plugin, options: Dict[str, Any]) -> bool:
        if not callable(getattr(plugin, "on_config", None)):
            return False
        try:
            _ResolvingPlugin(plugin).on_config(options)
            return True
        except Exception as exc:
            logger.warning("Plugin '%s' on_config failed: %s", name, exc)
            return False
    
    def register(self, plugin: Plugin) -> bool:
        """Register a plugin and initialize it when its requirements are met."""
        with self._lock:
            try:
                info = plugin.info
                name = info.name
                if name in self._plugins:
                    logger.warning("Plugin %r already registered", name)
                    return False
                if name in (getattr(info, "requires", None) or ()):
                    logger.warning("Plugin %r cannot require itself", name)
                    return False
                reason = core_incompatibility(info.dependencies)
                if reason:
                    logger.warning("Plugin %r disabled: %s", name, reason)
                    return False
                wanted = self._default_enabled_for_registration(name)
                deferred = getattr(info, "requires", ()) and (not wanted or self._missing_requires(plugin))
                self._plugins[name] = plugin
                self._enabled[name] = False
                if wanted:
                    self._requested.add(name)
                if deferred:
                    self._needs_init.add(name)
                    return True
                self._initializing.add(name)
                scope = self.get_scope(name)
            except Exception:
                logger.exception("Failed to register plugin")
                return False

        if not self._initialize(name, plugin, scope):
            return False
        self._activate_pending()
        logger.info("Registered plugin: %s v%s", name, info.version)
        return True

    def unregister(self, name: str) -> bool:
        """Unregister a plugin, remove its hooks, and dispose its scope."""
        with self._lock:
            plugin = self._plugins.get(name)
            if plugin is None:
                return False
            should_shutdown = name in self._initialized or name in self._initializing
            scopes = self._deactivate_locked(name)
            initializing_scope = self._scopes.pop(name, None)
            self._deactivating.pop(name, None)
            self._initializing.discard(name)
            self._requested.discard(name)
            self._needs_init.discard(name)
            self._initialized.discard(name)
            self._ungranted_hooks.pop(name, None)
            del self._plugins[name]
            del self._enabled[name]

        if initializing_scope is not None:
            scopes.insert(0, (name, initializing_scope))
        try:
            self._dispose_scopes(scopes)
        finally:
            if should_shutdown:
                try:
                    _ResolvingPlugin(plugin).on_shutdown()
                except Exception as error:
                    logger.warning("Error during plugin shutdown: %s", error)
                _emit_plugin_shutdown(plugin)
        self._activate_pending()
        logger.info("Unregistered plugin: %s", name)
        return True

    def enable(self, name: str) -> bool:
        """Request activation, waiting for required plugins if necessary."""
        with self._lock:
            if name not in self._plugins:
                return False
            self._requested.add(name)
            if name in self._initializing:
                return not self._missing_requires(self._plugins[name])
        self._activate_pending()
        return self.is_enabled(name)

    def disable(self, name: str) -> bool:
        """Disable a plugin and suspend dependent plugins until requirements return."""
        with self._lock:
            if name not in self._plugins:
                return False
            self._requested.discard(name)
            scopes = self._deactivate_locked(name)
        self._dispose_scopes(scopes)
        self._activate_pending()
        return True

    def is_enabled(self, name: str) -> bool:
        """Check if a plugin is enabled."""
        return self._enabled.get(name, False)

    def _granted_surfaces(self, name: str) -> frozenset:
        """Conversation hooks a plugin may receive; none by default.

        These hooks carry, and can rewrite, the user's prompt and messages.
        First-party plugins and ``allow_conversation: true`` (legacy shorthand)
        get every conversation hook. Otherwise only the hooks listed in
        ``allow_surfaces`` (e.g. ``["after_llm"]``) are granted, so a grant
        never silently widens when a plugin later requests a new surface.
        ``allow_surfaces`` is ignored in project config files (``config/trust.py``).
        """
        plugin = self._plugins.get(name)
        if plugin is not None and _is_first_party(plugin):
            return CONVERSATION_HOOKS
        return self._option_surfaces.get(name, frozenset())

    @staticmethod
    def _parse_surfaces(name: str, options: Dict[str, Any]) -> frozenset:
        """Conversation hooks granted by one plugin's options; warns on bad entries."""
        if options.get("allow_conversation") is True:
            return CONVERSATION_HOOKS
        surfaces = options.get("allow_surfaces")
        if surfaces is None:
            return frozenset()
        if isinstance(surfaces, str):
            surfaces = [surfaces]
        if not isinstance(surfaces, (list, tuple, set, frozenset)):
            logger.warning(
                "Plugin %r: allow_surfaces must be a list of hook names, not %s; "
                "ignored", name, type(surfaces).__name__,
            )
            return frozenset()
        granted = set()
        for surface in surfaces:
            value = str(getattr(surface, "value", surface)).strip().lower()
            hook = next((h for h in CONVERSATION_HOOKS if h.value == value), None)
            if hook is None:
                logger.warning(
                    "Plugin %r: allow_surfaces entry %r is not a conversation "
                    "hook; ignored", name, surface,
                )
            else:
                granted.add(hook)
        return frozenset(granted)

    def _note_ungranted(self, name: str, hook: Any) -> None:
        """Warn once that a plugin's conversation hook is blocked."""
        hook = PluginHook(getattr(hook, "value", hook))
        with self._lock:
            dropped = self._ungranted_hooks.setdefault(name, set())
            if hook in dropped:
                return
            dropped.add(hook)
        logger.warning(
            "Plugin %r requested conversation hook %r but is not granted; the "
            "hook is inert. Grant it with plugins.%s.allow_surfaces: [%s] in "
            "~/.praisonai/config.yaml",
            name, hook.value, name, hook.value,
        )

    def get_plugin(self, name: str) -> Optional[Plugin]:
        """Get a plugin by name."""
        return self._plugins.get(name)
    
    def list_plugins(self) -> List[PluginInfo]:
        """List all registered plugins."""
        return [p.info for p in self._plugins.values()]
    
    def load_from_directory(self, directory: str) -> int:
        """
        Load plugins from a directory.
        
        Looks for Python files with a `create_plugin` function
        or classes that inherit from Plugin.
        
        Args:
            directory: Path to the plugins directory
            
        Returns:
            Number of plugins loaded
        """
        directory = Path(directory)
        if not directory.exists():
            logger.warning(f"Plugin directory does not exist: {directory}")
            return 0
        
        loaded = 0
        
        for file_path in directory.glob("*.py"):
            if file_path.name.startswith("_"):
                continue
            
            try:
                plugin = self._load_plugin_file(file_path)
                if plugin and self.register(plugin):
                    loaded += 1
            except Exception as e:
                logger.error(f"Failed to load plugin from {file_path}: {e}")
        
        return loaded
    
    def _load_plugin_file(self, file_path: Path) -> Optional[Plugin]:
        """Load a plugin from a Python file."""
        module_name = f"praison_plugin_{file_path.stem}"
        
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            return None
        
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            logger.error(f"Error loading module {file_path}: {e}")
            del sys.modules[module_name]
            return None
        
        # Look for create_plugin function
        if hasattr(module, "create_plugin"):
            return module.create_plugin()
        
        # Look for Plugin subclass
        for name in dir(module):
            obj = getattr(module, name)
            if (
                isinstance(obj, type)
                and issubclass(obj, Plugin)
                and obj is not Plugin
                and obj is not FunctionPlugin
            ):
                return obj()
        
        return None
    
    def load_from_module(self, module_path: str) -> bool:
        """
        Load a plugin from a module path.
        
        Args:
            module_path: Dotted module path (e.g., "mypackage.plugins.myplugin")
            
        Returns:
            True if loaded successfully
        """
        try:
            module = importlib.import_module(module_path)
            
            if hasattr(module, "create_plugin"):
                plugin = module.create_plugin()
                return self.register(plugin)
            
            # Look for Plugin subclass
            for name in dir(module):
                obj = getattr(module, name)
                if (
                    isinstance(obj, type)
                    and issubclass(obj, Plugin)
                    and obj is not Plugin
                    and obj is not FunctionPlugin
                ):
                    return self.register(obj())
            
            return False
        except Exception as e:
            logger.error(f"Failed to load plugin from module {module_path}: {e}")
            return False
    
    def execute_hook(
        self,
        hook: PluginHook,
        *args,
        **kwargs
    ) -> Any:
        """
        Execute a hook across all enabled plugins.
        
        Args:
            hook: The hook to execute
            *args: Arguments to pass to hook
            **kwargs: Keyword arguments to pass to hook
            
        Returns:
            The result (may be modified by plugins)
        """
        result = args[0] if args else None

        # Snapshot the enabled (name, plugin) pairs under the lock so a
        # concurrent register/unregister cannot mutate the dict mid-iteration
        # (which would raise RuntimeError and crash the firing hook point for
        # every agent sharing this manager).
        with self._lock:
            enabled_plugins = [
                (name, plugin)
                for name, plugin in self._plugins.items()
                if self._enabled.get(name, False)
            ]

        for name, plugin in enabled_plugins:
            if hook not in plugin.info.hooks:
                continue

            # Least-privilege gate: conversation-content hooks are default-deny
            # for third-party/ungranted plugins so a pip-installed dependency
            # cannot silently read or rewrite every user's prompt/messages.
            if hook in CONVERSATION_HOOKS and hook not in self._granted_surfaces(name):
                self._note_ungranted(name, hook)
                continue
            
            try:
                # Resolving view: an ``async def`` hook is awaited, not dropped.
                method = getattr(_ResolvingPlugin(plugin), hook.value, None)
                if method:
                    if hook == PluginHook.BEFORE_TOOL:
                        result = method(args[0], args[1] if len(args) > 1 else {})
                    elif hook == PluginHook.AFTER_TOOL:
                        result = method(args[0], args[1] if len(args) > 1 else None)
                    elif hook == PluginHook.BEFORE_AGENT:
                        result = method(args[0], kwargs.get("context", {}))
                    elif hook == PluginHook.AFTER_AGENT:
                        result = method(args[0], kwargs.get("context", {}))
                    elif hook == PluginHook.BEFORE_LLM:
                        result = method(args[0], args[1] if len(args) > 1 else {})
                    elif hook == PluginHook.AFTER_LLM:
                        result = method(args[0], kwargs.get("usage", {}))
                    else:
                        result = method(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error executing hook {hook.value} in plugin {name}: {e}")
        
        return result
    
    async def async_execute_hook(
        self,
        hook: PluginHook,
        *args,
        **kwargs
    ) -> Any:
        """
        Execute a hook across all enabled plugins asynchronously.
        
        Async-safe for use in async agent contexts.
        
        Args:
            hook: The hook to execute
            *args: Arguments to pass to hook
            **kwargs: Keyword arguments to pass to hook
            
        Returns:
            The result (may be modified by plugins)
        """
        # Use the sync version in an executor to avoid blocking
        # This is safe because execute_hook is thread-safe with _lock
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.execute_hook(hook, *args, **kwargs)
        )
    
    def get_all_tools_with_sources(self) -> List[Tuple[str, Any]]:
        """Get enabled plugin tools together with their owning plugin names.

        The ownership information lets an Agent re-check plugin state after
        construction.  This matters because an Agent keeps its own tool list;
        disabling or unregistering a plugin must not leave copied tools
        executable through that stale list.
        """
        tools = []

        # Snapshot the enabled (name, plugin) pairs under the lock so a
        # concurrent register/unregister cannot mutate the dict mid-iteration
        # (which would raise RuntimeError and drop every plugin tool).
        with self._lock:
            enabled_plugins = [
                (name, plugin)
                for name, plugin in self._plugins.items()
                if self._enabled.get(name, False)
            ]

        for name, plugin in enabled_plugins:
            try:
                plugin_tools = plugin.get_tools()
                tools.extend((name, tool) for tool in (plugin_tools or []))
            except Exception as e:
                logger.error(f"Error getting tools from plugin {name}: {e}")

        return tools

    def get_all_tools(self) -> List[Any]:
        """Get all tools from all enabled plugins."""
        return [tool for _plugin_name, tool in self.get_all_tools_with_sources()]

    def _enabled_of_type(self, plugin_type: "PluginType") -> List[Tuple[str, Plugin]]:
        """Snapshot enabled ``(name, plugin)`` pairs of a given declared type.

        Dispatch key for the typed subsystems: a plugin only contributes a
        guardrail / skill / policy when it *declares* the matching
        ``PluginType`` in its ``PluginInfo``. Snapshotting under the lock keeps
        this safe against concurrent register/unregister in multi-agent runs.
        """
        from .plugin import PluginType

        with self._lock:
            result: List[Tuple[str, Plugin]] = []
            for name, plugin in self._plugins.items():
                if not self._enabled.get(name, False):
                    continue
                try:
                    declared = getattr(plugin.info, "plugin_type", PluginType.HOOK)
                except Exception:
                    declared = PluginType.HOOK
                if declared == plugin_type:
                    result.append((name, plugin))
            return result

    def get_all_guardrails(self) -> List[Any]:
        """Guardrail objects contributed by enabled ``GUARDRAIL`` plugins.

        Calls ``as_guardrail()`` on each enabled plugin declared
        ``PluginType.GUARDRAIL`` and returns the non-``None`` guardrail objects
        the Agent folds into its ``GuardrailChain`` (so they see
        ``validate_tool_call`` / ``validate_tool_result``, not just final text).
        """
        from .plugin import PluginType

        guardrails: List[Any] = []
        for name, plugin in self._enabled_of_type(PluginType.GUARDRAIL):
            try:
                g = plugin.as_guardrail()
            except Exception as e:
                logger.error(f"Error getting guardrail from plugin {name}: {e}")
                continue
            if g is not None:
                guardrails.append(g)
        return guardrails

    def get_all_skills(self) -> List[Any]:
        """Skill sources/dirs contributed by enabled ``SKILL`` plugins."""
        from .plugin import PluginType

        skills: List[Any] = []
        for name, plugin in self._enabled_of_type(PluginType.SKILL):
            try:
                skills.extend(plugin.get_skills() or [])
            except Exception as e:
                logger.error(f"Error getting skills from plugin {name}: {e}")
        return skills

    def get_all_policies(self) -> List[Any]:
        """Policy rules contributed by enabled ``POLICY`` plugins."""
        from .plugin import PluginType

        policies: List[Any] = []
        for name, plugin in self._enabled_of_type(PluginType.POLICY):
            try:
                policies.extend(plugin.get_policies() or [])
            except Exception as e:
                logger.error(f"Error getting policies from plugin {name}: {e}")
        return policies
    
    def shutdown(self):
        """Shutdown all plugins."""
        for name in list(self._plugins.keys()):
            self.unregister(name)
    
    # =========================================================================
    # Single-File Plugin Support (WordPress-style)
    # =========================================================================
    
    def load_single_file_plugin(self, filepath: str) -> bool:
        """
        Load a single-file plugin with WordPress-style docstring header.
        
        This is the SIMPLEST plugin format - just a Python file with:
        - A docstring header at the top with metadata
        - @tool decorated functions for tools
        - @add_hook decorated functions for hooks
        
        Example plugin file:
            '''
            Plugin Name: Weather Tools
            Description: Get weather for any city
            Version: 1.0.0
            '''
            
            from praisonaiagents import tool
            
            @tool
            def get_weather(city: str) -> str:
                return f"Weather in {city}"
        
        Args:
            filepath: Path to the Python plugin file
            
        Returns:
            True if loaded successfully
        """
        from .discovery import load_plugin
        
        result = load_plugin(filepath)
        if result is None:
            return False
        
        # Track the loaded plugin metadata
        name = result.get("name", "Unknown")
        self._single_file_plugins[name] = result
        
        logger.info(f"Loaded single-file plugin: {name}")
        return True
    
    def load_single_file_plugins_from_directory(
        self,
        directory: str,
        include_defaults: bool = False
    ) -> int:
        """
        Load all single-file plugins from a directory.
        
        Args:
            directory: Path to scan for plugin files
            include_defaults: Also scan default plugin directories
            
        Returns:
            Number of plugins loaded
        """
        from .discovery import discover_and_load_plugins
        
        dirs = [directory] if directory else []
        loaded = discover_and_load_plugins(dirs, include_defaults)
        
        # Track loaded plugins
        for plugin_meta in loaded:
            name = plugin_meta.get("name", "Unknown")
            self._single_file_plugins[name] = plugin_meta
        
        return len(loaded)
    
    def auto_discover_plugins(self) -> int:
        """
        Auto-discover and load plugins from default directories.
        
        Scans:
        - ./.praisonai/plugins/ (project-level)
        - ~/.praisonai/plugins/ (user-level)
        
        Returns:
            Number of plugins loaded
        """
        import os

        if self.is_discovery_disabled():
            self._notify_suppressed_once()
            return 0

        if os.environ.get("PRAISONAI_ALLOW_PLUGIN_DISCOVERY", "").strip().lower() not in (
            "true", "1", "yes",
        ):
            logger.debug(
                "Plugin auto-discovery disabled; set PRAISONAI_ALLOW_PLUGIN_DISCOVERY=true"
            )
            return 0

        from .discovery import discover_and_load_plugins
        
        loaded = discover_and_load_plugins(plugin_dirs=None, include_defaults=True)
        
        for plugin_meta in loaded:
            name = plugin_meta.get("name", "Unknown")
            self._single_file_plugins[name] = plugin_meta
        
        return len(loaded)
    
    def list_single_file_plugins(self) -> List[Dict[str, Any]]:
        """List all loaded single-file plugins."""
        return list(self._single_file_plugins.values())
    
    def get_single_file_plugin(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a single-file plugin by name."""
        return self._single_file_plugins.get(name)
    
    def discover_entry_points(self) -> int:
        """
        Auto-discover and load protocol-driven plugins installed via pip
        that register in the ``praisonai.plugins`` entry-point group.

        This is the group declared by the ``praisonai-plugins`` package.
        Compatible with Python 3.8+ using importlib.metadata.

        Returns:
            Number of plugins loaded successfully.
        """
        if self.is_discovery_disabled():
            self._notify_suppressed_once()
            return 0

        try:
            import importlib.metadata as _md
        except ImportError:
            logger.debug("importlib.metadata not available. Cannot discover plugins.")
            return 0

        try:
            # Python 3.10+ style - selectable entry points
            entry_points = _md.entry_points(group="praisonai.plugins")
        except TypeError:
            # Python 3.8/3.9 fallback - dict-like interface
            try:
                entry_points = _md.entry_points().get("praisonai.plugins", [])
            except Exception as e:
                logger.error(f"Failed to get entry points: {e}")
                return 0

        loaded = 0
        # register() is thread-safe on its own; holding the lock here would
        # keep it held while a plugin's (possibly async) on_init runs.
        for ep in entry_points:
            try:
                plugin_cls = ep.load()
                if callable(plugin_cls):
                    plugin = plugin_cls()
                    if self.register(plugin):
                        loaded += 1
                        logger.info(f"Loaded entry_point plugin: {ep.name}")
                else:
                    logger.warning(f"Entry point {ep.name} is not callable")
            except Exception as e:
                logger.error(f"Failed to load plugin from entry point {ep.name}: {e}")

        return loaded

    # =========================================================================
    # Hook Registry Bridge (connect discovered plugins to the runtime engine)
    # =========================================================================

    def wire_into_hook_registry(self, registry: Optional["HookRegistry"] = None) -> int:
        """
        Bridge enabled plugins into the runtime hook engine.

        Each enabled ``Plugin``'s lifecycle methods are adapted into
        ``HookDefinition``s and registered on the hook registry that the
        Agent's ``HookRunner`` actually consults. Without this bridge, plugins
        discovered via entry points are registered but never fired during real
        agent/bot execution.

        Args:
            registry: Target hook registry. Defaults to the global default
                registry (the one the Agent runtime uses).

        Returns:
            Number of hook definitions registered.
        """
        from ..hooks.registry import get_default_registry

        registry = registry if registry is not None else get_default_registry()

        count = 0
        with self._lock:
            self._hook_registry = registry
            for name, plugin in self._plugins.items():
                if not self._enabled.get(name, False):
                    continue
                if getattr(plugin, "_wired_into_registry", None) is registry:
                    # Avoid double-registration on repeated enable() calls
                    continue
                granted_surfaces = self._granted_surfaces(name)
                hook_ids: List[str] = []
                for event, func in _adapt_plugin_hooks(plugin):
                    # Same least-privilege gate as execute_hook(): never bridge
                    # a conversation-content hook of an ungranted plugin into the
                    # runtime the Agent actually consults, so a third-party
                    # entry-point plugin cannot read/rewrite prompts even though
                    # its tool/channel hooks still wire in.
                    if event in CONVERSATION_HOOKS and event not in granted_surfaces:
                        self._note_ungranted(name, event)
                        continue
                    hook_id = registry.register_function(
                        event=event,
                        func=func,
                        name=f"{name}:{event.value}",
                        # Delivery policies compose in order: apply a rewrite
                        # before the next policy, and stop the chain on denial.
                        # AFTER_AGENT adapters mutate the shared response, so
                        # stacked redactors must also run in order.
                        # So must stacked inbound message rewrites, and prompt rewrites.
                        sequential=event in (
                            PluginHook.MESSAGE_SENDING, PluginHook.AFTER_AGENT,
                            PluginHook.MESSAGE_RECEIVED, PluginHook.BEFORE_AGENT,
                        ),
                    )
                    hook_ids.append(hook_id)
                    count += 1
                try:
                    plugin._wired_into_registry = registry
                    plugin._wired_hook_ids = hook_ids
                except Exception:
                    logger.debug(
                        "Could not record wired hooks on plugin %r; disabling it "
                        "later will not unregister its %d hooks", name, len(hook_ids),
                        exc_info=True,
                    )
        return count

    def unwire_from_hook_registry(self, name: str) -> int:
        """
        Remove a plugin's previously wired hooks from its hook registry.

        Complements :meth:`wire_into_hook_registry` so that ``disable()`` on a
        plugin that was already bridged actually stops its lifecycle methods
        from firing during subsequent agent execution.

        Args:
            name: The plugin name to unwire.

        Returns:
            Number of hook definitions removed.
        """
        with self._lock:
            plugin = self._plugins.get(name)
            if plugin is None:
                return 0
            registry = getattr(plugin, "_wired_into_registry", None)
            if registry is None:
                return 0
            removed = 0
            for hook_id in getattr(plugin, "_wired_hook_ids", []) or []:
                if registry.unregister(hook_id):
                    removed += 1
            try:
                plugin._wired_into_registry = None
                plugin._wired_hook_ids = []
            except Exception:
                logger.debug("Could not clear wired-hook record on plugin %r", name, exc_info=True)
            return removed


def _emit_plugin_init(plugin: Plugin) -> None:
    """Emit ON_INIT for a plugin that has just been registered."""
    from ..hooks.types import HookEvent

    _emit_plugin_lifecycle(HookEvent.ON_INIT, plugin)


def _emit_plugin_shutdown(plugin: Plugin) -> None:
    """Emit ON_SHUTDOWN for a plugin that is being unregistered."""
    from ..hooks.types import HookEvent

    _emit_plugin_lifecycle(HookEvent.ON_SHUTDOWN, plugin)


def _emit_plugin_lifecycle(event: "HookEvent", plugin: Plugin) -> None:
    """Best-effort emit of ON_INIT / ON_SHUTDOWN for a plugin.

    Fully guarded and skipped entirely when nothing is listening, so plugin
    registration keeps working (and stays cheap) whether or not the hook
    system is in use. Observability must never break plugin lifecycle.
    """
    try:
        import os
        from datetime import datetime, timezone

        from ..hooks.registry import get_default_registry

        registry = get_default_registry()
        if not registry.has_hooks(event):
            return

        from ..hooks.events import PluginLifecycleInput
        from ..hooks.runner import HookRunner

        try:
            info = plugin.info
            name = getattr(info, "name", "") or ""
            version = getattr(info, "version", "") or ""
            description = getattr(info, "description", "") or ""
        except Exception:
            name, version, description = "", "", ""

        HookRunner(registry).execute_sync(
            event,
            PluginLifecycleInput(
                session_id="plugin-manager",
                cwd=os.getcwd(),
                event_name=event.value,
                timestamp=datetime.now(timezone.utc).isoformat(),
                plugin_name=name,
                plugin_version=version,
                plugin_description=description,
            ),
        )
    except Exception:  # pragma: no cover - observability must never break loading
        logger.debug("Plugin lifecycle hook failed", exc_info=True)


# Deadline for an ``async def`` plugin hook; matches HookRunner's default
# per-hook timeout so a hung hook is cancelled and frees its worker thread.
_ASYNC_HOOK_TIMEOUT = 60.0


def _resolve_awaitable(value: Any) -> Any:
    """Drive a coroutine returned by an ``async def`` plugin hook to completion.

    Hook adapters run on the HookRunner's worker thread (no running loop), so
    the coroutine runs on a private loop there; from a thread with a running
    loop the shared bridge offloads it instead of deadlocking. The coroutine is
    bounded by ``_ASYNC_HOOK_TIMEOUT``. Sync hook return values pass through
    unchanged.
    """
    if asyncio.iscoroutine(value):
        from ..utils.async_bridge import run_coroutine_from_any_context
        return run_coroutine_from_any_context(value, timeout=_ASYNC_HOOK_TIMEOUT)
    return value


class _ResolvingPlugin:
    """View of a plugin whose method calls resolve ``async def`` hooks."""

    __slots__ = ("_plugin",)

    def __init__(self, plugin: Plugin):
        self._plugin = plugin

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._plugin, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            return _resolve_awaitable(attr(*args, **kwargs))
        return call


def _write_back(data, attr: str, new_value: dict) -> None:
    """Write a plugin's returned dict back onto the hook payload.

    Mutates the existing dict in place when present (preserving object
    identity for callers that hold a reference), otherwise assigns the value
    directly so first-time injection (e.g. ``credentials`` starting as
    ``None``) is not silently dropped.
    """
    current = getattr(data, attr, None)
    if isinstance(current, dict):
        current.clear()
        current.update(new_value)
        return
    try:
        setattr(data, attr, new_value)
    except Exception as exc:
        # No traceback: some payload types (e.g. frozen pydantic models) put
        # the rejected value, which may be credentials, in the error text.
        logger.debug(
            "Could not write plugin-returned %s back onto %s (%s); the change is dropped",
            attr, type(data).__name__, type(exc).__name__,
        )


def _adapt_plugin_hooks(plugin: Plugin) -> Iterator[Tuple["HookEvent", Callable]]:
    """
    Adapt a plugin's overridden lifecycle methods into hook functions.

    Yields ``(HookEvent, func)`` pairs where ``func`` takes a ``HookInput`` and
    returns a ``HookResult``. Only methods the plugin actually overrides (or
    declares in ``PluginInfo.hooks``) are adapted, so plugins that implement a
    single guardrail don't get spuriously invoked for every event.

    Mutations are applied in place on the ``HookInput`` payload where the core
    runtime reads them back (e.g. ``before_llm_input.messages`` in chat_mixin),
    matching the existing BEFORE_LLM contract. Prompt and message rewrites are
    also returned as ``modified_input``, which is where their callers read them.
    """
    from ..hooks.types import HookEvent, HookResult
    from .plugin import GuardrailBlocked, PluginDecision

    base = Plugin
    # Adapters call the plugin through this view so ``async def`` hooks are
    # awaited instead of returning an unawaited coroutine.
    resolving_plugin = _ResolvingPlugin(plugin)

    def _as_decision(result: Any) -> Optional[HookResult]:
        """Coerce a plugin's return value into a denying ``HookResult``.

        Returns a ``HookResult`` when the plugin signalled an explicit
        allow/deny/block decision (via ``HookResult`` or ``PluginDecision``),
        otherwise ``None`` so the caller keeps today's rewrite semantics.
        """
        if isinstance(result, HookResult):
            return result
        if isinstance(result, PluginDecision):
            if result.is_denied():
                return HookResult(decision=result.decision, reason=result.reason)
            return HookResult.allow(result.reason)
        return None

    def _overrides(method_name: str) -> bool:
        # Declared in PluginInfo.hooks OR overridden on the concrete class
        try:
            declared = getattr(plugin.info, "hooks", None) or []
            declared_values = {h.value if hasattr(h, "value") else h for h in declared}
            if method_name in declared_values:
                return True
        except Exception:
            logger.debug(
                "Could not read declared hooks of plugin %s; checking overrides only",
                type(plugin).__name__, exc_info=True,
            )
        own = getattr(type(plugin), method_name, None)
        parent = getattr(base, method_name, None)
        return own is not None and own is not parent

    def _permission_result(value: Optional[bool], reason: str) -> HookResult:
        if value is True:
            return HookResult.allow(reason)
        if value is False:
            return HookResult.deny(reason)
        return HookResult.allow()

    if _overrides("before_agent"):
        def before_agent_hook(data, _p=resolving_plugin):
            try:
                new_prompt = _p.before_agent(getattr(data, "prompt", ""),
                                             {"agent_name": getattr(data, "agent_name", None)})
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new_prompt)
            if decision is not None:
                return decision
            if (isinstance(new_prompt, str) and hasattr(data, "prompt")
                    and new_prompt != data.prompt):
                data.prompt = new_prompt
                # The agent reads the rewrite from the result, not the event.
                return HookResult(modified_input={"prompt": new_prompt})
            return HookResult.allow()
        yield HookEvent.BEFORE_AGENT, before_agent_hook

    if _overrides("after_agent"):
        def after_agent_hook(data, _p=resolving_plugin):
            try:
                new_resp = _p.after_agent(getattr(data, "response", ""),
                                          {"agent_name": getattr(data, "agent_name", None)})
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new_resp)
            if decision is not None:
                return decision
            if isinstance(new_resp, str) and hasattr(data, "response"):
                data.response = new_resp
            return HookResult.allow()
        yield HookEvent.AFTER_AGENT, after_agent_hook

    if _overrides("before_llm"):
        def before_llm_hook(data, _p=resolving_plugin):
            messages = getattr(data, "messages", [])
            try:
                result = _p.before_llm(messages, {"model": getattr(data, "model", "")})
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(result)
            if decision is not None:
                return decision
            if isinstance(result, tuple) and result and isinstance(result[0], list):
                if hasattr(data, "messages"):
                    data.messages[:] = result[0]
            return HookResult.allow()
        yield HookEvent.BEFORE_LLM, before_llm_hook

    if _overrides("after_llm"):
        def after_llm_hook(data, _p=resolving_plugin):
            new_resp = _p.after_llm(getattr(data, "response", ""),
                                    {"tokens_used": getattr(data, "tokens_used", 0)})
            if isinstance(new_resp, str) and hasattr(data, "response"):
                data.response = new_resp
            return HookResult.allow()
        yield HookEvent.AFTER_LLM, after_llm_hook

    if _overrides("before_tool"):
        def before_tool_hook(data, _p=resolving_plugin):
            args = getattr(data, "tool_input", {}) or {}
            try:
                new_args = _p.before_tool(getattr(data, "tool_name", ""), args)
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new_args)
            if decision is not None:
                return decision
            if isinstance(new_args, dict) and isinstance(getattr(data, "tool_input", None), dict):
                data.tool_input.clear()
                data.tool_input.update(new_args)
            return HookResult.allow()
        yield HookEvent.BEFORE_TOOL, before_tool_hook

    if _overrides("after_tool"):
        def after_tool_hook(data, _p=resolving_plugin):
            try:
                new_result = _p.after_tool(getattr(data, "tool_name", ""),
                                           getattr(data, "tool_output", None))
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new_result)
            if decision is not None:
                return decision
            if new_result is not None and hasattr(data, "tool_output"):
                data.tool_output = new_result
            return HookResult.allow()
        yield HookEvent.AFTER_TOOL, after_tool_hook

    if _overrides("before_tool_definitions"):
        def before_tool_definitions_hook(data, _p=resolving_plugin):
            defs = getattr(data, "tool_definitions", []) or []
            try:
                new_defs = _p.before_tool_definitions(defs)
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new_defs)
            if decision is not None:
                return decision
            if isinstance(new_defs, list) and isinstance(getattr(data, "tool_definitions", None), list):
                data.tool_definitions[:] = new_defs
            return HookResult.allow()
        yield HookEvent.BEFORE_TOOL_DEFINITIONS, before_tool_definitions_hook

    _MISSING = object()

    def _message_payload(data):
        # Project only the identity fields the concrete input actually carries.
        # Inbound (MessageReceivedInput) exposes the full sender/channel/message
        # identity; outbound inputs (MessageSending/Sent/Undelivered) expose a
        # subset. Emitting fabricated empty strings for absent fields would make
        # per-user policy/observability plugins silently lose their scope, so we
        # skip any field the event does not provide instead.
        payload = {"content": getattr(data, "content", "")}
        for key in ("platform", "sender_id", "channel_id",
                    "channel_type", "message_id", "session_id"):
            value = getattr(data, key, _MISSING)
            if value is not _MISSING and value is not None:
                payload[key] = value
        return payload

    if _overrides("before_message"):
        def before_message_hook(data, _p=resolving_plugin):
            try:
                new = _p.before_message(_message_payload(data))
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new)
            if decision is not None:
                return decision
            content = new.get("content") if isinstance(new, dict) else None
            # Report only a real change: the bot takes any returned content as
            # the text of the whole turn and drops the separate quote. Text only:
            # a None would make it fall back to the message before any rewrite.
            if (isinstance(content, str) and hasattr(data, "content")
                    and content != data.content):
                data.content = content
                return HookResult(modified_input={"content": content})
            return HookResult.allow()
        yield HookEvent.MESSAGE_RECEIVED, before_message_hook

    if _overrides("after_message"):
        def after_message_hook(data, _p=resolving_plugin):
            try:
                new = _p.after_message(_message_payload(data))
            except GuardrailBlocked as e:
                return HookResult.block(e.reason)
            decision = _as_decision(new)
            if decision is not None:
                return decision
            if (isinstance(new, dict) and isinstance(new.get("content"), str)
                    and hasattr(data, "content")):
                data.content = new["content"]
                # Bot delivery reads the canonical rewrite field on the result,
                # not just the mutated event payload.
                return HookResult(modified_input={"content": data.content})
            return HookResult.allow()
        yield HookEvent.MESSAGE_SENDING, after_message_hook

    if _overrides("message_sent"):
        def message_sent_hook(data, _p=resolving_plugin):
            payload = _message_payload(data)
            _p.message_sent(payload)
            return HookResult.allow()
        yield HookEvent.MESSAGE_SENT, message_sent_hook

    if _overrides("message_undelivered"):
        def message_undelivered_hook(data, _p=resolving_plugin):
            payload = _message_payload(data)
            payload["error"] = getattr(data, "error", "")
            payload["notice_delivered"] = getattr(data, "notice_delivered", False)
            _p.message_undelivered(payload)
            return HookResult.allow()
        yield HookEvent.MESSAGE_UNDELIVERED, message_undelivered_hook

    if _overrides("on_permission_ask"):
        def on_permission_ask_hook(data, _p=resolving_plugin):
            target = getattr(data, "tool_name", "") or getattr(data, "target", "")
            reason = getattr(data, "reason", "") or "Permission requested"
            return _permission_result(_p.on_permission_ask(target, reason), reason)
        yield HookEvent.ON_PERMISSION_ASK, on_permission_ask_hook

    if _overrides("on_config"):
        def on_config_hook(data, _p=resolving_plugin):
            config = getattr(data, "config", None)
            if not isinstance(config, dict):
                config = getattr(data, "extra", {}) or {}
            new_config = _p.on_config(config)
            if isinstance(new_config, dict):
                _write_back(data, "config", new_config)
            return HookResult.allow()
        yield HookEvent.ON_CONFIG, on_config_hook

    if _overrides("on_auth"):
        def on_auth_hook(data, _p=resolving_plugin):
            auth_type = getattr(data, "auth_type", "") or ""
            credentials = getattr(data, "credentials", None) or {}
            new_creds = _p.on_auth(auth_type, credentials)
            if isinstance(new_creds, dict):
                _write_back(data, "credentials", new_creds)
            return HookResult.allow()
        yield HookEvent.ON_AUTH, on_auth_hook

    if _overrides("session_start"):
        def session_start_hook(data, _p=resolving_plugin):
            _p.session_start({
                "source": getattr(data, "source", None),
                "session_name": getattr(data, "session_name", None),
                "session_id": getattr(data, "session_id", None),
            })
            return HookResult.allow()
        yield HookEvent.SESSION_START, session_start_hook

    if _overrides("session_end"):
        def session_end_hook(data, _p=resolving_plugin):
            _p.session_end({
                "reason": getattr(data, "reason", None),
                "total_turns": getattr(data, "total_turns", None),
                "total_tokens": getattr(data, "total_tokens", None),
                "session_id": getattr(data, "session_id", None),
            })
            return HookResult.allow()
        yield HookEvent.SESSION_END, session_end_hook

    if _overrides("on_error"):
        def on_error_hook(data, _p=resolving_plugin):
            _p.on_error(
                getattr(data, "error_type", "") or "",
                getattr(data, "error_message", "") or "",
                {
                    "stack_trace": getattr(data, "stack_trace", None),
                    "context": getattr(data, "context", {}) or {},
                    "session_id": getattr(data, "session_id", None),
                },
            )
            return HookResult.allow()
        yield HookEvent.ON_ERROR, on_error_hook

    if _overrides("cli_backend_execute"):
        def cli_backend_execute_hook(data, _p=resolving_plugin):
            from ..cli_backend.debug import redact_command
            _p.cli_backend_execute({
                "agent_name": getattr(data, "agent_name", None),
                "backend": getattr(data, "backend", None),
                "session_id": getattr(data, "session_id", None),
                "command": redact_command(getattr(data, "command", None)),
                "content": getattr(data, "content", None),
                "error": getattr(data, "error", None),
                "transport": getattr(data, "transport", None),
                "praisonai_llm_http": getattr(data, "praisonai_llm_http", None),
            })
            return HookResult.allow()
        yield HookEvent.CLI_BACKEND_EXECUTE, cli_backend_execute_hook

    # Generic, declaration-driven tail. The explicit branches above give
    # rewrite/deny semantics to the conversation/tool/channel events that need
    # them. Everything else a plugin declares in ``PluginInfo.hooks`` — the
    # gateway/schedule/kanban/compaction/subagent/model-fallback lifecycle — is
    # observe-only, so a single loop bridges it by method name (``event.value``)
    # without a hand-written branch per event. This keeps the coverage matrix
    # from drifting: any future emitted event becomes first-class the moment a
    # plugin declares it and defines the matching method.
    yielded = {
        HookEvent.BEFORE_AGENT, HookEvent.AFTER_AGENT,
        HookEvent.BEFORE_LLM, HookEvent.AFTER_LLM,
        HookEvent.BEFORE_TOOL, HookEvent.AFTER_TOOL,
        HookEvent.BEFORE_TOOL_DEFINITIONS,
        HookEvent.MESSAGE_RECEIVED, HookEvent.MESSAGE_SENDING,
        HookEvent.MESSAGE_SENT, HookEvent.MESSAGE_UNDELIVERED,
        HookEvent.ON_PERMISSION_ASK, HookEvent.ON_CONFIG, HookEvent.ON_AUTH,
        HookEvent.SESSION_START, HookEvent.SESSION_END, HookEvent.ON_ERROR,
        HookEvent.CLI_BACKEND_EXECUTE,
    }

    def _make_observe_hook(method):
        def observe_hook(data, _m=method):
            payload = data.to_dict() if hasattr(data, "to_dict") else {}
            _m(payload)
            return HookResult.allow()
        return observe_hook

    declared = getattr(plugin.info, "hooks", None) or []
    seen: set = set()
    for event in declared:
        if not isinstance(event, HookEvent) or event in yielded or event in seen:
            continue
        seen.add(event)
        method = getattr(plugin, event.value, None)
        if not callable(method):
            continue
        parent = getattr(base, event.value, None)
        own = getattr(type(plugin), event.value, None)
        # A base no-op that the plugin did not override yields nothing (avoids
        # registering dead hooks). Methods with no base counterpart (e.g.
        # ``kanban_task_created``) are treated as genuine overrides.
        if parent is not None and own is parent:
            continue
        yield event, _make_observe_hook(getattr(resolving_plugin, event.value))


# Global plugin manager instance
_default_manager: Optional[PluginManager] = None

def get_plugin_manager() -> PluginManager:
    """Get the global plugin manager."""
    global _default_manager
    if _default_manager is None:
        _default_manager = PluginManager()
    return _default_manager


def has_registered_plugins() -> bool:
    """Return whether the global manager has any plugins registered.

    Cheap, allocation-free fast path for the hot Agent-init merge calls: when
    the singleton has not been created or holds no plugins (the common case),
    callers can skip constructing/scanning the manager entirely. Does NOT
    create the singleton as a side effect.
    """
    manager = _default_manager
    return manager is not None and bool(manager._plugins)
