"""Tool resolver for YAML-based tool name resolution.

This module provides the ToolResolver class that resolves tool names (strings)
from YAML files to actual callable functions/classes.

Resolution order (first match wins):
1. Local tools.py (backward compat, custom tools, custom variables)
2. praisonaiagents.tools.TOOL_MAPPINGS (built-in SDK tools)
3. praisonai-tools package (external tools, optional)
4. Tool registry (plugins via entry_points)

Usage:
    from praisonai_code.tool_resolver import ToolResolver, resolve_tool
    
    # Class-based
    resolver = ToolResolver()
    tool = resolver.resolve("tavily_search")
    tools = resolver.resolve_many(["tavily_search", "internet_search"])
    
    # Convenience functions
    tool = resolve_tool("tavily_search")
    tools = resolve_tools(["tavily_search", "internet_search"])
"""

import contextvars
import logging
import os
import importlib.util
import inspect
import threading
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    TYPE_CHECKING,
    Union,
)
from types import MappingProxyType
from praisonai_code._safe_loader import load_user_module
from praisonai_code._registry import PluginRegistry

if TYPE_CHECKING:  # imported only for type annotations to avoid a runtime cycle
    from praisonai_code.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


def extract_functions_from_loaded_module(
    module: Any,
    *,
    functions_only: bool = False,
    skip_private: bool = False,
    exclude_classes: bool = False,
) -> Dict[str, Callable]:
    """Canonical public-callable extraction walk for an already-loaded module.

    Single owner of the "walk a module and collect its callables into a
    name->callable registry" rule, shared by ``ToolResolver`` and by callers
    that have already loaded the module through the safe loader.

    Args:
        module: A loaded module object to walk.
        functions_only: If True, only ``inspect.isfunction`` members are
            accepted (excludes callable class instances). Defaults to False to
            preserve the broader ``isfunction or callable`` behaviour.
        skip_private: If True, members whose name starts with ``_`` are skipped.
        exclude_classes: If True, class objects are skipped even though they
            are callable (callable instances are still accepted), so a class
            imported into a tools module is not registered as a tool.
    """
    def _accept(obj: object) -> bool:
        if exclude_classes and isinstance(obj, type):
            return False
        if functions_only:
            return inspect.isfunction(obj)
        return inspect.isfunction(obj) or callable(obj)

    # Private names are skipped before their attribute is looked up, so a
    # lazy private member (a module ``__getattr__`` that raises, a property)
    # is never resolved. Otherwise this is ``inspect.getmembers``: names in
    # sorted order, and a name whose lookup raises AttributeError is skipped.
    found = {}
    for name in sorted(dir(module)):
        if skip_private and name.startswith('_'):
            continue
        try:
            obj = getattr(module, name)
        except AttributeError:
            continue
        if _accept(obj):
            found[name] = obj
    return found


class _ResolveResult:
    """Internal result wrapper to distinguish cacheable vs non-cacheable failures."""
    __slots__ = ("tool", "cacheable")

    def __init__(self, tool, cacheable=True):
        self.tool = tool
        self.cacheable = cacheable


# Sentinel for cache - needed because None is a valid cached result (tool not found)
_SENTINEL = object()
_quiet_lookup: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "quiet_tool_lookup", default=False,
)

# Desktop computer-use tool names lazily resolved via ``praisonai.computer``.
_COMPUTER_TOOL_NAMES = frozenset({
    "computer",
    "observe_screen",
    "guide_highlight",
    "perform_action",
    "run_batched_plan",
    "stop_computer_session",
})


class ToolSource(Protocol):
    """Protocol for anything that can provide tools."""
    @property
    def name(self) -> str:
        """Name identifying this source for debugging."""
        ...
    
    def lookup(self, name: str) -> "Union[Optional[Callable], _ResolveResult]":
        """Look up a tool by name, returning None if not found.

        May also return a :class:`_ResolveResult` to signal whether a negative
        (None) result is safe to cache. Returning a bare callable (or None) is
        treated as a cacheable result.
        """
        ...


class _CallableSource:
    """Adapts a bound ``_resolve_from_*`` method into a :class:`ToolSource`.

    The wrapped callable may return either a plain callable / None, or a
    :class:`_ResolveResult`. Either is forwarded unchanged so the existing
    cacheable / non-cacheable semantics are preserved.
    """
    __slots__ = ("name", "_fn")

    def __init__(self, name: str, fn: Callable[[str], Any]):
        self.name = name
        self._fn = fn

    def lookup(self, name: str):
        return self._fn(name)


class ToolSourceRegistry(PluginRegistry["ToolSource"]):
    """Entry-point-driven registry for third-party :class:`ToolSource` plugins.

    Mirrors the other extension surfaces in the wrapper
    (``FrameworkAdapterRegistry`` / ``LLMProviderRegistry`` / ``StoreRegistry``)
    so tool sources are discoverable via the ``praisonai.tool_sources``
    entry-point group instead of requiring subclassing / monkeypatching of
    :class:`ToolResolver`.

    A registered entry point may resolve to either:

    * a :class:`ToolSource` instance (used directly), or
    * a zero-argument callable / class that returns a :class:`ToolSource`
      (instantiated on first use).

    Third-party packages register in ``pyproject.toml``::

        [project.entry-points."praisonai.tool_sources"]
        corp-tools = "praisonai_corp_tools:CorpToolsSource"

    The built-in resolution chain (local tools.py, wrapper registry,
    praisonaiagents, praisonai-tools, core registry) stays owned by
    :meth:`ToolResolver.default_sources`; entry-point sources discovered here
    are appended after it so third parties extend rather than replace it.
    """

    def __init__(self, *, discover_entry_points: bool = True) -> None:
        # No builtins: the historical chain is constructed by ToolResolver and
        # bound to the resolver instance. This registry only carries pluggable,
        # instance-independent third-party sources discovered via entry points.
        #
        # Pass ``discover_entry_points=False`` for a guaranteed-empty registry
        # (opt out of third-party sources, or make tests deterministic
        # regardless of what is installed in the environment).
        super().__init__(
            entry_point_group="praisonai.tool_sources",
            builtins=None,
            discover_entry_points=discover_entry_points,
        )

    def create_sources(self) -> List["ToolSource"]:
        """Instantiate every registered entry-point source, skipping failures.

        A misbehaving plugin (bad import, constructor error) is logged and
        skipped rather than breaking tool resolution for everyone.
        """
        sources: List[ToolSource] = []
        for name in self.list_names():
            try:
                obj = self.resolve(name)
                sources.append(_coerce_source(obj))
            except Exception:  # pragma: no cover - defensive against bad plugins
                logger.debug("Tool source plugin %r failed to load", name, exc_info=True)
        return sources


def _is_tool_source(candidate: Any) -> bool:
    """True if ``candidate`` satisfies the :class:`ToolSource` protocol."""
    return (
        callable(getattr(candidate, "lookup", None))
        and isinstance(getattr(candidate, "name", None), str)
    )


def _coerce_source(obj: Any) -> "ToolSource":
    """Turn a resolved entry-point object into a :class:`ToolSource` instance.

    A class (or other zero-arg callable *factory*) is instantiated; a ready-made
    instance is used as-is. Classes are always instantiated even though the
    class itself carries ``name`` / ``lookup`` attributes, because a class'
    ``lookup`` is an unbound function that would receive ``name`` as ``self``.

    Raises:
        TypeError: If the resolved object is not (and does not produce) a valid
            :class:`ToolSource`. Raising here lets :meth:`create_sources` skip a
            misbehaving plugin instead of appending a broken source that would
            raise on every lookup and disable negative caching.
    """
    if inspect.isclass(obj):
        candidate = obj()
    elif _is_tool_source(obj):
        # Already a ToolSource instance.
        candidate = obj
    elif callable(obj):
        # A factory function returning a ToolSource.
        candidate = obj()
    else:
        candidate = obj

    if _is_tool_source(candidate):
        return candidate

    raise TypeError(
        "Tool source plugin must resolve to a ToolSource "
        "(an object with a str 'name' and callable 'lookup')"
    )


def _yaml_role_configs(yaml_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Agent configs from the legacy ``roles`` or canonical ``agents`` shape."""
    roles = yaml_config.get('roles') or yaml_config.get('agents') or {}
    return [cfg for cfg in roles.values() if isinstance(cfg, dict)]


def _yaml_tool_names(yaml_config: Dict[str, Any]) -> set:
    """Every tool name referenced in a parsed YAML config.

    Single owner of which keys carry tool names (``roles[*].tools``,
    ``roles[*].planning_tools`` and ``roles[*].tasks[*].tools``) so building
    and validating cannot drift (#5753, #6281).
    """
    names: set = set()
    for role_cfg in _yaml_role_configs(yaml_config):
        tasks = role_cfg.get('tasks') or {}
        # Handle both dict and list formats for tasks
        task_list = tasks.values() if isinstance(tasks, dict) else tasks if isinstance(tasks, list) else []
        sources = [role_cfg] + [t for t in task_list if isinstance(t, dict)]
        lists = [cfg.get('tools') for cfg in sources] + [role_cfg.get('planning_tools')]
        for tools in lists:
            if not isinstance(tools, list):
                continue
            names.update(t.strip() for t in tools if isinstance(t, str) and t.strip())
    return names


class ToolResolver:
    """Resolves tool names to callables from multiple sources.
    
    Thread-safe and caches local tools.py to avoid repeated file reads.
    Supports custom tools via local tools.py while also providing access
    to built-in tools from praisonaiagents.tools.
    
    Attributes:
        _local_tools_cache: Cached tools from local tools.py
        _local_tools_loaded: Whether local tools have been loaded
        _registry: Optional ToolRegistry for wrapper-level tool registration
        _resolve_cache: Cached results from resolve() calls
        _resolve_cache_lock: Thread lock for resolve cache
    """
    
    def __init__(
        self,
        tools_py_path: Optional[str] = None,
        registry: Optional["ToolRegistry"] = None,
        sources: Optional[List[ToolSource]] = None,
        *,
        source_registry: Optional["ToolSourceRegistry"] = None,
    ):
        """Initialize the resolver.
        
        Args:
            tools_py_path: Optional path to tools.py. If None, uses ./tools.py
            registry: Optional ToolRegistry to include in resolution chain
            sources: Optional list of ToolSource objects. If None, uses defaults.
            source_registry: Optional ToolSourceRegistry supplying third-party
                entry-point tool sources. When ``sources`` is not provided,
                these are appended after the built-in resolution chain. Defaults
                to the process-default registry (``praisonai.tool_sources``
                entry-point group). Pass an empty registry to opt out.
        """
        from pathlib import Path
        # Resolve path eagerly in constructor to make binding explicit and inspectable
        self._tools_py_path = str(Path(tools_py_path or "tools.py").resolve())
        self._local_tools_cache: Mapping[str, Callable] = MappingProxyType({})
        self._local_tools_loaded: bool = False
        self._praisonai_tools_available: Optional[bool] = None
        # Tools that exist but could not be loaded -> why, for describe_unresolved()
        self._load_errors: Dict[str, str] = {}
        self._local_tools_lock = threading.Lock()
        # Cache for the tools/ directory class scan so a long-running multi-agent
        # process does not re-glob the directory and re-import every module on
        # every resolve_all_from_yaml() call (mirrors the tools.py cache above).
        # Keyed by the resolved directory path so a resolver reused across
        # different projects / after a cwd change resolves against the correct
        # tools/ tree instead of returning a stale first-scan result.
        self._local_tools_dir_cache: Dict[str, Dict[str, Any]] = {}
        self._local_tools_dir_lock = threading.Lock()
        self._computer_tools_instance: Optional[Any] = None
        self._computer_tools_lock = threading.Lock()
        self._registry = registry
        self._source_registry = source_registry
        
        # Resolution chain as an ordered list of ToolSource objects. When a
        # caller supplies sources= they fully control resolution order; this is
        # the documented extension point. Otherwise we build the default chain
        # equivalent to the historical hardcoded order, then append any
        # third-party entry-point sources discovered via ToolSourceRegistry.
        if sources is not None:
            self._sources: List[ToolSource] = list(sources)
            self._uses_default_sources = False
        else:
            self._sources = self.default_sources(registry)
            self._sources.extend(self._entry_point_sources())
            self._uses_default_sources = True

        # Auto-wire cache invalidation so register_function() on the registry
        # invalidates this resolver's cache without the caller having to
        # remember registry.set_resolver(resolver).
        if registry is not None:
            try:
                registry.set_resolver(self)
            except Exception:  # pragma: no cover - defensive, registry is duck-typed
                logger.debug("Could not auto-wire resolver into registry", exc_info=True)
        
        # Cache for resolved tools to avoid repeated resolution
        self._resolve_cache: Dict[str, Optional[Callable]] = {}
        self._resolve_cache_lock = threading.Lock()
        # Monotonic version bumped on every invalidate/clear so an in-flight
        # resolve() (which runs source lookups OUTSIDE the lock) can detect a
        # concurrent invalidation and skip writing a now-stale result.
        self._resolve_cache_epoch = 0

    def default_sources(self, registry: Optional["ToolRegistry"] = None) -> List[ToolSource]:
        """Build the default resolution chain as a list of ToolSource objects.

        Equivalent to the historical hardcoded order:

        1. Local ``tools.py`` (highest priority)
        2. Wrapper ``ToolRegistry`` (register_function API)
        3. ``praisonaiagents.tools`` (built-in SDK tools)
        4. ``praisonai-tools`` package (external, optional)
        5. Core SDK tool registry (plugins)

        Exposed so callers can compose around the defaults, e.g.::

            ToolResolver(sources=[*custom, *resolver.default_sources(registry)])
        """
        def _local_lookup(name: str):
            local_tools = self._load_local_tools()
            tool = local_tools.get(name)
            return _ResolveResult(tool) if tool is not None else None

        # Dispatch through ``self`` at call time (rather than binding the method
        # object now) so that patching / subclassing of the individual
        # ``_resolve_from_*`` methods is still honoured after construction.
        return [
            _CallableSource("local-tools.py", _local_lookup),
            _CallableSource("wrapper-registry",
                            lambda n: self._resolve_from_wrapper_registry(n)),
            _CallableSource("praisonaiagents",
                            lambda n: self._resolve_from_praisonaiagents(n)),
            _CallableSource("praisonai-tools",
                            lambda n: self._resolve_from_praisonai_tools(n)),
            _CallableSource("core-registry",
                            lambda n: self._resolve_from_registry(n)),
        ]

    def _entry_point_sources(self) -> List[ToolSource]:
        """Third-party tool sources discovered via ``praisonai.tool_sources``.

        Returns an empty list when no plugins are installed, so single-tenant
        callers pay nothing beyond a one-time entry-point scan. A caller can
        pass ``source_registry=ToolSourceRegistry()`` for isolation, or an empty
        custom registry to opt out entirely.
        """
        registry = self._source_registry
        if registry is None:
            registry = ToolSourceRegistry.default()
        try:
            return registry.create_sources()
        except Exception:  # pragma: no cover - defensive; never break resolution
            logger.debug("Failed to load entry-point tool sources", exc_info=True)
            return []

    def _load_local_tools(self) -> Mapping[str, Callable]:
        """Load tools from local tools.py file.
        
        Security: Requires PRAISONAI_ALLOW_LOCAL_TOOLS=true to prevent
        arbitrary code execution from untrusted working directories.
        
        Returns:
            Immutable dict mapping tool names to callables
        """
        if self._local_tools_loaded:
            return self._local_tools_cache
        
        with self._local_tools_lock:
            if self._local_tools_loaded:  # Double-check inside lock
                return self._local_tools_cache
            
            tools_path = Path(self._tools_py_path)
            try:
                # Use the same safe loader as other tools.py loading paths
                module = load_user_module(self._tools_py_path, name="tools")
                if module is None:
                    logger.debug(f"Local tools loading disabled or tools.py not found at {self._tools_py_path}")
                    self._local_tools_cache = MappingProxyType({})
                    self._local_tools_loaded = True
                    return self._local_tools_cache
                
                # Build cache locally, then freeze
                cache: Dict[str, Callable] = {}
                for name, obj in inspect.getmembers(module):
                    if (not name.startswith('_') and 
                        callable(obj)):
                        cache[name] = obj
                        logger.debug(f"Loaded local tool: {name}")
                
                logger.info(f"Loaded {len(cache)} tools from {self._tools_py_path}")
                
                # Create immutable view to prevent concurrent modification
                self._local_tools_cache = MappingProxyType(cache)
                
            except Exception as e:
                logger.warning(f"Error loading tools from {self._tools_py_path}: {e}")
                self._local_tools_cache = MappingProxyType({})
            
            self._local_tools_loaded = True
            return self._local_tools_cache
    
    def _resolve_from_praisonaiagents(self, name: str) -> _ResolveResult:
        """Resolve tool from praisonaiagents.tools.TOOL_MAPPINGS.
        
        Uses lazy loading via __getattr__ in praisonaiagents.tools.
        
        Args:
            name: Tool name to resolve
            
        Returns:
            _ResolveResult with tool and cacheable flag
        """
        try:
            from praisonaiagents import tools as agent_tools
            
            # Check if name is in TOOL_MAPPINGS
            if hasattr(agent_tools, 'TOOL_MAPPINGS'):
                if name in agent_tools.TOOL_MAPPINGS:
                    # Use __getattr__ to lazily load the tool
                    try:
                        tool = getattr(agent_tools, name)
                        if inspect.ismodule(tool) and callable(getattr(tool, name, None)):
                            # `web_search` is a tool and also the submodule that
                            # defines it. Once imported, the submodule hides the
                            # tool, so ask the lazy loader again. The core has
                            # get_builtin_tool for this, but an older core does not.
                            tool = agent_tools.__getattr__(name)
                    except Exception as e:
                        # Tool exists in TOOL_MAPPINGS but failed to load
                        # (e.g. missing dependency like psutil)
                        logger.warning(
                            f"Tool '{name}' exists in TOOL_MAPPINGS but failed to load: {e}"
                        )
                        # IMPORTANT: do NOT cache. The dep may be installed later.
                        return _ResolveResult(None, cacheable=False)
                    if tool is not None:
                        logger.debug(f"Resolved '{name}' from praisonaiagents.tools")
                        return _ResolveResult(tool)
            
            # Also try direct attribute access (for non-TOOL_MAPPINGS items)
            tool = getattr(agent_tools, name, None)
            if tool is not None and callable(tool):
                logger.debug(f"Resolved '{name}' from praisonaiagents.tools (direct)")
                return _ResolveResult(tool)
                
        except ImportError:
            logger.debug("praisonaiagents not available")
            # SDK can be installed later
            return _ResolveResult(None, cacheable=False)
        except AttributeError:
            pass
        except Exception as e:
            logger.debug(f"Error resolving '{name}' from praisonaiagents: {e}")
        
        # Genuinely not present
        return _ResolveResult(None)
    
    def _resolve_from_praisonai_tools(
        self, name: str
    ) -> Union[Optional[Callable], _ResolveResult]:
        """Resolve tool from praisonai-tools package (external).

        Args:
            name: Tool name to resolve

        Returns:
            Callable if found, None otherwise. A tool that exists but lacks an
            optional package gives an uncached ``_ResolveResult(None)``.
        """
        # Cache availability check
        if self._praisonai_tools_available is None:
            from praisonai_code._framework_availability import is_available
            self._praisonai_tools_available = is_available("praisonai_tools")
        
        if not self._praisonai_tools_available:
            return None
        
        try:
            import praisonai_tools
        except ImportError:
            self._praisonai_tools_available = False
            return None
        except Exception as e:  # a broken install must not hide the "not found" message
            logger.debug(f"Error importing praisonai-tools: {e}")
            return None

        try:
            # Try to get the tool via __getattr__ (lazy loading)
            tool = getattr(praisonai_tools, name, None)
            if tool is not None:
                logger.debug(f"Resolved '{name}' from praisonai-tools")
                return tool
        except ImportError as e:
            # This one tool lacks an optional package. The other tools still load,
            # and this one does as soon as the package is installed.
            logger.debug(f"Tool '{name}' of praisonai-tools cannot be loaded: {e}")
            with self._resolve_cache_lock:
                self._load_errors[name] = str(e)
            return _ResolveResult(None, cacheable=False)
        except Exception as e:
            logger.debug(f"Error resolving '{name}' from praisonai-tools: {e}")
        
        return None
    
    def _resolve_from_wrapper_registry(
        self, name: str
    ) -> Union[Optional[Callable], _ResolveResult]:
        """Resolve tool from the wrapper ToolRegistry or built-in wrapper toolkits.
        
        Args:
            name: Tool name to resolve
            
        Returns:
            Callable or _ResolveResult if found, None otherwise
        """
        if self._registry is not None:
            tool = self._registry.get_function(name)
            if tool is not None:
                logger.debug(f"Resolved '{name}' from wrapper ToolRegistry")
                return tool

        return self._resolve_from_computer_tools(name)
    
    def _resolve_from_registry(self, name: str) -> Optional[Callable]:
        """Resolve tool from the global tool registry.
        
        Args:
            name: Tool name to resolve
            
        Returns:
            Callable if found, None otherwise
        """
        try:
            from praisonaiagents.tools.registry import get_tool
            tool = get_tool(name)
            if tool is not None:
                logger.debug(f"Resolved '{name}' from tool registry")
                return tool
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Error resolving '{name}' from registry: {e}")
        
        return None

    def _resolve_from_computer_tools(
        self, name: str
    ) -> Union[Optional[Callable], _ResolveResult]:
        """Lazily resolve desktop computer-use tools via ``importlib``.

        Preserves Tier 2 dependency isolation (no static ``praisonai`` import)
        and pays zero import cost for unrelated tool names.
        """
        if name not in _COMPUTER_TOOL_NAMES:
            return None
        try:
            import importlib

            mod = importlib.import_module("praisonai.computer")
            computer_tools_cls = getattr(mod, "ComputerTools", None)
            if computer_tools_cls is None:
                return _ResolveResult(None, cacheable=False)
            if name == "computer":
                return _ResolveResult(computer_tools_cls)
            with self._computer_tools_lock:
                if self._computer_tools_instance is None:
                    self._computer_tools_instance = computer_tools_cls(mode="guide")
                instance = self._computer_tools_instance
            method = getattr(instance, name, None)
            if callable(method):
                return _ResolveResult(method)
        except ImportError:
            return _ResolveResult(None, cacheable=False)
        except Exception as e:
            logger.debug("Error resolving computer tool %r: %s", name, e)
            return _ResolveResult(None, cacheable=False)
        return _ResolveResult(None)
    
    def invalidate(self, name: Optional[str] = None) -> None:
        """Invalidate cached tool lookups.
        
        Args:
            name: If specified, invalidate only this tool. Otherwise clear all.
        """
        with self._resolve_cache_lock:
            self._resolve_cache_epoch += 1
            if name is None:
                self._resolve_cache.clear()
                self._load_errors.clear()
                logger.debug("Cleared entire tool resolution cache")
            else:
                self._load_errors.pop(name, None)
                if name in self._resolve_cache:
                    del self._resolve_cache[name]
                    logger.debug(f"Invalidated cached resolution for '{name}'")
    
    def resolve(self, name: str, instantiate: bool = False) -> Optional[Callable]:
        """Resolve a tool name to a callable.
        
        Resolution order:
        1. Local tools.py (backward compat, custom tools)
        2. Wrapper ToolRegistry (register_function API)
        3. praisonaiagents.tools.TOOL_MAPPINGS (built-in)
        4. praisonai-tools package (external, optional)
        5. Core SDK tool registry (plugins)
        
        Args:
            name: Tool name to resolve
            instantiate: If True, instantiate class tools automatically
            
        Returns:
            Callable if found, None if not found
        """
        if not name or not isinstance(name, str):
            return None
        
        name = name.strip()
        if not name:
            return None

        # Fast path: hold the lock only long enough to read the cache.
        with self._resolve_cache_lock:
            cached = self._resolve_cache.get(name, _SENTINEL)
            cache_epoch = self._resolve_cache_epoch
        if cached is not _SENTINEL:
            if instantiate and self._is_class(cached):
                return cached()
            return cached

        # Slow path: do ALL source lookups OUTSIDE the cache lock so that
        # cold-start imports (praisonaiagents / praisonai_tools) and nested
        # ToolRegistry locks never serialize other resolver threads or invert
        # lock order against ToolRegistry._notify_invalidate.
        tool: Optional[Callable] = None
        cacheable = True       # whether a positive result may be cached
        allow_none_cache = True  # whether a negative (None) result may be cached

        # Walk the configured source chain. Each source may return a plain
        # callable / None, or a _ResolveResult to control cacheability. The
        # first source that yields a non-None tool wins.
        for source in self._sources:
            try:
                result = source.lookup(name)
            except Exception as e:  # a misbehaving custom source must not break resolution
                logger.debug(
                    "Source %r raised while resolving %r: %s",
                    getattr(source, "name", source), name, e,
                )
                # A raising source is a transient/unknown failure (import error,
                # registry hiccup). Do NOT let it harden into a cached miss — a
                # later call (after the dependency installs / registry recovers)
                # must be free to resolve the tool.
                allow_none_cache = False
                continue

            if isinstance(result, _ResolveResult):
                if result.tool is not None:
                    tool = result.tool
                    cacheable = result.cacheable
                    logger.debug(
                        "Resolved '%s' from source %r", name,
                        getattr(source, "name", source),
                    )
                    break
                elif not result.cacheable:
                    # A transient failure (e.g. dependency may install later)
                    allow_none_cache = False
            elif result is not None:
                tool = result
                logger.debug(
                    "Resolved '%s' from source %r", name,
                    getattr(source, "name", source),
                )
                break

        # Insert: re-check under the lock, then write (positive or negative cache).
        with self._resolve_cache_lock:
            existing = self._resolve_cache.get(name, _SENTINEL)
            if existing is not _SENTINEL:
                # Another thread won the race; prefer the already-cached value.
                tool = existing
            elif cache_epoch != self._resolve_cache_epoch:
                # An invalidate()/clear_cache() ran while we resolved outside the
                # lock; the result may be stale, so return it without caching.
                logger.debug(
                    f"Tool '{name}' resolution invalidated during lookup; not caching"
                )
            elif tool is not None:
                self._load_errors.pop(name, None)
                if cacheable:
                    self._resolve_cache[name] = tool
            elif allow_none_cache:
                self._load_errors.pop(name, None)
                if not _quiet_lookup.get():
                    logger.warning("Tool %r not found in any source", name)
                self._resolve_cache[name] = None
            elif name in self._load_errors and not _quiet_lookup.get():
                logger.warning("Tool %r cannot be loaded: %s", name, self._load_errors[name])
            else:
                logger.debug(f"Tool '{name}' failed transiently; not caching None")

        if tool is not None and instantiate and self._is_class(tool):
            return tool()
        return tool
    
    @staticmethod
    def _name_variations(name: str) -> tuple[str, ...]:
        variations = (
            name,
            name.lower(),
            name.replace("-", "_"),
            name.replace("_", "-"),
            f"{name}_tool",
            f"{name}Tool",
        )
        return tuple(dict.fromkeys(variations))

    def _load_error_for(self, name: str) -> Optional[str]:
        with self._resolve_cache_lock:
            for variation in self._name_variations(name.strip()):
                error = self._load_errors.get(variation)
                if error is not None:
                    return error
        return None

    def _resolve_with_name_variations(self, name: str) -> Optional[Callable]:
        """Try exact and legacy spellings, leaving miss reporting to the caller."""
        name = name.strip()
        if not name:
            return None

        # Probe through resolve() so custom resolvers retain their behavior.
        token = _quiet_lookup.set(True)
        try:
            for variation in self._name_variations(name):
                tool = self.resolve(variation)
                if tool is not None:
                    return tool
            return None
        finally:
            _quiet_lookup.reset(token)

    def _is_class(self, obj) -> bool:
        """Check if object is a class (not an instance)."""
        import inspect
        return inspect.isclass(obj)
    
    def resolve_many(self, names: List[str]) -> List[Callable]:
        """Resolve multiple tool names to callables.
        
        Skips missing tools with a warning instead of failing.
        
        Args:
            names: List of tool names to resolve
            
        Returns:
            List of resolved callables (may be shorter than input if some missing)
        """
        if not names:
            return []
        
        tools = []
        for name in names:
            tool = self.resolve(name)
            if tool is not None:
                tools.append(tool)
            else:
                logger.warning(f"Skipping unresolved tool: '{name}'")
        
        return tools
    
    def has_tool(self, name: str) -> bool:
        """Check if a tool name can be resolved.
        
        Args:
            name: Tool name to check
            
        Returns:
            True if tool exists, False otherwise
        """
        return self.resolve(name) is not None
    
    def list_available(self) -> Dict[str, str]:
        """List all available tools with descriptions.
        
        Returns:
            Dict mapping tool names to descriptions
        """
        return {name: desc for name, (desc, _src) in self._discover_available().items()}

    def list_available_sources(self) -> Dict[str, str]:
        """List all available tools with their canonical resolution source.

        Unlike :meth:`list_available` (which returns human-readable
        descriptions that may come from tool docstrings), this returns a
        stable source identifier per tool — one of ``"local"``, ``"builtin"``,
        ``"external"`` or ``"registered"``. The source reflects the chain that
        :meth:`resolve` would actually use, so callers can attribute a tool to
        its true origin without fragile substring matching on descriptions.

        Returns:
            Dict mapping tool names to source identifiers
        """
        return {name: src for name, (_desc, src) in self._discover_available().items()}

    def _discover_available(self) -> Dict[str, "tuple[str, str]"]:
        """Discover all available tools as ``{name: (description, source)}``.

        Discovery walks sources in the SAME precedence order as
        :meth:`resolve` / :meth:`default_sources` so that the reported source
        matches the callable that would actually be resolved at run time:

        1. local tools.py
        2. wrapper ToolRegistry (register_function API)
        3. praisonaiagents.tools (built-in)
        4. praisonai-tools (external, optional)
        5. core SDK registry (entry-point plugins / runtime-registered)

        Higher-precedence sources win; a name is never overwritten by a
        later, lower-precedence source.

        When the resolver is constructed with a custom ``sources=`` chain we do
        NOT enumerate the default built-in / external / core-registry sources,
        because :meth:`resolve` only walks ``self._sources`` — advertising tools
        the resolver cannot resolve would make discovery lie about resolution.
        The wrapper ``ToolRegistry`` is always enumerated when present, since it
        is passed independently of the source chain.
        """
        available: Dict[str, tuple[str, str]] = {}

        # 1. Local tools (highest precedence)
        local_tools = self._load_local_tools()
        for name, tool in local_tools.items():
            doc = getattr(tool, '__doc__', None) or f"Local tool: {name}"
            available[name] = (doc.split('\n')[0].strip(), "local")

        # 2. Wrapper ToolRegistry (register_function API) — must precede the
        # built-in / external mappings to mirror resolution precedence.
        if self._registry is not None:
            try:
                names = self._registry.list_functions()
            except Exception:
                names = []
            for name in names:
                if name not in available:
                    available[name] = ("Registered tool (wrapper registry)", "registered")

        # The remaining sources are only part of the *default* resolution chain.
        # A resolver built with custom sources= owns its own chain and must not
        # advertise tools it would not actually resolve.
        if not self._uses_default_sources:
            return available

        # 3. praisonaiagents.tools (built-in)
        try:
            from praisonaiagents.tools import TOOL_MAPPINGS
            for name in TOOL_MAPPINGS.keys():
                if name not in available:
                    available[name] = ("Built-in tool from praisonaiagents", "builtin")
        except ImportError:
            pass

        # 4. praisonai-tools (external, optional)
        if self._praisonai_tools_available is None:
            from praisonai_code._framework_availability import is_available
            self._praisonai_tools_available = is_available("praisonai_tools")

        if self._praisonai_tools_available:
            try:
                from praisonai_tools import __all__ as praisonai_tools_all
                for name in praisonai_tools_all:
                    if name not in available:
                        available[name] = ("External tool from praisonai-tools", "external")
            except Exception:
                logger.debug("Error listing tools from praisonai-tools", exc_info=True)

        # 5. Core SDK tool registry (entry-point plugins and runtime-registered
        # tools). These resolve at run time via the resolution chain, so
        # discovery must surface them too. Mirror the resolution path by
        # triggering entry-point discovery (idempotent) before listing.
        try:
            from praisonaiagents.tools.registry import get_registry
            reg = get_registry()
            try:
                reg.discover_plugins()
            except Exception as e:
                logger.debug("Error discovering core registry plugins: %s", e, exc_info=True)
            for name in reg.list_tools():
                if name not in available:
                    available[name] = ("Registered/entry-point tool", "registered")
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Error listing tools from core registry: {e}")

        return available
    
    def validate_yaml_tools(self, yaml_config: Dict[str, Any]) -> List[str]:
        """Validate that all tools and toolsets referenced in YAML config can be resolved.
        
        Args:
            yaml_config: Parsed YAML configuration dict
            
        Returns:
            List of tool/toolset names that could not be resolved (empty if all valid)
        """
        missing = [
            name for name in _yaml_tool_names(yaml_config)
            if self._resolve_with_name_variations(name) is None
        ]
        if missing:
            # Accept the same local sources the build merges in, so a tool that
            # only lives in tools.py / tools/ / .praisonai/tools/ is not
            # falsely reported missing. Only scanned when something is unresolved.
            local_names = set().union(*self._yaml_local_tool_sources())
            missing = [name for name in missing if name not in local_names]

        for role_config in _yaml_role_configs(yaml_config):
            # Validate toolsets
            toolsets = role_config.get('toolsets', [])
            if toolsets:
                try:
                    from praisonaiagents.toolsets import list_toolsets
                    available_toolsets = set(list_toolsets())
                    
                    for toolset_name in toolsets:
                        if not toolset_name or not isinstance(toolset_name, str):
                            continue
                        if toolset_name.strip() not in available_toolsets:
                            missing.append(f"toolset:{toolset_name}")
                except ImportError:
                    # If toolsets module not available, mark all as missing
                    for toolset_name in toolsets:
                        if toolset_name and isinstance(toolset_name, str):
                            missing.append(f"toolset:{toolset_name}")
        
        return list(set(missing))  # Remove duplicates

    def describe_unresolved(self, name: str) -> str:
        """Explain why a tool name did not resolve, with an actionable fix hint.

        Turns a bare "not found" into a per-name reason a start-time pre-flight
        can surface instead of a silent skip (#3553): a close-match typo
        suggestion (via stdlib :mod:`difflib`), or the local-tools-disabled hint
        when ``PRAISONAI_ALLOW_LOCAL_TOOLS`` gates a project ``tools.py``.

        Args:
            name: The unresolved tool name.

        Returns:
            A single-line, human-readable reason + fix hint.
        """
        import difflib
        import os

        clean = (name or "").strip()

        load_error = self._load_error_for(clean)
        if load_error is not None:
            return f"'{name}' cannot be loaded: {load_error}"

        try:
            available = list(self._discover_available().keys())
        except Exception:  # pragma: no cover — defensive
            available = []

        # Exclude the exact name from typo candidates: a built-in mapped tool
        # can be listed by _discover_available() yet still fail to load (missing
        # optional dependency), which would otherwise yield a useless
        # "Did you mean '<same name>'?" instead of an install hint (#3553).
        candidates = [candidate for candidate in available if candidate != clean]
        suggestions = difflib.get_close_matches(clean, candidates, n=1, cutoff=0.7)
        if suggestions:
            return f"'{name}' not found. Did you mean '{suggestions[0]}'?"

        # A project tools.py that is present but gated behind the opt-in env var
        # is the other common "silent skip" cause — surface it explicitly.
        if not os.environ.get("PRAISONAI_ALLOW_LOCAL_TOOLS"):
            try:
                if Path(self._tools_py_path).exists():
                    return (
                        f"'{name}' not found. A local tools.py exists but local "
                        f"tools are disabled; set PRAISONAI_ALLOW_LOCAL_TOOLS=true "
                        f"to enable it."
                    )
            except Exception:  # pragma: no cover — defensive
                pass

        return (
            f"'{name}' not found in any source. Check the spelling, install the "
            f"package that provides it, or set PRAISONAI_ALLOW_LOCAL_TOOLS=true "
            f"for a local tools.py."
        )

    def clear_cache(self) -> None:
        """Clear both the local tools cache and resolve cache.
        
        Useful when tools.py has been modified and needs to be reloaded.
        """
        with self._local_tools_lock:
            self._local_tools_cache = MappingProxyType({})
            self._local_tools_loaded = False
        with self._local_tools_dir_lock:
            self._local_tools_dir_cache = {}
        with self._resolve_cache_lock:
            self._resolve_cache.clear()
            self._load_errors.clear()
            self._resolve_cache_epoch += 1
    
    def get_local_callables(self) -> List[Callable]:
        """Get functions exposed by tools.py (path A semantics).
        
        Returns:
            List of callable functions from tools.py
        """
        local_tools = self._load_local_tools()
        return list(local_tools.values())
    
    def get_local_tool_classes(self) -> Dict[str, Any]:
        """Get BaseTool/langchain class instances from tools.py (path B semantics).
        
        Returns:
            Dictionary mapping class names to instantiated tool objects
        """
        try:
            # Use the same safe loader to get the module
            module = load_user_module(self._tools_py_path, name="tools_module")
            if module is None:
                return {}
            return self._extract_tool_classes(module)
        except Exception as e:
            logger.warning(f"Error loading tool classes from {self._tools_py_path}: {e}")
            return {}

    def get_local_tool_classes_from_dir(self, tools_dir: "os.PathLike|str") -> Dict[str, Any]:
        """Load BaseTool/langchain classes from every *.py in a tools/ directory.

        Results are cached per resolver instance so a long-running multi-agent
        process does not re-glob the directory and re-import every module on
        every call. Call :meth:`invalidate_local_tools_dir` (or
        :meth:`clear_cache`) to force a re-scan after the directory changes.

        Args:
            tools_dir: Path to the tools directory

        Returns:
            Dictionary mapping class names to instantiated tool objects
        """
        from pathlib import Path

        cache_key = str(Path(tools_dir).resolve())
        cached = self._local_tools_dir_cache.get(cache_key)
        if cached is not None:
            return cached

        with self._local_tools_dir_lock:
            cached = self._local_tools_dir_cache.get(cache_key)
            if cached is not None:
                return cached
            scanned = self._scan_tools_dir(tools_dir)
            self._local_tools_dir_cache[cache_key] = scanned
            return scanned

    def _scan_tools_dir(self, tools_dir: "os.PathLike|str") -> Dict[str, Any]:
        """Glob a tools/ directory and instantiate its tool classes (uncached)."""
        from pathlib import Path
        from praisonai_code._safe_loader import load_user_module

        classes: Dict[str, Any] = {}
        for py_file in Path(tools_dir).glob("*.py"):
            if py_file.name.startswith("__"):
                continue
            try:
                module = load_user_module(py_file, name=f"tools_{py_file.stem}")
                if module is not None:
                    classes.update(self._extract_tool_classes(module))
            except Exception as e:
                logger.warning(f"Error loading tool classes from file {py_file}: {e}")
        return classes

    def invalidate_local_tools_dir(self) -> None:
        """Re-scan tools/ on next resolution (e.g. from a dev-mode file watcher)."""
        with self._local_tools_dir_lock:
            self._local_tools_dir_cache = {}

    def _extract_tool_classes(self, module):
        """Extract tool classes from a loaded module that inherit from BaseTool 
        or are part of langchain_community.tools package.
        """
        # Import the necessary classes (matching agents_generator.py logic)
        BaseTool = None
        PRAISONAI_TOOLS_AVAILABLE = False
        try:
            from praisonai_tools import BaseTool
            PRAISONAI_TOOLS_AVAILABLE = True
        except ImportError:
            try:
                from praisonai_code._wrapper_bridge import get_wrapper_attr
                BaseTool = get_wrapper_attr("praisonai.tools", "BaseTool")
                PRAISONAI_TOOLS_AVAILABLE = True
            except ImportError:
                pass
        
        result = {}
        for name, obj in inspect.getmembers(module, 
            lambda x: inspect.isclass(x) and (
                (getattr(x, '__module__', None) or '').startswith('langchain_community.tools') or 
                (PRAISONAI_TOOLS_AVAILABLE and BaseTool and issubclass(x, BaseTool))
            ) and x is not BaseTool):
            try:
                result[name] = obj()
                logger.debug(f"Loaded tool class: {name}")
            except Exception as e:
                logger.warning(f"Error instantiating tool class {name}: {e}")
                continue
        
        return result
    
    def resolve_toolsets(self, toolset_names: List[str]) -> List[Callable]:
        """Resolve named toolset groups to callables.
        
        Expands each toolset to tool names, then resolves to callables.
        
        Args:
            toolset_names: List of toolset names to resolve
            
        Returns:
            List of resolved callables from all toolsets
        """
        if not toolset_names:
            return []
        
        try:
            from praisonaiagents.toolsets import resolve_toolsets
            
            # Resolve toolset names to tool names
            tool_names = resolve_toolsets(toolset_names)
            logger.debug(f"Resolved toolsets {toolset_names} to tools: {tool_names}")
            
            # Resolve tool names to callables
            return self.resolve_many(tool_names)
            
        except ImportError as e:
            logger.warning(f"Toolset support unavailable: {e}")
            return []
    
    def resolve_all_from_yaml(self, yaml_config: Dict[str, Any]) -> Dict[str, Callable]:
        """Resolve every tool name referenced in a parsed YAML config.

        Walks the tool-bearing YAML keys, tries exact names and legacy template
        spellings, instantiates classes, and merges in local tools.py / tools/
        contents. Returns a {name: callable} dict ready for the adapter.
        """
        tools_dict: Dict[str, Callable] = {}
        tool_names = _yaml_tool_names(yaml_config)
        for name in tool_names:
            resolved = self._resolve_with_name_variations(name)
            if resolved is None:
                continue
            try:
                tools_dict[name] = resolved() if inspect.isclass(resolved) else resolved
            except Exception as e:
                if any(resolved is tool for tool in self._load_local_tools().values()):
                    raise  # a mistake in the user's own tools.py
                # Only this tool cannot be used, for example because its optional
                # package is missing. The warning below gives the reason.
                with self._resolve_cache_lock:
                    self._load_errors[name] = str(e) or repr(e)

        # Local class-based tools (path B semantics) are layered on top of the
        # chain result. Surface any name collision so a silent override of a
        # chain-resolved tool by a same-named local class is debuggable.
        for local_tools in self._yaml_local_tool_sources():
            for name in local_tools:
                if name in tools_dict:
                    logger.warning(
                        "Local tool %r overrides a tool already resolved from "
                        "the resolution chain", name,
                    )
            tools_dict.update(local_tools)

        for name in sorted(tool_names - tools_dict.keys()):
            load_error = self._load_error_for(name)
            if load_error is not None:
                logger.warning("Tool %r cannot be loaded: %s", name, load_error)
            else:
                logger.warning("Tool %r not found", name)
        return tools_dict

    def _yaml_local_tool_sources(self) -> List[Dict[str, Any]]:
        """Local tool dicts merged into YAML builds, in precedence order.

        Shared by :meth:`resolve_all_from_yaml` and :meth:`validate_yaml_tools`
        so validation accepts exactly the local tools the build supplies.
        """
        # Restore original mutual exclusion: tools.py OR tools/ directory, not both.
        # Honor this resolver's bound tools.py path so explicit/custom locations
        # are respected instead of always assuming CWD.
        tools_py_path = Path(self._tools_py_path)
        tools_dir = tools_py_path.parent / 'tools'
        sources: List[Dict[str, Any]] = []

        # Mutual exclusion: prefer tools.py when it exists, otherwise tools/.
        if tools_py_path.is_file():
            sources.append(self.get_local_tool_classes())
            logger.debug("%s exists. Loading tools.py and skipping tools folder.", tools_py_path)
        # Otherwise load from tools/ directory if it exists
        elif tools_dir.is_dir():
            sources.append(self.get_local_tool_classes_from_dir(tools_dir))
            logger.debug("tools folder exists in the root directory")

        # Additively merge project-local .praisonai/tools/*.py @tool functions,
        # reusing the existing gated discovery convention (walk-up + user-global
        # + PRAISONAI_ALLOW_LOCAL_TOOLS opt-in). This composes with the cwd
        # tools.py / tools/ paths above rather than replacing them, so a
        # @tool-decorated function dropped into .praisonai/tools/ is available
        # to YAML-defined agents by its tool name.
        sources.append(self._discover_praisonai_dir_tools())
        return sources

    def _discover_praisonai_dir_tools(self) -> Dict[str, Any]:
        """Discover @tool functions from the ``.praisonai/tools/`` convention.

        Keys each discovered callable by its tool name (``@tool`` name or the
        function ``__name__``) so it can be resolved like any other tool. Errors
        and the disabled opt-in degrade to an empty dict — this is additive and
        never breaks the canonical YAML/Python resolution paths.
        """
        try:
            from praisonai_code.cli.features.custom_definitions import (
                discover_project_tools,
                local_tools_enabled,
            )
        except ImportError:
            return {}

        # Cheap opt-in gate first: discovery walks up directories and shells out
        # to ``git rev-parse`` to find the project root, so short-circuit before
        # that work when local tools are disabled (the default). Loading is gated
        # anyway and would return nothing, so this avoids adding a git subprocess
        # to every YAML resolution for no benefit.
        if not local_tools_enabled():
            return {}

        try:
            callables = discover_project_tools()
        except Exception as e:
            logger.debug("Project tool discovery failed: %s", e, exc_info=True)
            return {}

        discovered: Dict[str, Any] = {}
        for obj in callables:
            name = getattr(obj, "name", None) or getattr(obj, "__name__", None)
            if name:
                discovered[name] = obj
        return discovered


    def load_functions_from_module(
        self,
        module_path: str,
        *,
        functions_only: bool = False,
        skip_private: bool = False,
        module_name: str = "tools_module",
    ) -> Dict[str, Callable]:
        """Public replacement for AgentsGenerator.load_tools_from_module.

        Args:
            module_path: Path to the user tools module to load.
            functions_only: If True, only ``inspect.isfunction`` members are
                accepted (excludes callable class instances). Defaults to False
                to preserve the broader ``isfunction or callable`` behaviour.
            skip_private: If True, members whose name starts with ``_`` are
                skipped. Defaults to False.
            module_name: Name assigned to the loaded module by the safe loader.
        """
        from praisonai_code._safe_loader import load_user_module
        # module_path is an explicit caller-provided path; allow absolute files
        # outside CWD (still gated by PRAISONAI_ALLOW_LOCAL_TOOLS).
        module = load_user_module(module_path, name=module_name, allow_outside_cwd=True)
        if module is None:
            return {}

        return extract_functions_from_loaded_module(
            module, functions_only=functions_only, skip_private=skip_private
        )


    def load_classes_from_module(self, module_path: str) -> Dict[str, Callable]:
        """Public replacement for AgentsGenerator.load_tools_from_module_class.
        Promotes _extract_tool_classes from private to public."""
        from praisonai_code._safe_loader import load_user_module
        # module_path is an explicit caller-provided path; allow absolute files
        # outside CWD (still gated by PRAISONAI_ALLOW_LOCAL_TOOLS).
        module = load_user_module(module_path, name="tools_module", allow_outside_cwd=True)
        return {} if module is None else self._extract_tool_classes(module)


    def load_functions_from_package(self, package_path: Path | str) -> Dict[str, Callable]:
        """Safe replacement that uses _safe_loader instead of importlib."""
        pkg = Path(package_path)
        out: Dict[str, Callable] = {}
        for py in pkg.glob("*.py"):
            if py.name.startswith("__"):
                continue
            out.update(self.load_functions_from_module(str(py.resolve())))
        return out
    
    def resolve_tools_and_toolsets(
        self, 
        tool_names: Optional[List[str]] = None,
        toolset_names: Optional[List[str]] = None
    ) -> List[Callable]:
        """Resolve both individual tools and toolset groups to callables.
        
        Args:
            tool_names: List of individual tool names
            toolset_names: List of toolset names to expand
            
        Returns:
            Combined list of callables from tools and toolsets
        """
        all_tools = []
        
        # Add explicit tools
        if tool_names:
            all_tools.extend(self.resolve_many(tool_names))
        
        # Add toolset tools
        if toolset_names:
            all_tools.extend(self.resolve_toolsets(toolset_names))
        
        # Deduplicate while preserving order
        deduped: List[Callable] = []
        seen: set[int] = set()
        for tool in all_tools:
            marker = id(tool)
            if marker in seen:
                continue
            seen.add(marker)
            deduped.append(tool)
        return deduped


# Context-local resolver for multi-project safety
import contextlib
from collections import OrderedDict
from typing import Iterator

_resolver_var: contextvars.ContextVar[Optional[ToolResolver]] = contextvars.ContextVar(
    "tool_resolver", default=None,
)

# CWD-anchored cache for the *unscoped* default. Keyed by the resolved
# ``tools.py`` path (which encodes the current working directory), so a caller in
# ``/tenants/A`` and one in ``/tenants/B`` get distinct resolvers instead of the
# first caller pinning its CWD into the root context for the whole process.
_UNSCOPED_CACHE: "OrderedDict[str, ToolResolver]" = OrderedDict()
_UNSCOPED_LOCK = threading.Lock()
_UNSCOPED_MAX = 32


def _get_default_resolver() -> ToolResolver:
    """Return the scoped resolver, else a CWD-anchored resolver for THIS caller.

    Never writes to ``_resolver_var``: ``ContextVar.set()`` from an outermost
    context leaks into the root context and is inherited by every task/thread
    that lacks its own value, which would pin the first caller's CWD
    process-wide (the exact singleton bug this indirection was meant to avoid).

    Callers who want a fixed binding for the duration of a request/task open an
    explicit scope with :func:`scoped_resolver`.

    For test isolation or multi-project CLIs, create explicit ``ToolResolver``
    instances instead of relying on this default.
    """
    scoped = _resolver_var.get()
    if scoped is not None:
        return scoped

    key = str(Path("tools.py").resolve())
    with _UNSCOPED_LOCK:
        cached = _UNSCOPED_CACHE.get(key)
        if cached is not None:
            _UNSCOPED_CACHE.move_to_end(key)
            return cached
        resolver = ToolResolver()
        _UNSCOPED_CACHE[key] = resolver
        _UNSCOPED_CACHE.move_to_end(key)
        while len(_UNSCOPED_CACHE) > _UNSCOPED_MAX:
            _UNSCOPED_CACHE.popitem(last=False)
        return resolver


@contextlib.contextmanager
def scoped_resolver(resolver: ToolResolver) -> Iterator[ToolResolver]:
    """Bind ``resolver`` for the duration of the ``with`` block.

    Server request handlers, ``RunContext``, and per-tenant middleware wrap their
    work with this so tool resolution honours the caller's CWD/project without
    leaking into sibling contexts::

        with scoped_resolver(ToolResolver()):
            ...
    """
    token = _resolver_var.set(resolver)
    try:
        yield resolver
    finally:
        _resolver_var.reset(token)


def reset_default_resolver() -> None:
    """Explicit invalidation hook for daemons / IDE plugins switching projects.

    Clears any scoped binding in the current context and drops the CWD-anchored
    default cache so the next resolution rebuilds against the current CWD.
    """
    _resolver_var.set(None)
    with _UNSCOPED_LOCK:
        _UNSCOPED_CACHE.clear()


# Convenience functions that use cached default resolver for performance
def resolve_tool(name: str, resolver: Optional[ToolResolver] = None) -> Optional[Callable]:
    """Resolve a tool name to a callable.
    
    Args:
        name: Tool name to resolve
        resolver: Optional resolver instance. If None, uses cached default resolver.
        
    Returns:
        Callable if found, None otherwise
        
    Note:
        When resolver=None, uses a context-local cached resolver anchored to the
        working directory for that context. For test isolation or multi-project
        CLIs, pass an explicit resolver instance.
    """
    return (resolver or _get_default_resolver()).resolve(name)


def resolve_tools(names: List[str], resolver: Optional[ToolResolver] = None) -> List[Callable]:
    """Resolve multiple tool names to callables.
    
    Args:
        names: List of tool names
        resolver: Optional resolver instance. If None, uses cached default resolver.
        
    Returns:
        List of resolved callables
    """
    return (resolver or _get_default_resolver()).resolve_many(names)


def list_available_tools(resolver: Optional[ToolResolver] = None) -> Dict[str, str]:
    """List all available tools with descriptions.
    
    Args:
        resolver: Optional resolver instance. If None, uses cached default resolver.
    
    Returns:
        Dict mapping tool names to descriptions
    """
    return (resolver or _get_default_resolver()).list_available()


def has_tool(name: str, resolver: Optional[ToolResolver] = None) -> bool:
    """Check if a tool name can be resolved.
    
    Args:
        name: Tool name to check
        resolver: Optional resolver instance. If None, uses cached default resolver.
        
    Returns:
        True if tool exists, False otherwise
    """
    return (resolver or _get_default_resolver()).has_tool(name)


def validate_yaml_tools(yaml_config: Dict[str, Any], resolver: Optional[ToolResolver] = None) -> List[str]:
    """Validate that all tools in YAML config can be resolved.
    
    Args:
        yaml_config: Parsed YAML configuration
        resolver: Optional resolver instance. If None, uses cached default resolver.
        
    Returns:
        List of missing tool names
    """
    return (resolver or _get_default_resolver()).validate_yaml_tools(yaml_config)


def describe_unresolved(name: str, resolver: Optional[ToolResolver] = None) -> str:
    """Explain why a tool name did not resolve, with an actionable fix hint.

    Args:
        name: The unresolved tool name.
        resolver: Optional resolver instance. If None, uses cached default resolver.

    Returns:
        A single-line, human-readable reason + fix hint.
    """
    return (resolver or _get_default_resolver()).describe_unresolved(name)


def resolve_toolsets(toolset_names: List[str], resolver: Optional[ToolResolver] = None) -> List[Callable]:
    """Resolve named toolset groups to callables.
    
    Args:
        toolset_names: List of toolset names to resolve
        resolver: Optional resolver instance. If None, uses cached default resolver.
        
    Returns:
        List of resolved callables from all toolsets
    """
    return (resolver or _get_default_resolver()).resolve_toolsets(toolset_names)


def resolve_tools_and_toolsets(
    tool_names: Optional[List[str]] = None,
    toolset_names: Optional[List[str]] = None,
    resolver: Optional[ToolResolver] = None
) -> List[Callable]:
    """Resolve both individual tools and toolset groups to callables.
    
    Args:
        tool_names: List of individual tool names
        toolset_names: List of toolset names to expand
        resolver: Optional resolver instance. If None, uses cached default resolver.
        
    Returns:
        Combined list of callables from tools and toolsets
    """
    return (resolver or _get_default_resolver()).resolve_tools_and_toolsets(tool_names, toolset_names)


