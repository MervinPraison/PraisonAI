"""Official PraisonAI → PraisonAIUI host bootstrap (Pattern B).

Wires ``PraisonAISessionDataStore`` + ``PraisonAIProvider`` before ``create_app()``.
Set ``PRAISONAI_HOST_LEGACY=1`` to skip provider wiring (callback-only mode).
"""

from __future__ import annotations

import os
import contextvars
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

# Use context variable instead of module-level global for multi-agent safety
_configured_context: contextvars.ContextVar[bool] = contextvars.ContextVar('host_configured', default=False)

# For testing: also maintain a module-level flag that can be accessed across contexts
_configured_global = False

# Backward compatibility for tests
def reset_configuration() -> None:
    """Reset configuration state for testing. Use instead of host_app._CONFIGURED = False."""
    global _configured_global
    _configured_context.set(False)
    _configured_global = False
    
    # Also clear any cached state that might be lingering
    try:
        import praisonaiui.server as srv
        if hasattr(srv, '_provider'):
            srv._provider = None
        if hasattr(srv, '_datastore'):
            srv._datastore = None
        # Clear any other potentially cached state
        if hasattr(srv, '_app'):
            srv._app = None
        # Clear backends registry if it exists
        try:
            import praisonaiui.backends as backends
            if hasattr(backends, 'clear_backends'):
                backends.clear_backends()
            elif hasattr(backends, '_backends'):
                backends._backends.clear()
        except (ImportError, AttributeError):
            pass
    except ImportError:
        pass

def is_configured() -> bool:
    """Check if configuration has been applied in current context."""
    return _configured_context.get() or _configured_global

# Backward compatibility shim for tests that assign host_app._CONFIGURED = False
class _ConfiguredShim:
    """Backward compatibility shim that proxies to both ContextVar and global."""
    def __get__(self, obj, objtype=None):
        return _configured_context.get() or _configured_global
    
    def __set__(self, obj, value):
        global _configured_global
        _configured_context.set(bool(value))
        _configured_global = bool(value)
        
    def __bool__(self):
        return _configured_context.get() or _configured_global

# Expose the shim so tests can still use host_app._CONFIGURED = False 
_CONFIGURED = _ConfiguredShim()


# aiui's Theme page (the built-in ``theme-picker`` record). It is how a viewer
# picks light/dark/preset in the dashboard and how the command palette reaches
# that choice, so a ``pages=`` whitelist never hides it.
THEME_PAGE_ID = "theme-picker"


def _whitelist_with_theme_page(pages: Sequence[str]) -> List[str]:
    """``pages`` as a list, with aiui's Theme page kept visible."""
    out = list(pages)
    if THEME_PAGE_ID not in out:
        out.append(THEME_PAGE_ID)
    return out


def is_legacy_host() -> bool:
    """True when callback-only ``@aiui.reply`` mode is requested."""
    return os.environ.get("PRAISONAI_HOST_LEGACY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def configure_host(
    *,
    pages: Optional[Sequence[str]] = None,
    title: str = "PraisonAI",
    logo: str = "🤖",
    sidebar: bool = True,
    page_header: bool = True,
    theme: Optional[Dict[str, Any]] = None,
    agents: Optional[List[Any]] = None,
    agent_kwargs: Optional[Dict[str, Any]] = None,
    gateway: Any = None,
    modules: Optional[Sequence[str]] = None,
    style: str = "app",
    layout: Optional[str] = None,
    context_paths: Optional[Sequence[str]] = None,
    no_context: bool = False,
    context_cwd: Optional[str] = None,
    context_token_budget: int = 8000,
    **kwargs: Any,
) -> None:
    """Apply PraisonAIUI host settings and wire L1 backends (unless legacy mode)."""
    global _configured_global
    
    # Check if already configured in this context to avoid duplicate configuration
    if _configured_context.get() or _configured_global:
        return

    import praisonaiui as aiui
    from praisonai_bot._wrapper_bridge import import_wrapper_module

    datastore_mod = import_wrapper_module("praisonai.ui._aiui_datastore")
    aiui.set_datastore(datastore_mod.PraisonAISessionDataStore())
    aiui.set_style(style)
    # With no layout, aiui picks: create_app() opens Chat + Canvas, and
    # ``aiui run`` (aiui >= 0.3.169) opens the plain Chat layout. Only call
    # set_layout for an explicit layout: it overrides the YAML ``layout:`` key,
    # so calling it by default would hide the user's choice. Layouts:
    # chat-canvas, chat, workbench, command, guided, mission.
    if style == "app" and layout and hasattr(aiui, "set_layout"):
        aiui.set_layout(layout)
    aiui.set_branding(title=title, logo=logo)

    if pages is not None:
        # The whitelist picks which feature pages show; it must not take away
        # the viewer's light/dark choice (aiui's Theme page).
        aiui.set_pages(_whitelist_with_theme_page(pages))

    dashboard_opts: Dict[str, Any] = {"sidebar": sidebar, "page_header": page_header}
    if modules:
        dashboard_opts["modules"] = list(modules)
    aiui.set_dashboard(**dashboard_opts)

    if theme:
        aiui.set_theme(**theme)

    try:
        ext_mod = import_wrapper_module("praisonai.ui._external_agents")
        external = ext_mod.aiui_settings_entries()
        if external and hasattr(aiui, "set_settings"):
            aiui.set_settings(external)
    except ImportError:
        pass

    if gateway is not None:
        try:
            from praisonaiui.features._gateway_ref import set_gateway

            set_gateway(gateway)
        except ImportError:
            pass

    if not is_legacy_host():
        from praisonaiui.providers import PraisonAIProvider
        from praisonaiui.server import set_provider
        import praisonaiui.server as srv
        
        # Check if a provider is already set (e.g., by tests)
        # Only set a new provider if none exists
        if not hasattr(srv, '_provider') or srv._provider is None:
            kwargs = dict(agent_kwargs or {})
            if agents:
                set_provider(PraisonAIProvider(agents=list(agents), **kwargs))
            else:
                # Load context files. When explicit paths are given, load those;
                # otherwise auto-discover AGENTS.md-style project context by
                # walking up to the project root (unless opted out).
                instructions = kwargs.pop("instructions", "You are a helpful assistant.")
                # Honour both the first-class ``no_context`` param and a value
                # threaded through ``agent_kwargs`` for backward compatibility.
                opt_out = no_context or bool(kwargs.pop("no_context", False))
                if not opt_out:
                    try:
                        from pathlib import Path
                        from praisonai_bot.integration.context_files import load_context_files
                        if context_paths is not None:
                            # Explicit list (including empty) is authoritative:
                            # an empty list means "load nothing", not "discover".
                            context = load_context_files(list(context_paths))
                        else:
                            cwd = Path(context_cwd) if context_cwd else None
                            context = load_context_files(cwd=cwd, walk_up=True)
                        if context:
                            budget = context_token_budget or 0
                            if budget and len(context) > budget:
                                context = context[:budget] + "\n... [project context truncated]"
                            instructions = f"{instructions}\n\nContext:\n{context}"
                    except ImportError:
                        pass  # Context files helper is optional
                
                set_provider(
                    PraisonAIProvider(
                        name=kwargs.pop("name", "PraisonAI"),
                        instructions=instructions,
                        llm=kwargs.pop(
                            "llm", os.getenv("PRAISONAI_MODEL", "gpt-6-luna")
                        ),
                        **kwargs,
                    )
                )
        setup_bridges()

    # Register L3 dashboard pages
    try:
        from praisonai_bot.integration.pages import workflow_runs, bot_health  # noqa: F401 (registers the pages)
    except ImportError:
        pass  # L3 pages are optional

    _configured_context.set(True)
    _configured_global = True


def _import_wrapper_bridge(name: str):
    """Import a wrapper bridge, preferring ``praisonai.ui_host``.

    Falls back to the pre-rename ``praisonai.integration`` path so a newer
    praisonai-bot can still pair with an older praisonai wrapper.
    """
    from praisonai_bot._wrapper_bridge import import_wrapper_module

    try:
        return import_wrapper_module(f"praisonai.ui_host.bridges.{name}")
    except ImportError:
        return import_wrapper_module(f"praisonai.integration.bridges.{name}")


def setup_bridges() -> None:
    """Register optional L1→L2 bridge hooks (usage sink, schedules, aiui backends)."""
    import logging

    log = logging.getLogger(__name__)
    sink = None
    usage_bridge = None

    try:
        usage_bridge = _import_wrapper_bridge("usage_bridge")
        sink = usage_bridge.register_usage_sink()
    except ImportError as exc:
        log.debug("usage bridge unavailable: %s", exc)
    except Exception as exc:
        log.warning("usage bridge unavailable: %s", exc)

    try:
        schedules_runner = _import_wrapper_bridge("schedules_runner")
        schedules_runner.ensure_schedule_runner()
    except ImportError as exc:
        log.debug("schedule runner unavailable: %s", exc)
    except Exception as exc:
        log.warning("schedule runner unavailable: %s", exc)

    try:
        import praisonaiui.backends as backends

        hooks_query = _import_wrapper_bridge("hooks_query")
        workflows_service = _import_wrapper_bridge("workflows_service")
        approvals_bridge = _import_wrapper_bridge("approvals_bridge")

        def _workflow_backend(wf_id, *, workflow, input_data):
            text = (input_data or {}).get("text") or (input_data or {}).get("message") or ""
            return workflows_service.run_workflow(
                wf_id, input_text=text, workflow_config=workflow
            )

        backends.set_backend("hooks", hooks_query.list_hooks_for_api)
        backends.set_backend("workflows", _workflow_backend)
        if sink is not None:
            backends.set_backend("usage_sink", sink)
        if usage_bridge is not None:
            query = usage_bridge.get_usage_query()
            if query is not None:
                backends.set_backend("usage_query", query)
        backends.set_backend("approvals_pending", approvals_bridge.list_pending_approvals)
        backends.set_backend("approvals_policies", approvals_bridge.get_approval_policies)

        from praisonai_bot.integration.bridges.kanban_bridge import register_kanban_backends

        register_kanban_backends()

    except Exception as exc:
        log.warning("aiui backend injection failed: %s", exc)


def create_host_app():
    """Return the Starlette app from PraisonAIUI (call after ``configure_host``)."""
    from praisonaiui.server import create_app

    if not (_configured_context.get() or _configured_global):
        configure_host()
    return create_app()


def build_host_app(**configure_kwargs):
    """One-shot: configure host + return ``create_app()``."""
    configure_host(**configure_kwargs)
    return create_host_app()


# Sidebar pages of the full dashboard. `praisonai dashboard` (claw) and
# `praisonai ui` both use this list, so the two show the same app.
DASHBOARD_PAGES = [
    "chat",
    "channels",
    "agents",
    "skills",
    "memory",
    "knowledge",
    "cron",
    "guardrails",
    "sessions",
    "usage",
    "kanban",        # ADD
    "jobs-board",    # ADD
    "config",
    "connect",       # connect editors and agents to the MCP server (aiui >= 0.3.172)
    "logs",
    "debug",
]


@dataclass
class UIPreset:
    """UI configuration preset for standardizing UI app creation."""
    title: str = "PraisonAI"
    logo: str = "🤖"
    pages: List[str] = field(default_factory=lambda: ["chat"])
    theme: Dict[str, Any] = field(default_factory=lambda: {"preset": "blue", "dark_mode": True, "radius": "lg"})
    agent_kwargs: Dict[str, Any] = field(default_factory=dict)
    starters: List[Dict[str, str]] = field(default_factory=list)
    welcome: str = "👋 Hi! I'm your PraisonAI assistant."
    sidebar: bool = True
    page_header: bool = True
    openai_fallback: bool = False
    settings_handler: Optional[Callable] = None
    agent_factory: Optional[Callable] = None
    realtime_manager: Optional[Any] = None  # For OpenAIRealtimeManager
    agent_loader: Optional[Callable] = None  # For loading agents from YAML
    # The app shell layout. The bundled UIs run under ``aiui run``, which opens
    # the plain Chat layout unless the app picks one, so they ask for Chat +
    # Canvas (tables and code the agent writes open beside the chat). None
    # leaves the choice to aiui; AIUI_LAYOUT still overrides either.
    layout: Optional[str] = "chat-canvas"


def build_ui_app(preset: UIPreset):
    """Build a UI app from a preset configuration."""
    import praisonaiui as aiui
    
    # Configure the host with preset values
    configure_host(
        title=preset.title,
        logo=preset.logo,
        pages=preset.pages,
        sidebar=preset.sidebar,
        page_header=preset.page_header,
        theme=preset.theme,
        agent_kwargs=preset.agent_kwargs,
        layout=preset.layout,
    )
    
    # Set up starters if provided
    if preset.starters:
        @aiui.starters
        async def _starters():
            return preset.starters
    
    # Set up welcome message
    @aiui.welcome
    async def _welcome():
        await aiui.say(preset.welcome)
    
    # Set up realtime manager if provided
    if preset.realtime_manager:
        aiui.set_realtime_manager(preset.realtime_manager)
    
    # Load agents from YAML if loader provided
    if preset.agent_loader:
        preset.agent_loader()
    
    # Set up legacy host handlers if needed
    if is_legacy_host():
        _agents_cache = {}
        
        # Settings handler if provided
        if preset.settings_handler:
            @aiui.settings
            async def _settings(new_settings):
                session_id = getattr(aiui.current_session, "id", "default")
                _agents_cache.pop(session_id, None)
                if preset.settings_handler:
                    await preset.settings_handler(new_settings)
        
        # Reply handler with caching
        @aiui.reply
        async def _reply(message: str, settings: dict | None = None):
            session_id = getattr(aiui.current_session, "id", "default")
            settings_key = str(sorted((settings or {}).items()))
            cache_key = f"{session_id}:{settings_key}"
            
            # Get or create agent
            if cache_key not in _agents_cache:
                if preset.agent_factory:
                    _agents_cache[cache_key] = preset.agent_factory(settings)
                else:
                    # Default agent creation
                    from praisonaiagents import Agent
                    _agents_cache[cache_key] = Agent(**preset.agent_kwargs)
            
            agent = _agents_cache[cache_key]
            
            # Process with agent
            if agent is not None:
                try:
                    await aiui.think("Thinking...")
                    result = await agent.achat(str(message))
                    response_text = str(result) if result else ""
                    
                    # Stream response
                    words = response_text.split(" ")
                    for i, word in enumerate(words):
                        await aiui.stream_token(word + (" " if i < len(words) - 1 else ""))
                    return
                except Exception as e:
                    if not preset.openai_fallback:
                        await aiui.say(f"❌ Error: {e}")
                        return
                    await aiui.say(f"⚠️ Agent error: {e}. Falling back to OpenAI...")
            
            # OpenAI fallback if enabled
            if preset.openai_fallback:
                try:
                    from openai import AsyncOpenAI
                    api_key = os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        await aiui.say("❌ Please set OPENAI_API_KEY environment variable.")
                        return
                    
                    client = AsyncOpenAI(api_key=api_key)
                    stream = await client.chat.completions.create(
                        model=os.getenv("PRAISONAI_MODEL", "gpt-6-luna"),
                        messages=[
                            {"role": "system", "content": preset.agent_kwargs.get("instructions", "You are a helpful assistant.")},
                            {"role": "user", "content": str(message)},
                        ],
                        stream=True,
                    )
                    
                    async for chunk in stream:
                        delta = chunk.choices[0].delta
                        if delta.content:
                            await aiui.stream_token(delta.content)
                except ImportError:
                    await aiui.say("❌ Please install openai: `pip install openai`")
                except Exception as e:
                    await aiui.say(f"❌ OpenAI error: {e}")
        
        # Cancel handler
        @aiui.cancel
        async def _cancel():
            await aiui.say("⏹️ Stopped.")
    
    return create_host_app()
