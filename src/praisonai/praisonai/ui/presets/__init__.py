"""Single source of truth for the bundled UI presets.

Each ``praisonai.ui_<name>`` subpackage used to hold a near-identical
``default_app.py`` that was nothing but ``build_ui_app(UIPreset(...))``; the
only real difference between them was the preset row. The rows live here now,
so a theme, a title or a starter list is edited in one place and the launchers
resolve a preset by name with :func:`get_preset`.

The ``ui_*`` subpackages stay as compatibility shims for their historical
import paths (``praisonai.ui_bot.default_app`` etc.) and for the file-based
launchers that run ``aiui run <app.py>``.
"""

from __future__ import annotations

import os

from praisonai.integration.host_app import DASHBOARD_PAGES, UIPreset

__all__ = ["PRESETS", "create_chat_agent", "get_preset", "load_agents_from_yaml"]


def _llm() -> str:
    """Model the bundled presets run, unless ``MODEL_NAME`` overrides it."""
    return os.getenv("MODEL_NAME", os.getenv("PRAISONAI_MODEL", "gpt-4o-mini"))


def load_agents_from_yaml():
    """Load agents from agents.yaml and register them."""
    try:
        import yaml
        from praisonaiui.features.agents import get_agent_registry

        if os.path.exists("agents.yaml"):
            with open("agents.yaml", "r") as f:
                config = yaml.safe_load(f)

            if config and "agents" in config:
                registry = get_agent_registry()
                for agent in config["agents"]:
                    registry.register(agent["name"], agent)
    except Exception as e:
        print(f"Failed to load agents from YAML: {e}")


def create_chat_agent(settings):
    """Agent factory for the chat preset: the agent plus external-tool wiring."""
    try:
        from praisonaiagents import Agent

        from praisonai.ui._external_agents import external_agent_tools

        tools = external_agent_tools(
            settings or {},
            workspace=os.environ.get("PRAISONAI_WORKSPACE", "."),
        )
        return Agent(
            name="PraisonAI",
            instructions="You are a helpful assistant. Delegate coding/analysis tasks to external subagents when available.",
            llm=_llm(),
            tools=tools if tools else None,
        )
    except ImportError:
        return None


def _realtime_manager():
    """The manager that turns on the chat composer's microphone (aiui >= 0.3.172).

    Speech is transcribed into the message box. The import used to point at
    ``praisonaiui.realtime``, a module that never existed, so voice stayed off.
    """
    try:
        from praisonaiui.features.realtime import OpenAIRealtimeManager

        return OpenAIRealtimeManager()
    except Exception:  # older aiui, or the manager cannot start: text chat still works
        return None


PRESETS: dict[str, UIPreset] = {
    "chat": UIPreset(
        title="PraisonAI Chat",
        logo="🤖",
        pages=DASHBOARD_PAGES,
        theme={"preset": "blue", "dark_mode": True, "radius": "lg"},
        agent_kwargs={
            "name": "PraisonAI",
            "instructions": "You are a helpful assistant. Delegate coding/analysis tasks to external subagents when available.",
            "llm": _llm(),
        },
        starters=[
            {"label": "Research", "message": "Research the latest AI trends", "icon": "🔬"},
            {"label": "Write", "message": "Write a blog post about AI agents", "icon": "✍️"},
            {"label": "Code", "message": "Write a Python function to sort a list", "icon": "💻"},
            {"label": "Brainstorm", "message": "Give me 5 startup ideas using AI agents", "icon": "💡"},
        ],
        welcome="👋 Hi! I'm your PraisonAI assistant. Ask me anything!",
        openai_fallback=True,
        agent_factory=create_chat_agent,
    ),
    "agents": UIPreset(
        title="PraisonAI Agents",
        logo="🤖",
        pages=["chat", "agents", "memory", "sessions"],
        theme={"preset": "blue", "dark_mode": True, "radius": "lg"},
        agent_kwargs={
            "name": "AgentsRunner",
            "instructions": "You are an agent runner that coordinates YAML-defined workflows.",
            "llm": _llm(),
        },
        starters=[
            {"label": "List Agents", "message": "Show me available agents", "icon": "📋"},
            {"label": "Run Workflow", "message": "Execute the default workflow", "icon": "▶️"},
            {"label": "Agent Status", "message": "Check agent system status", "icon": "📊"},
            {"label": "Help", "message": "How do I define agents in YAML?", "icon": "❓"},
        ],
        welcome="🤖 Welcome to PraisonAI Agents! I coordinate YAML-defined agent workflows.",
        agent_loader=load_agents_from_yaml,
    ),
    "bot": UIPreset(
        title="PraisonAI Bot",
        logo="🤖",
        pages=["chat", "sessions"],
        theme={"preset": "green", "dark_mode": True, "radius": "lg"},
        agent_kwargs={
            "name": "PraisonBot",
            "instructions": "You are a helpful bot assistant. Break down your reasoning into clear steps.",
            "llm": _llm(),
        },
        starters=[
            {"label": "Help", "message": "What can you help me with?", "icon": "❓"},
            {"label": "Status", "message": "What's your current status?", "icon": "📊"},
            {"label": "Commands", "message": "What commands do you understand?", "icon": "⌨️"},
            {"label": "About", "message": "Tell me about yourself", "icon": "ℹ️"},
        ],
        welcome="🤖 Hi! I'm your PraisonAI Bot. I can help with various tasks and show you step-by-step reasoning.",
    ),
    "dashboard": UIPreset(
        title="PraisonAI Unified Dashboard",
        logo="🌟",
        pages=[
            "chat",
            "agents",
            "memory",
            "knowledge",
            "skills",
            "sessions",
            "usage",
            "config",
            "logs",
        ],
        theme={"preset": "blue", "dark_mode": True, "radius": "lg"},
        agent_kwargs={
            "name": "PraisonAI",
            "instructions": "You are a helpful assistant for the PraisonAI unified dashboard.",
            "llm": _llm(),
        },
        starters=[
            {"label": "Dashboard", "message": "Show me the dashboard overview", "icon": "📊"},
            {"label": "Agents", "message": "List all available agents", "icon": "🤖"},
            {"label": "Help", "message": "How do I use this dashboard?", "icon": "❓"},
            {"label": "Status", "message": "Check system status", "icon": "🔍"},
        ],
        welcome="🌟 Welcome to PraisonAI Unified Dashboard! Access all features from the sidebar.",
    ),
    "realtime": UIPreset(
        title="PraisonAI Realtime Voice",
        logo="🎤",
        pages=["chat", "sessions"],
        theme={"preset": "red", "dark_mode": True, "radius": "lg"},
        agent_kwargs={
            "name": "RealtimeAssistant",
            "instructions": "You are a voice-optimized assistant. Keep responses conversational and concise for voice interaction.",
            "llm": _llm(),
        },
        starters=[
            {"label": "Voice Test", "message": "Test my microphone", "icon": "🎙️"},
            {"label": "Quick Chat", "message": "Let's have a conversation", "icon": "💬"},
            {"label": "Settings", "message": "Configure voice settings", "icon": "⚙️"},
            {"label": "Help", "message": "How do I use voice commands?", "icon": "❓"},
        ],
        welcome="🎤 Welcome to PraisonAI Realtime Voice! Type a message below to start the conversation.",
        # realtime_manager is filled in by get_preset(): building it starts voice.
    ),
    "replay": UIPreset(
        title="PraisonAI Replay",
        pages=["replay"],
        sidebar=False,
        theme={"preset": "blue", "dark_mode": False, "radius": "lg"},
        welcome="PraisonAI Replay: pick a run to see what happened.",
    ),
}


def get_preset(name: str) -> UIPreset:
    """Return the bundled preset registered under ``name``."""
    try:
        preset = PRESETS[name]
    except KeyError:
        available = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown UI preset {name!r}. Available: {available}") from None
    # Built on first use, so opening another UI never starts the voice manager.
    if name == "realtime" and preset.realtime_manager is None:
        preset.realtime_manager = _realtime_manager()
    return preset
