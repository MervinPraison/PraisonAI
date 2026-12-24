"""The six bundled UI apps are rows of one preset registry.

``theme``, ``title``, ``pages``, ``agent_kwargs``, ``starters`` and ``welcome``
used to be copied into six near-identical ``ui_*/default_app.py`` files. They
live in ``praisonai.ui.presets.PRESETS`` now and the subpackages are shims, so
these tests pin three things: the registry contents match the six files it
replaced, the historical import paths still build the same preset, and every
launcher path still resolves to a file that exists.
"""

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

import praisonai
from praisonai.integration.host_app import DASHBOARD_PAGES, UIPreset
from praisonai.ui import presets as ui_presets
from praisonai.ui.presets import PRESETS, get_preset

WRAPPER = Path(praisonai.__file__).parent

# The six subpackages and the registry row each one builds.
SHIMS = {
    "ui_agents": "agents",
    "ui_bot": "bot",
    "ui_chat": "chat",
    "ui_dashboard": "dashboard",
    "ui_realtime": "realtime",
    "ui_replay": "replay",
}

# What each of the six ``default_app.py`` files passed to ``build_ui_app``
# before the consolidation. ``agent_kwargs["llm"]`` is excluded on purpose: it
# is read from the environment, and ``test_every_preset_uses_the_same_model``
# covers it.
EXPECTED = {
    "agents": {
        "title": "PraisonAI Agents",
        "logo": "🤖",
        "pages": ["chat", "agents", "memory", "sessions"],
        "theme": {"preset": "blue", "dark_mode": True, "radius": "lg"},
        "agent_kwargs": {
            "name": "AgentsRunner",
            "instructions": "You are an agent runner that coordinates YAML-defined workflows.",
        },
        "starters": [
            {"label": "List Agents", "message": "Show me available agents", "icon": "📋"},
            {"label": "Run Workflow", "message": "Execute the default workflow", "icon": "▶️"},
            {"label": "Agent Status", "message": "Check agent system status", "icon": "📊"},
            {"label": "Help", "message": "How do I define agents in YAML?", "icon": "❓"},
        ],
        "welcome": "🤖 Welcome to PraisonAI Agents! I coordinate YAML-defined agent workflows.",
    },
    "bot": {
        "title": "PraisonAI Bot",
        "logo": "🤖",
        "pages": ["chat", "sessions"],
        "theme": {"preset": "green", "dark_mode": True, "radius": "lg"},
        "agent_kwargs": {
            "name": "PraisonBot",
            "instructions": "You are a helpful bot assistant. Break down your reasoning into clear steps.",
        },
        "starters": [
            {"label": "Help", "message": "What can you help me with?", "icon": "❓"},
            {"label": "Status", "message": "What's your current status?", "icon": "📊"},
            {"label": "Commands", "message": "What commands do you understand?", "icon": "⌨️"},
            {"label": "About", "message": "Tell me about yourself", "icon": "ℹ️"},
        ],
        "welcome": "🤖 Hi! I'm your PraisonAI Bot. I can help with various tasks and show you step-by-step reasoning.",
    },
    "chat": {
        "title": "PraisonAI Chat",
        "logo": "🤖",
        "theme": {"preset": "blue", "dark_mode": True, "radius": "lg"},
        "agent_kwargs": {
            "name": "PraisonAI",
            "instructions": "You are a helpful assistant. Delegate coding/analysis tasks to external subagents when available.",
        },
        "starters": [
            {"label": "Research", "message": "Research the latest AI trends", "icon": "🔬"},
            {"label": "Write", "message": "Write a blog post about AI agents", "icon": "✍️"},
            {"label": "Code", "message": "Write a Python function to sort a list", "icon": "💻"},
            {"label": "Brainstorm", "message": "Give me 5 startup ideas using AI agents", "icon": "💡"},
        ],
        "welcome": "👋 Hi! I'm your PraisonAI assistant. Ask me anything!",
    },
    "dashboard": {
        "title": "PraisonAI Unified Dashboard",
        "logo": "🌟",
        "pages": [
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
        "theme": {"preset": "blue", "dark_mode": True, "radius": "lg"},
        "agent_kwargs": {
            "name": "PraisonAI",
            "instructions": "You are a helpful assistant for the PraisonAI unified dashboard.",
        },
        "starters": [
            {"label": "Dashboard", "message": "Show me the dashboard overview", "icon": "📊"},
            {"label": "Agents", "message": "List all available agents", "icon": "🤖"},
            {"label": "Help", "message": "How do I use this dashboard?", "icon": "❓"},
            {"label": "Status", "message": "Check system status", "icon": "🔍"},
        ],
        "welcome": "🌟 Welcome to PraisonAI Unified Dashboard! Access all features from the sidebar.",
    },
    "realtime": {
        "title": "PraisonAI Realtime Voice",
        "logo": "🎤",
        "pages": ["chat", "sessions"],
        "theme": {"preset": "red", "dark_mode": True, "radius": "lg"},
        "agent_kwargs": {
            "name": "RealtimeAssistant",
            "instructions": "You are a voice-optimized assistant. Keep responses conversational and concise for voice interaction.",
        },
        "starters": [
            {"label": "Voice Test", "message": "Test my microphone", "icon": "🎙️"},
            {"label": "Quick Chat", "message": "Let's have a conversation", "icon": "💬"},
            {"label": "Settings", "message": "Configure voice settings", "icon": "⚙️"},
            {"label": "Help", "message": "How do I use voice commands?", "icon": "❓"},
        ],
        "welcome": "🎤 Welcome to PraisonAI Realtime Voice! Type a message below to start the conversation.",
    },
    "replay": {
        "title": "PraisonAI Replay",
        "logo": "🤖",
        "pages": ["replay"],
        "sidebar": False,
        "theme": {"preset": "blue", "dark_mode": False, "radius": "lg"},
        "agent_kwargs": {},
        "starters": [],
        "welcome": "PraisonAI Replay: pick a run to see what happened.",
    },
}


def test_registry_holds_the_six_bundled_presets():
    assert set(PRESETS) == set(EXPECTED)
    assert all(isinstance(preset, UIPreset) for preset in PRESETS.values())


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_fields_are_the_ones_the_six_files_had(name):
    preset = PRESETS[name]
    expected = EXPECTED[name]
    agent_kwargs = {k: v for k, v in preset.agent_kwargs.items() if k != "llm"}
    assert preset.title == expected["title"]
    assert preset.logo == expected["logo"]
    assert preset.theme == expected["theme"]
    assert preset.starters == expected["starters"]
    assert preset.welcome == expected["welcome"]
    assert agent_kwargs == expected["agent_kwargs"]
    assert preset.sidebar is expected.get("sidebar", True)
    assert preset.page_header is True
    assert preset.layout == "chat-canvas"
    if "pages" in expected:
        assert preset.pages == expected["pages"]
    else:  # the chat preset shares the dashboard page list by reference
        assert preset.pages is DASHBOARD_PAGES


def test_chat_preset_keeps_its_custom_agent_factory():
    preset = PRESETS["chat"]
    factory = preset.agent_factory
    assert factory is not None
    assert factory.__name__ == "create_chat_agent"
    assert preset.openai_fallback is True
    # The factory delegates to the external-agent tools, so an ImportError
    # inside it leaves the preset usable instead of raising at import.
    assert "external_agent_tools" in inspect.getsource(factory)


def test_agents_preset_keeps_its_yaml_agent_loader():
    loader = PRESETS["agents"].agent_loader
    assert loader is not None
    assert loader.__name__ == "load_agents_from_yaml"


def test_every_preset_uses_the_same_model():
    models = {name: p.agent_kwargs["llm"] for name, p in PRESETS.items() if p.agent_kwargs}
    assert len(set(models.values())) == 1, models


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_get_preset_returns_the_registered_row(name):
    assert get_preset(name) is PRESETS[name]


def test_get_preset_lists_the_available_names_on_an_unknown_name():
    with pytest.raises(KeyError) as excinfo:
        get_preset("nope")
    message = str(excinfo.value)
    for name in PRESETS:
        assert name in message


@pytest.mark.parametrize("app_dir,preset_name", sorted(SHIMS.items()))
def test_legacy_default_app_modules_still_build_their_preset(app_dir, preset_name, monkeypatch):
    """``praisonai.ui_bot.default_app`` and friends keep working, from the registry."""
    from praisonai.integration import host_app

    module_name = f"praisonai.{app_dir}.default_app"
    # Importing the shim here caches it with ``app = ("built", preset)``. Save
    # whatever was in ``sys.modules`` beforehand so the stub can be undone
    # afterwards: ``monkeypatch.delitem`` records no restore when the shim was
    # not imported yet, which would leave the fake cached for later tests that
    # expect a real ``build_ui_app`` result.
    original = sys.modules.get(module_name)
    monkeypatch.setattr(host_app, "build_ui_app", lambda preset: ("built", preset))
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    try:
        module = importlib.import_module(module_name)

        built, preset = module.app
        assert built == "built"
        assert preset is get_preset(preset_name)
        # Public names the six modules exported before they became shims.
        if app_dir == "ui_realtime":
            assert module.realtime_manager is preset.realtime_manager
        if app_dir == "ui_chat":
            assert module.create_chat_agent is preset.agent_factory
        if app_dir == "ui_agents":
            assert module.load_agents_from_yaml is preset.agent_loader
    finally:
        if original is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = original

    # The stubbed module must not survive into later tests.
    assert sys.modules.get(module_name) is not module


@pytest.mark.parametrize("app_dir", sorted(SHIMS))
def test_legacy_modules_no_longer_copy_the_preset_fields(app_dir):
    source = (WRAPPER / app_dir / "default_app.py").read_text(encoding="utf-8")
    assert f'build_ui_app(get_preset("{SHIMS[app_dir]}"))' in source
    assert "UIPreset(" not in source
    assert "starters=[" not in source
    assert "welcome=" not in source


def test_launchers_still_resolve_a_bundled_file():
    """The file-based launchers (``aiui run <path>``) need real files on disk."""
    from praisonai_code.cli.commands.ui import _resolve_bundled_default_app

    for app_dir in SHIMS:
        resolved = _resolve_bundled_default_app(app_dir)
        assert resolved is not None and resolved.exists(), app_dir
        bundled = WRAPPER / app_dir / "default_app.py"
        assert resolved.resolve() == bundled.resolve()


def test_replay_launcher_resolves_the_bundled_file():
    from praisonai.cli.commands.replay import _replay_app_path

    path = _replay_app_path()
    assert path.exists()
    assert path.parent.name == "ui_replay"


def test_realtime_launcher_resolves_the_bundled_file():
    from praisonai_code.cli.commands.ui import _resolve_bundled_default_app

    # cli/commands/realtime.py passes these two names to _launch_aiui_app.
    bundled = _resolve_bundled_default_app("ui_realtime")
    assert bundled is not None and bundled.exists()


def test_dashboard_launcher_builds_the_dashboard_row(monkeypatch):
    from praisonai.cli.commands import dashboard as dashboard_cli
    from praisonai.integration import host_app

    monkeypatch.setattr(host_app, "build_ui_app", lambda preset: ("built", preset))

    assert dashboard_cli._load_bundled_dashboard_app() == ("built", get_preset("dashboard"))


def test_only_the_realtime_preset_builds_the_voice_manager(monkeypatch):
    """The registry holds every row, but opening another UI must not start voice."""
    import types

    built = []

    class FakeManager:
        def __init__(self):
            built.append(self)

    for name in ("praisonaiui", "praisonaiui.features"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    realtime = types.ModuleType("praisonaiui.features.realtime")
    realtime.OpenAIRealtimeManager = FakeManager
    monkeypatch.setitem(sys.modules, "praisonaiui.features.realtime", realtime)

    # A private copy of the registry module, so its rows are fresh and unshared.
    spec = importlib.util.spec_from_file_location("_fresh_presets", ui_presets.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)

    for name in set(PRESETS) - {"realtime"}:
        assert fresh.get_preset(name).realtime_manager is None
    assert built == []

    manager = fresh.get_preset("realtime").realtime_manager
    assert built == [manager]
    assert fresh.get_preset("realtime").realtime_manager is manager
    assert built == [manager]
