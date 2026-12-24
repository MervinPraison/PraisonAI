"""Every bundled UI greets the user in the new-chat hero.

aiui >= 0.3.170 shows the ``@aiui.welcome`` text in every layout, so each app
must set one, and the text must not promise a control the app shell lacks.
The six apps are rows of ``praisonai.ui.presets.PRESETS``.
"""
import ast
from pathlib import Path

import praisonai_bot
import pytest

import praisonai
import praisonai.ui.presets
from praisonai.ui.presets import PRESETS

WRAPPER = Path(praisonai.__file__).parent
PRESET_APPS = {
    "ui_chat": "chat",
    "ui_agents": "agents",
    "ui_bot": "bot",
    "ui_realtime": "realtime",
    "ui_dashboard": "dashboard",
    "ui_replay": "replay",
}


@pytest.mark.parametrize("app_dir,preset_name", sorted(PRESET_APPS.items()))
def test_preset_apps_set_a_welcome(app_dir, preset_name):
    assert (WRAPPER / app_dir / "default_app.py").exists()
    text = PRESETS[preset_name].welcome
    assert text.strip()
    # The app shell has no microphone button; the greeting must not send
    # people looking for one.
    assert "microphone button" not in text.lower()


def test_claw_app_registers_a_welcome():
    src = Path(praisonai_bot.__file__).parent / "claw" / "default_app.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    decorated = [
        ast.unparse(d)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for d in node.decorator_list
    ]
    assert "aiui.welcome" in decorated


def test_realtime_ui_turns_on_the_composer_microphone():
    """aiui >= 0.3.172 ships the manager in praisonaiui.features.realtime.

    The app imported ``praisonaiui.realtime``, which never existed, so the
    ImportError left realtime_manager as None and the microphone stayed off.
    The manager is built with the preset in ``praisonai.ui.presets`` now.
    """
    src = Path(praisonai.ui.presets.__file__).read_text(encoding="utf-8")
    assert "from praisonaiui.features.realtime import OpenAIRealtimeManager" in src
    assert "from praisonaiui.realtime import" not in src
    assert "preset.realtime_manager = _realtime_manager()" in src


def test_claw_lists_the_connect_page():
    from praisonai_bot.integration.host_app import DASHBOARD_PAGES

    src = (Path(praisonai_bot.__file__).parent / "claw" / "default_app.py").read_text(
        encoding="utf-8"
    )
    assert "pages=DASHBOARD_PAGES" in src
    assert "connect" in DASHBOARD_PAGES


def test_ui_chat_shows_the_dashboard_pages():
    """`praisonai ui` and `praisonai dashboard` show the same sidebar pages."""
    from praisonai_bot.integration.host_app import DASHBOARD_PAGES

    preset = PRESETS["chat"]
    assert preset.pages is DASHBOARD_PAGES
    # UIPreset defaults: sidebar and page header shown.
    assert preset.sidebar is True and preset.page_header is True
