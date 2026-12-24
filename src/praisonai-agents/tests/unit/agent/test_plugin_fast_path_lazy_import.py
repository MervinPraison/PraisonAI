"""The zero-plugin Agent init path must not import the plugin manager (#7895)."""

import os
import subprocess
import sys
import types
from pathlib import Path

from praisonaiagents.agent import tool_execution

PACKAGE_ROOT = Path(__file__).resolve().parents[3]

_SCRIPT = """
import sys
from praisonaiagents import Agent

Agent(instructions="hi", model="gpt-4o-mini")
loaded = sorted(
    name for name in ("praisonaiagents.plugins.manager", "praisonaiagents.plugins.plugin")
    if name in sys.modules
)
print("LOADED=" + ",".join(loaded))
"""


def test_agent_without_plugins_does_not_import_plugin_manager(tmp_path):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PRAISONAI_") and key not in ("OPENAI_API_BASE", "OPENAI_BASE_URL")
    }
    env.update(
        OPENAI_API_KEY="sk-test",
        PRAISONAI_HOME=str(tmp_path / "home"),
        PRAISONAI_DISABLE_TELEMETRY="true",
        PYTHONPATH=os.pathsep.join(filter(None, [str(PACKAGE_ROOT), env.get("PYTHONPATH")])),
    )
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "LOADED=" in result.stdout.splitlines(), result.stdout


def test_fast_path_is_false_when_manager_module_not_loaded(monkeypatch):
    monkeypatch.delitem(sys.modules, tool_execution._PLUGIN_MANAGER_MODULE, raising=False)
    assert tool_execution._has_registered_plugins() is False


def test_fast_path_delegates_to_loaded_manager_module(monkeypatch):
    fake = types.ModuleType(tool_execution._PLUGIN_MANAGER_MODULE)
    fake.has_registered_plugins = lambda: True
    monkeypatch.setitem(sys.modules, tool_execution._PLUGIN_MANAGER_MODULE, fake)
    assert tool_execution._has_registered_plugins() is True
