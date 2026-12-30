"""Four capability functions share their name with the module they live in."""

import importlib
import inspect
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import praisonai.capabilities as capabilities

NAMES = ("ocr", "rerank", "search", "passthrough")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("statement", [
    "from praisonai.capabilities import {name} as f",
    "import praisonai.capabilities as c; c.{name}; f = c.{name}",
    "from praisonai.capabilities.{name} import {name} as f",
    "import praisonai.capabilities.{name}; from praisonai.capabilities import {name} as f",
])
def test_name_is_callable_however_it_is_imported(name, statement):
    """In a new process, because the first import decides what the name means."""
    code = textwrap.dedent(f"""
        {statement.format(name=name)}
        import sys
        sys.modules["praisonai.capabilities.{name}"].{name} = lambda *a, **k: (a, k)
        if type(f).__name__ == "function":  # taken before the function was replaced
            f = sys.modules["praisonai.capabilities.{name}"]
        assert f("x", timeout=1) == (("x",), {{"timeout": 1}})
    """)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}  # this checkout
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("name", NAMES)
def test_module_keeps_its_contents_and_shows_the_signature(name):
    module = importlib.import_module(f"praisonai.capabilities.{name}")
    function = getattr(module, name)
    assert inspect.ismodule(module) and inspect.isfunction(function)
    assert inspect.signature(module) == inspect.signature(function)


def test_no_capability_is_hidden_by_its_module():
    """Fails when a new function gets the name of a module and is not made callable."""
    modules = {path.stem for path in Path(capabilities.__file__).parent.glob("*.py")}
    clashes = modules & set(capabilities._ATTR_TO_MODULE)
    assert clashes == set(NAMES)
    for name in clashes:
        assert callable(importlib.import_module(f"praisonai.capabilities.{name}"))


def test_mcp_tools_get_a_callable_each_time(monkeypatch):
    """The MCP tools read the name again for each call (``praisonai.ocr`` failed from the second on)."""
    adapter = pytest.importorskip("praisonai_mcp.mcp_server.adapters.capabilities")
    for name in NAMES:
        module = importlib.import_module(f"praisonai.capabilities.{name}")
        monkeypatch.setattr(module, name, lambda query: f"found {query}")
        assert [adapter._cap(name)(query=q) for q in "xy"] == ["found x", "found y"]
