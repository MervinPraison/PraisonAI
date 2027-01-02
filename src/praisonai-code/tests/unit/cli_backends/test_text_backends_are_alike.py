"""Codex, Gemini and Grok run a turn with one base class; only what truly differs is their own."""
import asyncio
import json
import os
import sys

import pytest

from praisonai_code.cli_backends.atomcode import AtomCodeBackend
from praisonai_code.cli_backends.claude import ClaudeCodeBackend
from praisonai_code.cli_backends.codex import CodexBackend
from praisonai_code.cli_backends.gemini import GeminiBackend
from praisonai_code.cli_backends.grok import GrokBackend
from praisonai_code.cli_backends.registry import resolve_cli_backend

BACKENDS = [(CodexBackend, "Codex CLI"), (GeminiBackend, "Gemini CLI"), (GrokBackend, "Grok CLI")]
REPORT = "import json, os; print(json.dumps([os.getcwd(), os.environ.get('GONE'), os.environ.get('ADDED')]))"


def _run(cls, code, **kwargs):
    backend = cls()
    cmd = [sys.executable, "-c", code]
    backend._build_command = lambda *a, **k: cmd
    backend.config.clear_env = ["GONE"]
    backend.config.env = {"ADDED": "yes"}
    return cmd, asyncio.run(backend.execute("hi", **kwargs))


@pytest.mark.parametrize("cls", [cls for cls, _ in BACKENDS])
def test_one_base_class_runs_the_turn(cls):
    from praisonai_code.cli_backends._text_cli import TextCliBackend

    for method in ("capabilities", "execute", "stream", "_execute_subprocess", "_get_env"):
        assert getattr(cls, method) is getattr(TextCliBackend, method), method


@pytest.mark.parametrize("cls,name", BACKENDS)
def test_folder_environment_and_result(cls, name, tmp_path, monkeypatch):
    monkeypatch.setenv("GONE", "secret")
    cmd, result = _run(cls, REPORT, cwd=str(tmp_path))
    folder, gone, added = json.loads(result.content)
    # Only Gemini starts in the folder: the others get it as an option of the command.
    expected = str(tmp_path) if cls is GeminiBackend else os.getcwd()
    assert os.path.realpath(folder) == os.path.realpath(expected)
    assert (gone, added) == (None, "yes")
    assert (result.error, result.session_id, result.metadata) == (None, None, {"command": cmd})


@pytest.mark.parametrize("cls,name", BACKENDS)
def test_failure_texts(cls, name):
    cmd, result = _run(cls, "import sys; sys.exit('no login')")
    assert result.error == f"{name} failed: no login"
    assert result.metadata == {"command": cmd, "return_code": 1}


@pytest.mark.parametrize("cls,name", BACKENDS)
def test_timeout_and_stream(cls, name):
    backend = cls()
    backend._build_command = lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(60)"]
    backend.config.timeout_ms = 1

    async def deltas():
        return [(d.type, d.content) async for d in backend.stream("hi")]

    assert asyncio.run(deltas()) == [("error", f"{name} failed: {name} timed out after 1ms")]


@pytest.mark.parametrize("cls,name", BACKENDS)
def test_config_is_a_copy(cls, name):
    first, second = cls(), cls()
    first.config.args.append("--x")
    assert "--x" not in second.config.args


@pytest.mark.parametrize("cls,images", [(CodexBackend, True), (GeminiBackend, False), (GrokBackend, True)])
def test_capabilities(cls, images):
    backend = cls()
    assert backend.capabilities().multi_modal is images
    for mode, persists in (("none", False), ("always", True)):
        backend.config.session_mode = mode
        assert backend.capabilities().session_persistence is persists


@pytest.mark.parametrize("cls", [AtomCodeBackend, ClaudeCodeBackend, CodexBackend, GeminiBackend, GrokBackend])
def test_every_backend_cleans_the_environment_alike(cls, monkeypatch):
    monkeypatch.setenv("GONE", "parent")
    monkeypatch.setenv("BOTH", "parent")
    backend = cls()
    backend.config.clear_env = ["GONE", "BOTH", "ABSENT"]
    backend.config.env = {"BOTH": "child"}
    expected = {key: value for key, value in os.environ.items() if key != "GONE"}
    expected["BOTH"] = "child"
    assert backend._get_env() == expected


def test_atomcode_clears_a_variable_named_by_a_string(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    backend = resolve_cli_backend("atomcode", overrides={"clear_env": "OPENAI_API_KEY"})
    assert "OPENAI_API_KEY" not in backend._get_env()
