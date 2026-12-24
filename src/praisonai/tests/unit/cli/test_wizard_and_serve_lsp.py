"""``praisonai wizard`` and ``praisonai serve lsp`` must reach their handlers.

Both imported a handler name that does not exist: ``wizard`` ended in an
ImportError traceback and ``serve lsp`` always exited 4.
"""

import io
import os
import subprocess
import sys

import pytest
import yaml

pytest.importorskip("typer.testing")

from praisonai.__main__ import main


def _run(monkeypatch, *argv):
    # The legacy parser skips subcommands while this is set.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
    with pytest.raises(SystemExit) as exc:
        main()
    return exc.value.code or 0


def test_wizard_creates_a_project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # Provider 4 (Ollama) asks for no API key; the empty lines accept defaults.
    monkeypatch.setattr(sys, "stdin", io.StringIO("demo\n4\n\n\n\n\n\n"))

    assert _run(monkeypatch, "wizard") == 0

    created = {path.name for path in (tmp_path / "demo").iterdir()}
    assert {"agents.yaml", "main.py", "README.md", ".gitignore"} <= created
    if os.name == "posix":
        assert (tmp_path / "demo" / ".env").stat().st_mode & 0o077 == 0


def test_wizard_files_are_valid_whatever_is_typed(monkeypatch, tmp_path):
    role = 'A helper 🐍: for "Python" programmers'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"demo\n4\n\nKim's agent\n{role}\n\n\n"))

    assert _run(monkeypatch, "wizard") == 0

    agent = yaml.safe_load((tmp_path / "demo" / "agents.yaml").read_text(encoding="utf-8"))["agents"][0]
    # The prefix is what sends the request to the local server.
    assert (agent["name"], agent["role"], agent["llm"]) == ("Kim's agent", role, "ollama/llama3.2")
    main_py = (tmp_path / "demo" / "main.py").read_text(encoding="utf-8")
    compile(main_py, "main.py", "exec")
    assert repr(role) in main_py
    # Models with a provider prefix need LiteLLM, which the plain package leaves out.
    assert "praisonaiagents[llm]" in (tmp_path / "demo" / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("provider, key, typed, expected", [
    ("1", "sk-typed\n", "gpt-6-luna", "gpt-6-luna"),
    ("2", "sk-typed\n", "claude-opus-5-6", "anthropic/claude-opus-5-6"),
    ("3", "sk-typed\n", "gemini-3.8-flash", "gemini/gemini-3.8-flash"),
    ("4", "", "qwen3:8b", "ollama/qwen3:8b"),
    ("4", "", "ollama_chat/qwen3:8b", "ollama_chat/qwen3:8b"),
])
def test_wizard_sends_a_typed_model_to_the_chosen_provider(monkeypatch, tmp_path, provider, key, typed, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"demo\n{provider}\n{key}{typed}\n\n\n\n\n"))

    assert _run(monkeypatch, "wizard") == 0

    agent = yaml.safe_load((tmp_path / "demo" / "agents.yaml").read_text(encoding="utf-8"))["agents"][0]
    assert agent["llm"] == expected
    assert f"model={expected!r}" in (tmp_path / "demo" / "main.py").read_text(encoding="utf-8")


def test_generated_main_uses_the_typed_key(monkeypatch, tmp_path):
    from praisonai_code.cli.features.wizard import OnboardingWizard

    wizard = OnboardingWizard()
    wizard.config = {
        "provider": "openai", "api_key": "sk-typed", "model": "gpt-6-luna",
        "agent_name": "assistant", "agent_role": "A helper",
    }
    project = tmp_path / "demo"
    project.mkdir()
    wizard._create_env_file(str(project))
    wizard._create_main_py(str(project))
    # Stands in for the SDK, which may read the key as soon as it is imported.
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "praisonaiagents.py").write_text(
        "import os\nprint('key:', os.getenv('OPENAI_API_KEY'))\nAgent = dict\n"
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(stub))

    # Started from another folder: the .env beside main.py is the one that counts.
    result = subprocess.run(
        [sys.executable, str(project / "main.py")],
        input="quit\n", capture_output=True, text=True, cwd=tmp_path, timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "key: sk-typed" in result.stdout


def test_wizard_leaves_an_existing_project_alone(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "main.py").write_text("mine")
    monkeypatch.setattr(sys, "stdin", io.StringIO("demo\n4\n\n\n\n\n\n"))

    assert _run(monkeypatch, "wizard") == 1
    assert [path.name for path in (tmp_path / "demo").iterdir()] == ["main.py"]
    assert (tmp_path / "demo" / "main.py").read_text() == "mine"


def test_wizard_reports_failure(monkeypatch):
    from praisonai_code.cli.features.wizard import OnboardingWizard

    monkeypatch.setattr(OnboardingWizard, "run", lambda self: False)
    assert _run(monkeypatch, "wizard") == 1


@pytest.mark.parametrize("argv, language", [
    (["serve", "lsp"], None),
    (["serve", "lsp", "--language", "go"], "go"),
    (["lsp", "start", "--language", "go"], "go"),
])
@pytest.mark.parametrize("code", [0, 1])
def test_lsp_start_is_reached(monkeypatch, argv, language, code):
    from praisonai_code.cli.features import lsp_cli

    seen = []

    def start(args):
        seen.append(args)
        return code

    monkeypatch.setattr(lsp_cli.LSPHandler, "handle_start", staticmethod(start))

    assert _run(monkeypatch, *argv) == code
    assert [(a.workspace, a.language, a.json) for a in seen] == [(".", language, False)]


@pytest.mark.parametrize("argv, language", [
    (["serve", "lsp", "--language", "go"], "go"),
    (["serve", "lsp"], "python"),
])
def test_lsp_starts_the_requested_language(monkeypatch, tmp_path, capsys, argv, language):
    """The process stays alive but never initializes, so the command must fail."""
    import praisonaiagents.lsp

    started = []

    class Client:
        is_running = True
        last_error = "no answer to initialize"

        def __init__(self, language, root_uri):
            started.append(language)

        async def start(self):
            return False

        async def stop(self):
            pass

    (tmp_path / "main.py").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(praisonaiagents.lsp, "LSPClient", Client)

    assert _run(monkeypatch, *argv) == 1
    assert started == [language]
    assert "no answer to initialize" in capsys.readouterr().out
