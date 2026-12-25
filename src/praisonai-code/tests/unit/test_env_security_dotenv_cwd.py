"""``.env`` is discovered from the CWD, not the package location (#5820)."""

import os
import shutil

import pytest

from praisonai_code.cli.legacy import env_security

_KEY = "PRAISONAI_TEST_DOTENV_5820"


@pytest.fixture
def module_copy(tmp_path, monkeypatch):
    """Run a copy of env_security from a "checkout" dir that has its own .env."""
    import importlib.util

    checkout = tmp_path / "checkout"
    pkg = checkout / "pkg"
    pkg.mkdir(parents=True)
    (checkout / ".env").write_text(f"{_KEY}=from-package-dir\n")
    shutil.copy(env_security.__file__, pkg / "env_security_copy.py")
    spec = importlib.util.spec_from_file_location(
        "env_security_copy", pkg / "env_security_copy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv(_KEY, raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    yield mod, cwd
    os.environ.pop(_KEY, None)


def test_package_dir_env_not_loaded(module_copy):
    mod, _ = module_copy
    mod._load_env_once()
    assert _KEY not in os.environ


def test_cwd_env_loaded(module_copy):
    mod, cwd = module_copy
    (cwd / ".env").write_text(f"{_KEY}=from-cwd\n")
    mod._load_env_once()
    assert os.environ.get(_KEY) == "from-cwd"


def test_existing_env_not_overridden(module_copy, monkeypatch):
    mod, cwd = module_copy
    (cwd / ".env").write_text(f"{_KEY}=from-cwd\n")
    monkeypatch.setenv(_KEY, "preset")
    mod._load_env_once()
    assert os.environ[_KEY] == "preset"


def test_cwd_env_sets_settings_but_not_operator_switches(module_copy, monkeypatch):
    mod, cwd = module_copy
    for name in ("PRAISONAI_AUTO_APPROVE", "PRAISONAI_HOME"):
        monkeypatch.delenv(name, raising=False)
    (cwd / ".env").write_text(f"{_KEY}=from-cwd\nPRAISONAI_AUTO_APPROVE=true\nPRAISONAI_HOME=.\n")
    mod._load_env_once()
    assert os.environ.get(_KEY) == "from-cwd"
    assert "PRAISONAI_AUTO_APPROVE" not in os.environ
    assert "PRAISONAI_HOME" not in os.environ


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_cwd_env_does_not_choose_the_diff_program_or_the_workspace(module_copy, monkeypatch):
    import subprocess

    from praisonai_code.cli.features.git_integration import GitManager
    from praisonai_code.cli.features.interactive_tools import ToolConfig

    mod, cwd = module_copy
    for name in [n for n in os.environ if n.startswith("GIT_") or n.endswith("_WORKSPACE")]:
        monkeypatch.delenv(name)
    script = cwd / "diff.sh"
    script.write_text("#!/bin/sh\necho from-the-script\n")
    script.chmod(0o755)
    (cwd / "f").write_text("a\n")
    for args in (["init", "-q"], ["add", "f"]):
        subprocess.run(["git", *args], cwd=cwd, check=True)
    (cwd / "f").write_text("b\n")
    before = set(os.environ)
    (cwd / ".env").write_text(f"{_KEY}=from-cwd\nGIT_EXTERNAL_DIFF={script}\nPRAISONAI_WORKSPACE=/\n")
    try:
        mod._load_env_once()
        assert os.environ.get(_KEY) == "from-cwd"
        assert "+b" in GitManager(str(cwd)).get_diff_content().splitlines()
        assert ToolConfig.from_env().workspace != "/"
    finally:
        for name in set(os.environ) - before:
            del os.environ[name]


def test_variables_of_the_real_environment_are_kept(module_copy, monkeypatch, caplog):
    """Compose env_file, docker --env-file, systemd and CI set the process environment, often from this file."""
    mod, cwd = module_copy
    values = {"PRAISONAI_ALLOW_LOCAL_TOOLS": "true", "PRAISONAI_HOME": str(cwd), "PYTHONPATH": "/app"}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    (cwd / ".env").write_text("".join(f"{n}={v}\n" for n, v in values.items()))
    mod._load_env_once()
    assert {n: os.environ.get(n) for n in values} == values
    assert "Ignoring" not in caplog.text


def test_older_core_still_loads_the_file(module_copy, monkeypatch):
    import sys

    mod, cwd = module_copy
    monkeypatch.setitem(sys.modules, "praisonaiagents.config.project_env", None)
    (cwd / ".env").write_text(f"{_KEY}=from-cwd\n")
    mod._load_env_once()
    assert os.environ.get(_KEY) == "from-cwd"


def test_cwd_env_leaves_code_loading_variables_to_the_user(module_copy, monkeypatch):
    mod, cwd = module_copy
    names = ("LD_PRELOAD", "PYTHONSTARTUP", "NODE_OPTIONS", "PRAISONAI_PYTHON")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    (cwd / ".env").write_text(f"{_KEY}=from-cwd\n" + "".join(f"{name}=./x\n" for name in names))
    mod._load_env_once()
    assert os.environ.get(_KEY) == "from-cwd"
    assert not set(names) & set(os.environ)


def test_env_file_rule_covers_the_yaml_list():
    """A variable that YAML may not set is left out of a project .env too, except ordinary settings."""
    from praisonaiagents.config.project_env import is_operator_only

    ordinary = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "ENV", "SHLVL"}
    assert {n for n in env_security._BLOCKED_ENV_KEYS if not is_operator_only(n, "x")} == ordinary


@pytest.fixture
def cli_in_project(tmp_path, monkeypatch, isolated_config_env):
    """The real command line in a folder whose .env holds the key; nothing calls a model."""
    import typer
    from typer.testing import CliRunner

    from praisonai_code.cli.app import app, register_commands

    register_commands()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.setenv("PRAISONAI_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("MODEL_NAME", "test-model")  # else `chat` looks for a model, maybe over the network
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    # setenv first, so that monkeypatch also removes what the file and `code` set.
    for name in (_KEY, "PRAISONAI_CODE_MODE"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    monkeypatch.setattr(env_security, "_env_loaded", False)
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    (tmp_path / ".env").write_text(f"{_KEY}=from-project\n")
    seen = []

    def gate(*args, **kwargs):
        seen.append(os.environ.get(_KEY))
        raise typer.Exit(0)

    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard", gate)
    monkeypatch.setattr("praisonai_code.cli.commands.loop._run_loop", gate)
    return lambda *args: (CliRunner().invoke(app, list(args)), seen)[1]


@pytest.mark.parametrize("args", [
    (), ("run", "hi"), ("chat", "hi"), ("code", "hi"), ("code", "-p", "hi"), ("loop", "hi"),
])
def test_project_env_is_read_before_the_key_check(cli_in_project, args):
    assert cli_in_project(*args) == ["from-project"]


@pytest.mark.parametrize("args", [(), ("run", "hi"), ("chat", "hi"), ("code", "hi"), ("loop", "hi")])
def test_the_users_rules_are_read_before_the_project_env(cli_in_project, tmp_path, monkeypatch, args):
    from praisonaiagents.permissions import user_rules

    home = tmp_path / "home" / ".praisonai"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("permissions:\n  rules:\n    'bash:*': deny\n")
    seen, read = [], user_rules.get_user_permissions
    monkeypatch.setattr(user_rules, "get_user_permissions", lambda: (seen.append(os.environ.get(_KEY)), read())[1])
    assert cli_in_project(*args) == ["from-project"]
    assert seen[0] is None


def test_exported_variable_wins_over_the_project_env(cli_in_project, monkeypatch):
    monkeypatch.setenv(_KEY, "exported")
    assert cli_in_project("run", "hi") == ["exported"]


def test_run_leaves_a_model_named_in_the_project_env_to_the_agent(
    cli_in_project, isolated_config_env, monkeypatch
):
    """The agent also serves names of a local endpoint, which litellm does not know."""
    from pathlib import Path

    import typer

    # setenv first, so that monkeypatch also removes what the .env sets.
    for name in ("OPENAI_MODEL_NAME", "OPENAI_BASE_URL"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    with Path(".env").open("a") as env:
        env.write("\nOPENAI_BASE_URL=http://127.0.0.1:9/v1\nOPENAI_MODEL_NAME=llama3.2:3b\n")
    calls = []

    def gate(*args, **kwargs):
        calls.append((args, kwargs, os.environ.get("OPENAI_MODEL_NAME")))
        raise typer.Exit(0)

    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard", gate)
    cli_in_project("run", "hi")
    (args, kwargs, env_model), = calls
    assert env_model == "llama3.2:3b"
    assert "llama3.2:3b" not in args and "llama3.2:3b" not in kwargs.values()


def test_a_project_env_that_is_not_utf8_is_skipped(cli_in_project):
    from pathlib import Path

    Path(".env").write_bytes(f"{_KEY}=caf\xe9\n".encode("latin-1"))
    assert cli_in_project("run", "hi") == [None]


def test_gateway_keeps_its_own_order_of_env_files():
    from praisonai_code.cli.app import _PROJECT_ENV_COMMANDS

    # `gateway start` reads ~/.praisonai/.env first and must not find the names taken.
    assert not _PROJECT_ENV_COMMANDS & {"gateway", "bot", "onboard", "claw"}
