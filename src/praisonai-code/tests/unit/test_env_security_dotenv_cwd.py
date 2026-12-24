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
