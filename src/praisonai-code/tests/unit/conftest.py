"""Shared fixtures for the praisonai-code unit tests."""

import ast
import importlib
import os
import socketserver
import sys
from pathlib import Path

import pytest

# Bind its ``get_sessions_dir`` before a test patches ``praisonaiagents.paths``:
# a first import under that patch would keep the fake for the whole run.
import praisonaiagents.session.store  # noqa: F401

# ``shutdown()`` returns only after ``serve_forever`` finishes its current poll,
# 0.5 seconds by default, and every test with a local stub server waits for it.
socketserver.BaseServer.serve_forever.__defaults__ = (0.01,)

# Every environment variable ConfigResolver folds into its "environment" layer.
# Kept in sync with the resolver by test_config_env_isolation.py, which parses
# the resolver and fails if a new one appears that is not listed here.
CONFIG_ENV_VARS = (
    "MODEL_NAME",
    "OPENAI_MODEL_NAME",
    "PRAISONAI_MODEL",
    "PRAISONAI_PROVIDER",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "PRAISONAI_BASE_URL",
    "PRAISONAI_OUTPUT_FORMAT",
    "PRAISONAI_COLOR",
    "PRAISONAI_VERBOSE",
    "PRAISONAI_QUIET",
    "PRAISONAI_MANAGED_CONFIG_URL",
    "PRAISONAI_MANAGED_CONFIG_DIR",
    "PRAISONAI_MANAGED_CONFIG_TIMEOUT",
    "PRAISONAI_STRICT_CONFIG",
    "PRAISONAI_TELEMETRY",
)

# Read by ``_load_env_user_config`` (not ``_load_env_config``), so the AST guard
# in test_config_env_isolation.py does not police these. They stand in for the
# whole user-config layer: an exported ``PRAISONAI_CONFIG_CONTENT`` (inline blob)
# or ``PRAISONAI_CONFIG`` (explicit path) would suppress file discovery and feed
# the developer's own config into resolution -- the same machine-dependence the
# fixture exists to prevent. Kept in a separate tuple so the two guards stay
# distinct: one polices the environment layer, this covers the user-config layer.
CONFIG_USER_ENV_VARS = (
    "PRAISONAI_CONFIG_CONTENT",
    "PRAISONAI_CONFIG",
)


@pytest.fixture
def isolated_config_env(monkeypatch):
    """Hide the developer's shell from ConfigResolver.

    ``_load_env_config`` folds MODEL_NAME / OPENAI_MODEL_NAME and friends into
    an "environment" layer. Anyone who exports those -- which is the normal way
    to use this tool -- made config tests assert against their own shell:
    ``config.sources`` gained an "environment" entry and the resolved model
    became whatever they had set. The tests passed or failed per machine, and
    on CI (where nothing is exported) the gap was invisible.

    ``_load_env_user_config`` reads PRAISONAI_CONFIG_CONTENT / PRAISONAI_CONFIG,
    which likewise override file discovery with the developer's own config, so
    they are scrubbed too.
    """
    for name in CONFIG_ENV_VARS + CONFIG_USER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Isolated project dir + sessions home under the test sandbox."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praison_home"))
    import praisonaiagents.paths as _paths

    sessions_dir = tmp_path / "sessions"

    def _fake_get_sessions_dir():
        sessions_dir.mkdir(parents=True, exist_ok=True)
        return sessions_dir

    monkeypatch.setattr(_paths, "get_sessions_dir", _fake_get_sessions_dir)
    monkeypatch.setattr(
        "praisonaiagents.session.store.get_sessions_dir", _fake_get_sessions_dir
    )
    return tmp_path


@pytest.fixture
def no_memory_models(monkeypatch):
    """Fail the memory layer's own model calls at once.

    A session turns shared memory on, which asks one model for embeddings and
    another to score each answer. With no provider to reach, those calls fail
    anyway, but only after the client's retries and their back-off.
    """
    def unavailable(*args, **kwargs):
        raise RuntimeError("no model for the memory layer in this test")

    package = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(package, "embedding", unavailable, raising=False)
    try:
        import litellm
    except ImportError:
        return
    monkeypatch.setattr(litellm, "completion", unavailable)


@pytest.fixture(autouse=True)
def _keep_registered_secrets_per_test():
    """Forget the secrets a test registered, or they mask later tests' output.

    The registry is process-wide: a key such as ``test`` would mask that
    word in every log that follows.
    """
    def registry():
        return getattr(sys.modules.get("praisonaiagents.secrets"), "redaction_values", set())

    before = set(registry())
    yield
    registry().intersection_update(before)


@pytest.fixture
def litellm_cut():
    """``litellm_cut(agent, reason)``: a turn of a fake ``agent`` as the LiteLLM route ends a cut one.

    It replies with a notice and records it, where the OpenAI-native route raises.
    """
    from types import SimpleNamespace

    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    def cut(agent, reason):
        turn = chat_mixin._enter_turn(agent, SimpleNamespace(timed_out=reason == "timeout"))
        notice = _active_turn_cancel.get()[2]["notice"] = f"Task interrupted: {reason}"
        chat_mixin._exit_turn(agent, turn)
        return notice

    return cut


@pytest.fixture(autouse=True)
def _keep_user_rules_approval_per_test():
    """Undo ``let_user_rules_approve(False)``, which a server sets for its whole process."""
    from praisonaiagents.permissions import user_rules

    before = user_rules.user_rules_approve()
    yield
    user_rules.let_user_rules_approve(before)
