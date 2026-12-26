"""Unit tests for YAML CLI backend parsing.

Tests the ``_resolve_yaml_cli_backend`` helper directly so the parse/resolve
logic can be validated without constructing a full ``AgentsGenerator`` and
exercising unrelated framework code paths. The ``process: workflow`` tests at
the end run the public entry points with a fake backend.
"""

import pytest

import asyncio
import logging
import yaml
from unittest.mock import MagicMock, patch

from praisonai.agents_generator import _resolve_yaml_cli_backend


def _logger():
    return logging.getLogger("test_yaml_cli_backend")


def _role_details(yaml_text):
    """Extract the first role's details dict from a YAML snippet."""
    config = yaml.safe_load(yaml_text)
    return next(iter(config['roles'].values()))


def test_yaml_cli_backend_string():
    """YAML ``cli_backend: claude-code`` resolves via registry."""
    yaml_content = """
framework: praisonai
topic: coding
roles:
  coder:
    role: Code refactorer
    goal: Refactor Python modules
    backstory: Senior engineer
    cli_backend: claude-code
"""
    details = _role_details(yaml_content)

    with patch('praisonai_code.cli_backends.registry.resolve_cli_backend') as mock_resolve:
        mock_backend = MagicMock()
        mock_resolve.return_value = mock_backend

        resolved = _resolve_yaml_cli_backend(details.get('cli_backend'), _logger())

    assert resolved is mock_backend
    mock_resolve.assert_called_once_with('claude-code')


def test_yaml_cli_backend_dict():
    """YAML ``cli_backend: {id, overrides}`` passes overrides through."""
    yaml_content = """
framework: praisonai
topic: coding
roles:
  coder:
    role: Code refactorer
    goal: Refactor Python modules
    backstory: Senior engineer
    cli_backend:
      id: claude-code
      overrides:
        timeout_ms: 60000
"""
    details = _role_details(yaml_content)

    with patch('praisonai_code.cli_backends.registry.resolve_cli_backend') as mock_resolve:
        mock_backend = MagicMock()
        mock_resolve.return_value = mock_backend

        resolved = _resolve_yaml_cli_backend(details.get('cli_backend'), _logger())

    assert resolved is mock_backend
    mock_resolve.assert_called_once_with('claude-code', overrides={'timeout_ms': 60000})


def test_yaml_cli_backend_dict_missing_id():
    """Dict without ``id`` key yields ``None`` and logs a warning (no raise)."""
    details = _role_details("""
framework: praisonai
topic: coding
roles:
  coder:
    role: r
    goal: g
    backstory: b
    cli_backend:
      overrides:
        timeout_ms: 60000
""")
    logger = MagicMock()
    resolved = _resolve_yaml_cli_backend(details.get('cli_backend'), logger)
    assert resolved is None
    assert logger.warning.called


def test_yaml_no_cli_backend():
    """Missing ``cli_backend`` field yields ``None`` with no warning."""
    details = _role_details("""
framework: praisonai
topic: coding
roles:
  coder:
    role: r
    goal: g
    backstory: b
""")
    logger = MagicMock()
    resolved = _resolve_yaml_cli_backend(details.get('cli_backend'), logger)
    assert resolved is None
    logger.warning.assert_not_called()


def test_yaml_cli_backend_import_error():
    """When registry resolver raises ImportError, return ``None`` and warn."""
    logger = MagicMock()
    with patch(
        'praisonai_code.cli_backends.registry.resolve_cli_backend',
        side_effect=ImportError("CLI backends not available"),
    ):
        resolved = _resolve_yaml_cli_backend('claude-code', logger)
    assert resolved is None
    assert logger.warning.called


def test_yaml_cli_backend_unknown_id():
    """Unknown backend id yields ``None`` after the registry raises ValueError."""
    logger = MagicMock()
    resolved = _resolve_yaml_cli_backend('does-not-exist', logger)
    assert resolved is None
    assert logger.warning.called


def test_yaml_cli_backend_invalid_type():
    """Non-str/dict value (e.g. int) yields ``None`` and logs a warning."""
    logger = MagicMock()
    resolved = _resolve_yaml_cli_backend(123, logger)
    assert resolved is None
    assert logger.warning.called


def test_yaml_cli_backend_registered_claude_code_resolves():
    """End-to-end: the shipped ``claude-code`` id really resolves without mocking."""
    resolved = _resolve_yaml_cli_backend('claude-code', _logger())
    assert resolved is not None
    assert hasattr(resolved, 'execute')
    assert hasattr(resolved, 'stream')


# --- ``process: workflow`` files -------------------------------------------

ROLES_WORKFLOW = """
process: workflow
topic: coding
roles:
  coder:
    role: Code refactorer
    goal: Refactor Python modules
    backstory: Senior engineer
    cli_backend: claude-code
    tasks:
      refactor:
        description: Refactor main.py
"""

AGENTS_WORKFLOW = """
process: workflow
name: coding
agents:
  coder:
    role: Code refactorer
    goal: Refactor Python modules
    instructions: Senior engineer
    cli_backend:
      id: claude-code
      overrides:
        timeout_ms: 60000
steps:
  - agent: coder
    action: Refactor main.py
"""


class _FakeBackend:
    """Records its prompts and answers without starting a CLI."""

    def __init__(self):
        self.prompts = []

    async def execute(self, prompt, **kwargs):
        from praisonaiagents.cli_backend import CliBackendResult
        self.prompts.append(prompt)
        return CliBackendResult(content="from-backend")

    async def stream(self, prompt, **kwargs):  # pragma: no cover - protocol completeness
        yield None


@pytest.fixture
def workflow_env(monkeypatch, tmp_path):
    """Keep workflow runs off the developer's machine and model settings."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "praisonai._entrypoint._build_config_list", lambda: [{"model": "gpt-4o-mini"}]
    )


@pytest.fixture
def fake_backend(workflow_env, monkeypatch):
    """Resolve every ``cli_backend`` value to one fake; ``configs`` lists them."""
    backend = _FakeBackend()
    backend.configs = []

    def resolve(config, logger):
        backend.configs.append(config)
        return backend

    monkeypatch.setattr("praisonai.agents_generator._resolve_yaml_cli_backend", resolve)
    return backend


def _build_agents(yaml_text):
    from praisonai.agents_generator import AgentsGenerator
    return AgentsGenerator(
        agent_file=None, framework="praisonai", config_list=[], agent_yaml=yaml_text
    ).build_agents()


@pytest.mark.parametrize("use_async", [False, True], ids=["run", "arun"])
@pytest.mark.parametrize("yaml_text, config", [
    (ROLES_WORKFLOW, "claude-code"),
    (AGENTS_WORKFLOW, {"id": "claude-code", "overrides": {"timeout_ms": 60000}}),
], ids=["roles", "agents"])
def test_workflow_cli_backend_answers_the_step(yaml_text, config, use_async, fake_backend):
    """A workflow step of an agent with ``cli_backend`` runs on that backend."""
    from praisonai import _entrypoint

    call = dict(framework="praisonai", agent_yaml=yaml_text)
    if use_async:
        result = asyncio.run(_entrypoint.arun("agents.yaml", **call))
    else:
        result = _entrypoint.run("agents.yaml", **call)

    assert result == "from-backend"
    assert fake_backend.configs == [config]
    assert len(fake_backend.prompts) == 1
    assert "Refactor main.py" in fake_backend.prompts[0]


def test_workflow_cli_backend_only_on_the_agent_that_names_it(fake_backend):
    agents = _build_agents("""
process: workflow
name: coding
agents:
  coder: {role: Coder, goal: Write, instructions: Write code., cli_backend: claude-code}
  reviewer: {role: Reviewer, goal: Review, instructions: Review code.}
steps:
  - {agent: coder, action: Write it}
  - {agent: reviewer, action: Review it}
""")
    backends = {agent.role: agent._cli_backend for agent in agents}
    assert backends == {"Coder": fake_backend, "Reviewer": None}


def test_workflow_unknown_cli_backend_raises(workflow_env):
    """An id that does not resolve stops the build; no fallback to the model."""
    yaml_text = ROLES_WORKFLOW.replace("claude-code", "does-not-exist")
    with pytest.raises(ValueError, match="'coder' requests cli_backend='does-not-exist'"):
        _build_agents(yaml_text)


@pytest.mark.parametrize("value", ['""', "{}"])
def test_workflow_empty_cli_backend_raises(value, workflow_env):
    """An empty value is an error, as in a sequential file, not the model."""
    yaml_text = ROLES_WORKFLOW.replace("cli_backend: claude-code", f"cli_backend: {value}")
    with pytest.raises(ValueError, match="'coder' requests cli_backend"):
        _build_agents(yaml_text)


@pytest.mark.timeout(60)
def test_workflow_parallel_branches_after_a_step_share_the_backend(workflow_env):
    """Branches of one agent wait for each other on different event loops."""
    from praisonai import _entrypoint

    backend = _FakeBackend()
    answer = backend.execute

    async def slow(prompt, **kwargs):
        await asyncio.sleep(0.1)
        return await answer(prompt, **kwargs)

    backend.execute = slow
    yaml_text = AGENTS_WORKFLOW + """  - parallel:
      - {agent: coder, action: Branch one}
      - {agent: coder, action: Branch two}
      - {agent: coder, action: Branch three}
"""
    with patch("praisonai.agents_generator._resolve_yaml_cli_backend", return_value=backend):
        result = _entrypoint.run("agents.yaml", framework="praisonai", agent_yaml=yaml_text)

    assert result.count("from-backend") == 3
    assert len(backend.prompts) == 4


def test_workflow_cli_backend_on_specialised_agent_raises(fake_backend):
    yaml_text = AGENTS_WORKFLOW.replace("  coder:\n", "  coder:\n    agent: ImageAgent\n")
    with pytest.raises(ValueError, match="'coder' sets both cli_backend and agent: ImageAgent"):
        _build_agents(yaml_text)


@pytest.mark.parametrize("field", ["tools_run_on", "run_on"])
def test_workflow_cli_backend_with_sandboxed_tools_raises(field, fake_backend):
    """The CLI would run on the host although the file asks for a sandbox."""
    with pytest.raises(ValueError, match="coder.*cannot be combined with tools_run_on"):
        _build_agents(f"{field}: docker\n{AGENTS_WORKFLOW}")


def test_workflow_cli_backend_on_unused_role_raises(fake_backend):
    """With ``agents`` present the parser ignores ``roles``, so say so."""
    yaml_text = AGENTS_WORKFLOW + """
roles:
  extra: {role: Extra, goal: g, backstory: b, cli_backend: claude-code}
"""
    with pytest.raises(ValueError, match="'extra' requests cli_backend.*does not define it"):
        _build_agents(yaml_text)


@pytest.mark.parametrize("option, message", [
    ({"session": "earlier"}, "--resume"),
    ({"output": "stream-json"}, "stream-json"),
], ids=["resume", "stream-json"])
def test_workflow_cli_backend_keeps_session_and_stream_refusals(option, message, fake_backend):
    from praisonai import _entrypoint

    with pytest.raises(ValueError, match=f"{message}.*not supported for workflow YAMLs"):
        _entrypoint.run(
            "agents.yaml", framework="praisonai", agent_yaml=ROLES_WORKFLOW, **option
        )
    assert fake_backend.configs == []
