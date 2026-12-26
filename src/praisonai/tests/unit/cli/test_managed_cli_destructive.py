"""
Unit tests for managed CLI destructive operations.

Tests the newly added delete commands and update functionality.
"""

import re
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from unittest.mock import Mock, patch, MagicMock
from typer.testing import CliRunner
import typer

from praisonai.cli.commands.managed import (
    app,
    sessions_app,
    agents_app,
    envs_app,
    deployments_app,
    _get_client,
)


@pytest.fixture
def cli_runner():
    """Create a CLI runner for testing."""
    return CliRunner()


@pytest.fixture 
def mock_anthropic_client():
    """Mock Anthropic client."""
    with patch('praisonai.cli.commands.managed._get_client') as mock_get_client:
        mock_client = Mock()
        mock_get_client.return_value = mock_client
        yield mock_client


class TestSessionsDelete:
    """Test sessions delete command."""

    def test_sessions_delete_success_with_yes_flag(self, cli_runner, mock_anthropic_client):
        """Test successful session deletion with --yes flag."""
        mock_anthropic_client.beta.sessions.delete.return_value = None
        
        result = cli_runner.invoke(sessions_app, [
            "delete", "sesn_01test123", "--yes"
        ])
        
        assert result.exit_code == 0
        assert "Session sesn_01test123 deleted successfully" in result.stdout
        mock_anthropic_client.beta.sessions.delete.assert_called_once_with("sesn_01test123")

    def test_sessions_delete_user_confirms(self, cli_runner, mock_anthropic_client):
        """Test session deletion when user confirms."""
        mock_anthropic_client.beta.sessions.delete.return_value = None
        
        result = cli_runner.invoke(sessions_app, [
            "delete", "sesn_01test123"
        ], input="y\n")
        
        assert result.exit_code == 0
        assert "Session sesn_01test123 deleted successfully" in result.stdout
        mock_anthropic_client.beta.sessions.delete.assert_called_once_with("sesn_01test123")

    def test_sessions_delete_user_cancels(self, cli_runner, mock_anthropic_client):
        """Test session deletion when user cancels."""
        result = cli_runner.invoke(sessions_app, [
            "delete", "sesn_01test123"
        ], input="n\n")
        
        assert result.exit_code == 0
        assert "Deletion cancelled" in result.stdout
        mock_anthropic_client.beta.sessions.delete.assert_not_called()

    def test_sessions_delete_api_error(self, cli_runner, mock_anthropic_client):
        """Test session deletion with API error."""
        mock_anthropic_client.beta.sessions.delete.side_effect = Exception("API Error")
        
        result = cli_runner.invoke(sessions_app, [
            "delete", "sesn_01test123", "--yes"
        ])
        
        assert result.exit_code == 1
        assert "Error deleting session: API Error" in result.stdout


class TestAgentsDelete:
    """Test agents delete command."""

    def test_agents_delete_success_with_yes_flag(self, cli_runner, mock_anthropic_client):
        """Test successful agent deletion with --yes flag."""
        mock_anthropic_client.beta.agents.delete.return_value = None
        
        result = cli_runner.invoke(agents_app, [
            "delete", "agent_01test123", "--yes"
        ])
        
        assert result.exit_code == 0
        assert "Agent agent_01test123 deleted successfully" in result.stdout
        mock_anthropic_client.beta.agents.delete.assert_called_once_with("agent_01test123")

    def test_agents_delete_user_confirms(self, cli_runner, mock_anthropic_client):
        """Test agent deletion when user confirms."""
        mock_anthropic_client.beta.agents.delete.return_value = None
        
        result = cli_runner.invoke(agents_app, [
            "delete", "agent_01test123"
        ], input="y\n")
        
        assert result.exit_code == 0
        assert "Agent agent_01test123 deleted successfully" in result.stdout
        mock_anthropic_client.beta.agents.delete.assert_called_once_with("agent_01test123")

    def test_agents_delete_user_cancels(self, cli_runner, mock_anthropic_client):
        """Test agent deletion when user cancels."""
        result = cli_runner.invoke(agents_app, [
            "delete", "agent_01test123"
        ], input="n\n")
        
        assert result.exit_code == 0
        assert "Deletion cancelled" in result.stdout
        mock_anthropic_client.beta.agents.delete.assert_not_called()

    def test_agents_delete_api_error(self, cli_runner, mock_anthropic_client):
        """Test agent deletion with API error."""
        mock_anthropic_client.beta.agents.delete.side_effect = Exception("API Error")
        
        result = cli_runner.invoke(agents_app, [
            "delete", "agent_01test123", "--yes"
        ])
        
        assert result.exit_code == 1
        assert "Error deleting agent: API Error" in result.stdout


class TestEnvsUpdate:
    """Test envs update command."""

    def test_envs_update_packages_success(self, cli_runner, mock_anthropic_client):
        """Test successful environment update with packages."""
        mock_env = Mock()
        mock_env.id = "env_01test123"
        mock_anthropic_client.beta.environments.update.return_value = mock_env
        
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123", "--packages", "numpy,pandas"
        ])
        
        assert result.exit_code == 0
        assert "Updated environment: env_01test123" in result.stdout
        mock_anthropic_client.beta.environments.update.assert_called_once_with(
            "env_01test123",
            packages={"pip": ["numpy", "pandas"]}
        )

    def test_envs_update_networking_success(self, cli_runner, mock_anthropic_client):
        """Test successful environment update with networking."""
        mock_env = Mock()
        mock_env.id = "env_01test123"
        mock_anthropic_client.beta.environments.update.return_value = mock_env
        
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123", "--networking", "limited"
        ])
        
        assert result.exit_code == 0
        assert "Updated environment: env_01test123" in result.stdout
        mock_anthropic_client.beta.environments.update.assert_called_once_with(
            "env_01test123",
            networking={"type": "limited"}
        )

    def test_envs_update_packages_filters_empty_values(self, cli_runner, mock_anthropic_client):
        """Test package parsing removes empty entries."""
        mock_env = Mock()
        mock_env.id = "env_01test123"
        mock_anthropic_client.beta.environments.update.return_value = mock_env

        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123", "--packages", "numpy, ,pandas,,"
        ])

        assert result.exit_code == 0
        mock_anthropic_client.beta.environments.update.assert_called_once_with(
            "env_01test123",
            packages={"pip": ["numpy", "pandas"]}
        )

    def test_envs_update_packages_all_empty_values_error(self, cli_runner, mock_anthropic_client):
        """Test package parsing rejects all-empty package input."""
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123", "--packages", " , , "
        ])

        assert result.exit_code == 1
        assert "--packages must include at least one package name" in result.stdout
        mock_anthropic_client.beta.environments.update.assert_not_called()

    def test_envs_update_both_options(self, cli_runner, mock_anthropic_client):
        """Test environment update with both packages and networking."""
        mock_env = Mock()
        mock_env.id = "env_01test123"
        mock_anthropic_client.beta.environments.update.return_value = mock_env
        
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123",
            "--packages", "requests,beautifulsoup4",
            "--networking", "full"
        ])
        
        assert result.exit_code == 0
        assert "Updated environment: env_01test123" in result.stdout
        mock_anthropic_client.beta.environments.update.assert_called_once_with(
            "env_01test123",
            packages={"pip": ["requests", "beautifulsoup4"]},
            networking={"type": "full"}
        )

    def test_envs_update_invalid_networking(self, cli_runner, mock_anthropic_client):
        """Test environment update with invalid networking option."""
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123", "--networking", "invalid"
        ])
        
        assert result.exit_code == 1
        assert "--networking must be 'full' or 'limited'" in result.stdout
        mock_anthropic_client.beta.environments.update.assert_not_called()

    def test_envs_update_no_options(self, cli_runner, mock_anthropic_client):
        """Test environment update with no options."""
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123"
        ])
        
        assert result.exit_code == 0
        assert "Nothing to update. Pass --packages or --networking" in result.stdout
        mock_anthropic_client.beta.environments.update.assert_not_called()

    def test_envs_update_api_error(self, cli_runner, mock_anthropic_client):
        """Test environment update with API error."""
        mock_anthropic_client.beta.environments.update.side_effect = Exception("API Error")
        
        result = cli_runner.invoke(envs_app, [
            "update", "env_01test123", "--packages", "numpy"
        ])
        
        assert result.exit_code == 1
        assert "Error updating environment: API Error" in result.stdout


class TestEnvsDelete:
    """Test envs delete command."""

    def test_envs_delete_success_with_yes_flag(self, cli_runner, mock_anthropic_client):
        """Test successful environment deletion with --yes flag."""
        mock_anthropic_client.beta.environments.delete.return_value = None
        
        result = cli_runner.invoke(envs_app, [
            "delete", "env_01test123", "--yes"
        ])
        
        assert result.exit_code == 0
        assert "Environment env_01test123 deleted successfully" in result.stdout
        mock_anthropic_client.beta.environments.delete.assert_called_once_with("env_01test123")

    def test_envs_delete_user_confirms(self, cli_runner, mock_anthropic_client):
        """Test environment deletion when user confirms."""
        mock_anthropic_client.beta.environments.delete.return_value = None
        
        result = cli_runner.invoke(envs_app, [
            "delete", "env_01test123"
        ], input="y\n")
        
        assert result.exit_code == 0
        assert "Environment env_01test123 deleted successfully" in result.stdout
        mock_anthropic_client.beta.environments.delete.assert_called_once_with("env_01test123")

    def test_envs_delete_user_cancels(self, cli_runner, mock_anthropic_client):
        """Test environment deletion when user cancels."""
        result = cli_runner.invoke(envs_app, [
            "delete", "env_01test123"
        ], input="n\n")
        
        assert result.exit_code == 0
        assert "Deletion cancelled" in result.stdout
        mock_anthropic_client.beta.environments.delete.assert_not_called()

    def test_envs_delete_api_error(self, cli_runner, mock_anthropic_client):
        """Test environment deletion with API error."""
        mock_anthropic_client.beta.environments.delete.side_effect = Exception("API Error")
        
        result = cli_runner.invoke(envs_app, [
            "delete", "env_01test123", "--yes"
        ])
        
        assert result.exit_code == 1
        assert "Error deleting environment: API Error" in result.stdout


def _deployment(**fields):
    values = dict(
        id="dep_1",
        name="Weekly report",
        status="active",
        paused_reason=None,
        archived_at=None,
        budget=SimpleNamespace(
            type="limit", max_list_cost=SimpleNamespace(amount="2000", currency="USD")
        ),
        schedule=SimpleNamespace(
            expression="0 20 * * 5",
            timezone="America/New_York",
            last_run_at=datetime(2026, 12, 19, 1, 0, tzinfo=timezone.utc),
            upcoming_runs_at=[datetime(2026, 12, 26, 1, 0, tzinfo=timezone.utc)],
        ),
    )
    return SimpleNamespace(**{**values, **fields})


class TestDeploymentsArchive:
    """Test deployments archive command."""

    @pytest.mark.parametrize("args, answer", [(["--yes"], None), ([], "y\n")])
    def test_archive(self, cli_runner, mock_anthropic_client, args, answer):
        mock_anthropic_client.beta.deployments.archive.return_value = _deployment()
        result = cli_runner.invoke(deployments_app, ["archive", "dep_1", *args], input=answer)
        assert result.exit_code == 0
        assert "Deployment dep_1 archived" in result.stdout
        mock_anthropic_client.beta.deployments.archive.assert_called_once_with("dep_1")

    def test_archive_user_cancels(self, cli_runner, mock_anthropic_client):
        result = cli_runner.invoke(deployments_app, ["archive", "dep_1"], input="n\n")
        assert result.exit_code == 0
        assert "This is final" in result.stdout
        assert "Archiving cancelled" in result.stdout
        mock_anthropic_client.beta.deployments.archive.assert_not_called()

    def test_archive_api_error(self, cli_runner, mock_anthropic_client):
        mock_anthropic_client.beta.deployments.archive.side_effect = Exception("API Error")
        result = cli_runner.invoke(deployments_app, ["archive", "dep_1", "--yes"])
        assert result.exit_code == 1
        assert "Error archiving deployment: API Error" in result.stdout


class TestDeployments:
    """Test the other deployments commands."""

    CREATE = [
        "create", "Weekly report", "--prompt", "Write it", "--timezone", "America/New_York",
        "--agent", "agent_1", "--env", "env_1",
    ]

    def test_create(self, cli_runner, mock_anthropic_client):
        create = mock_anthropic_client.with_options.return_value.beta.deployments.create
        create.return_value = _deployment()
        result = cli_runner.invoke(
            deployments_app, [*self.CREATE, "--cron", "0 20 * * 5", "--budget-usd", "20"]
        )
        assert result.exit_code == 0
        assert "dep_1" in result.stdout
        assert "2026-12-25 20:00 EST" in result.stdout
        assert "20.00 USD for each run" in result.stdout
        sent = create.call_args.kwargs
        assert sent["name"] == "Weekly report"
        assert sent["initial_events"][0]["content"][0]["text"] == "Write it"
        assert sent["schedule"] == {
            "type": "cron", "expression": "0 20 * * 5", "timezone": "America/New_York",
        }
        assert sent["agent"] == "agent_1"
        assert sent["environment_id"] == "env_1"
        assert sent["budget"]["max_list_cost"]["amount"] == "2000"

    def test_create_bad_cron_sends_nothing(self, cli_runner, mock_anthropic_client):
        result = cli_runner.invoke(deployments_app, [*self.CREATE, "--cron", "@weekly"])
        assert result.exit_code == 1
        assert "five fields" in result.stdout
        assert mock_anthropic_client.mock_calls == []

    @pytest.mark.parametrize("status, unsure", [(None, True), (500, True), (400, False)])
    def test_create_without_a_clear_answer_warns_about_a_second_schedule(
        self, cli_runner, mock_anthropic_client, status, unsure
    ):
        error = Exception("Request failed")
        if status:
            error.status_code = status
        create = mock_anthropic_client.with_options.return_value.beta.deployments.create
        create.side_effect = error
        result = cli_runner.invoke(deployments_app, [*self.CREATE, "--cron", "0 20 * * 5"])
        assert result.exit_code == 1
        assert "Error creating deployment: Request failed" in result.stdout
        assert ("may exist already" in result.stdout) is unsure
        create.assert_called_once()

    @pytest.mark.parametrize("limit, more", [("1", True), ("2", False)])
    def test_list_says_when_the_page_is_full(self, cli_runner, mock_anthropic_client, limit, more):
        mock_anthropic_client.beta.deployments.list.return_value = SimpleNamespace(
            data=[_deployment()]
        )
        result = cli_runner.invoke(deployments_app, ["list", "--limit", limit])
        assert result.exit_code == 0
        assert ("There may be more" in result.stdout) is more

    def test_get_names_the_error_that_paused_it(self, cli_runner, mock_anthropic_client):
        mock_anthropic_client.beta.deployments.retrieve.return_value = _deployment(
            status="paused",
            paused_reason={"type": "error", "error": {"type": "environment_archived_error"}},
        )
        result = cli_runner.invoke(deployments_app, ["get", "dep_1"])
        assert "Paused   : failed run (environment_archived_error)" in result.stdout

    def test_create_help_says_who_runs_the_schedule(self, cli_runner):
        result = cli_runner.invoke(deployments_app, ["create", "--help"])
        assert result.exit_code == 0
        # Without colour codes and line wrapping.
        text = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.stdout).split())
        assert "Anthropic runs the schedule" in text
        assert "Each run is a new session" in text
        assert "'praisonai schedule' timer is not involved" in text

    def test_list_through_the_managed_command(self, cli_runner, mock_anthropic_client):
        """Also proves that the group is registered on ``praisonai managed``."""
        mock_anthropic_client.beta.deployments.list.return_value = SimpleNamespace(data=[
            _deployment(),
            _deployment(id="dep_2", archived_at=datetime(2026, 12, 20, tzinfo=timezone.utc)),
            _deployment(id="dep_3", schedule=None, budget=None),
        ])
        result = cli_runner.invoke(app, ["deployments", "list", "--include-archived"])
        assert result.exit_code == 0
        mock_anthropic_client.beta.deployments.list.assert_called_once_with(
            limit=10, include_archived=True
        )
        active, archived, unscheduled = result.stdout.splitlines()[2:]
        for shown in ("active", "2026-12-25 20:00 EST", "2026-12-18 20:00 EST",
                      "America/New_York", "20.00 USD"):
            assert shown in active
        assert "archived" in archived
        assert "2026-12-25" not in archived  # no next run
        assert unscheduled.split() == ["dep_3", "active", "-", "-", "-", "-", "Weekly", "report"]

    def test_list_empty(self, cli_runner, mock_anthropic_client):
        mock_anthropic_client.beta.deployments.list.return_value = SimpleNamespace(data=[])
        result = cli_runner.invoke(deployments_app, ["list"])
        assert result.exit_code == 0
        assert "No deployments found" in result.stdout
        mock_anthropic_client.beta.deployments.list.assert_called_once_with(limit=10)

    def test_get_paused(self, cli_runner, mock_anthropic_client):
        mock_anthropic_client.beta.deployments.retrieve.return_value = _deployment(
            status="paused", paused_reason={"type": "manual"}
        )
        result = cli_runner.invoke(deployments_app, ["get", "dep_1"])
        assert result.exit_code == 0
        mock_anthropic_client.beta.deployments.retrieve.assert_called_once_with("dep_1")
        assert "Status   : paused" in result.stdout
        assert "Paused   : manual" in result.stdout
        assert "Next run : -" in result.stdout

    @pytest.mark.parametrize("command", ["pause", "unpause"])
    def test_pause_and_unpause(self, cli_runner, mock_anthropic_client, command):
        method = getattr(mock_anthropic_client.beta.deployments, command)
        method.return_value = _deployment()
        result = cli_runner.invoke(deployments_app, [command, "dep_1"])
        assert result.exit_code == 0
        assert f"Deployment dep_1 {command}d" in result.stdout
        method.assert_called_once_with("dep_1")

    def test_runs_never_claim_completion(self, cli_runner, mock_anthropic_client):
        created = datetime(2026, 12, 19, 1, 0, tzinfo=timezone.utc)
        mock_anthropic_client.beta.deployment_runs.list.return_value = SimpleNamespace(data=[
            SimpleNamespace(
                id="drun_1", deployment_id="dep_1", created_at=created, session_id="sesn_1",
                trigger_context=SimpleNamespace(type="schedule"), error=None,
            ),
            SimpleNamespace(
                id="drun_2", deployment_id="dep_1", created_at=created, session_id=None,
                trigger_context=SimpleNamespace(type="schedule"),
                error=SimpleNamespace(type="agent_archived", message="Gone"),
            ),
        ])
        result = cli_runner.invoke(deployments_app, ["runs", "dep_1"])
        assert result.exit_code == 0
        started, failed = result.stdout.splitlines()[2:]
        assert started.split()[:2] == ["drun_1", "sesn_1"]
        assert started.endswith("session started")
        assert failed.split()[:2] == ["drun_2", "-"]
        assert failed.endswith("agent_archived: Gone")
        assert "completed" not in result.stdout
        mock_anthropic_client.beta.deployment_runs.list.assert_called_once_with(
            deployment_id="dep_1", limit=10
        )
        mock_anthropic_client.beta.deployments.run.assert_not_called()

    def test_get_without_schedule_and_budget(self, cli_runner, mock_anthropic_client):
        mock_anthropic_client.beta.deployments.retrieve.return_value = _deployment(
            schedule=None, budget=None
        )
        result = cli_runner.invoke(deployments_app, ["get", "dep_1"])
        assert result.exit_code == 0
        assert "Cron     : -" in result.stdout
        assert "Budget   : -\n" in result.stdout

    def test_runs_empty(self, cli_runner, mock_anthropic_client):
        mock_anthropic_client.beta.deployment_runs.list.return_value = SimpleNamespace(data=[])
        result = cli_runner.invoke(deployments_app, ["runs", "dep_1"])
        assert result.exit_code == 0
        assert "No runs found" in result.stdout


class TestGetClient:
    """Test the _get_client helper function."""

    @patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test-key'})
    def test_get_client_with_anthropic_api_key(self):
        """Test client creation with ANTHROPIC_API_KEY."""
        import sys
        mock_anthropic = MagicMock()
        mock_client = Mock()
        mock_anthropic.Anthropic.return_value = mock_client
        with patch.dict(sys.modules, {'anthropic': mock_anthropic}):
            from praisonai.cli.commands.managed import _get_client
            client = _get_client()
        mock_anthropic.Anthropic.assert_called_once_with(api_key='test-key')
        assert client == mock_client

    @patch.dict('os.environ', {'CLAUDE_API_KEY': 'test-key-2'}, clear=True)
    def test_get_client_with_claude_api_key(self):
        """Test client creation with CLAUDE_API_KEY."""
        import sys
        mock_anthropic = MagicMock()
        mock_client = Mock()
        mock_anthropic.Anthropic.return_value = mock_client
        with patch.dict(sys.modules, {'anthropic': mock_anthropic}):
            from praisonai.cli.commands.managed import _get_client
            client = _get_client()
        mock_anthropic.Anthropic.assert_called_once_with(api_key='test-key-2')
        assert client == mock_client

    @patch.dict('os.environ', {}, clear=True)
    def test_get_client_no_api_key(self):
        """Test client creation with no API key."""
        import sys
        mock_anthropic = MagicMock()
        with patch.dict(sys.modules, {'anthropic': mock_anthropic}):
            from praisonai.cli.commands.managed import _get_client
            with pytest.raises(typer.Exit) as exc_info:
                _get_client()
        assert exc_info.value.exit_code == 1

    def test_get_client_no_anthropic_package(self):
        """Test client creation when anthropic package is not installed."""
        import sys
        import builtins
        real_import = builtins.__import__
        def fake_import(name, *args, **kwargs):
            if name == 'anthropic':
                raise ImportError("No module named 'anthropic'")
            return real_import(name, *args, **kwargs)
        saved = sys.modules.pop('anthropic', None)
        try:
            with patch('builtins.__import__', side_effect=fake_import):
                from praisonai.cli.commands.managed import _get_client
                with pytest.raises(typer.Exit) as exc_info:
                    _get_client()
            assert exc_info.value.exit_code == 1
        finally:
            if saved is not None:
                sys.modules['anthropic'] = saved
