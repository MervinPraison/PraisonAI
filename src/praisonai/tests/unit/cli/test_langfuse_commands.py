"""
Unit tests for Langfuse CLI commands (traces, sessions, show).

Tests verify:
1. Langfuse API client fetches traces correctly
2. CLI traces command displays traces in table format
3. CLI sessions command displays sessions
4. CLI show command displays trace details
5. Commands handle API errors gracefully
6. Commands respect configuration from ~/.praisonai/langfuse.env
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer
import yaml
from typer.testing import CliRunner

# Import the langfuse CLI app
from praisonai.cli.commands.langfuse import app
from praisonai.cli.langfuse_client import LangfuseAPIError

runner = CliRunner()


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def mock_langfuse_env(tmp_path):
    """Create a mock langfuse.env file for testing."""
    env_file = tmp_path / "langfuse.env"
    env_content = """# Langfuse Configuration
LANGFUSE_PUBLIC_KEY=pk-test-12345
LANGFUSE_SECRET_KEY=sk-test-67890
LANGFUSE_HOST=http://localhost:3000
"""
    env_file.write_text(env_content)
    return env_file


@pytest.fixture
def sample_traces():
    """Return sample trace data from Langfuse API."""
    return {
        "data": [
            {
                "id": "trace-001",
                "name": "TestAgent",
                "timestamp": (datetime.now() - timedelta(minutes=5)).isoformat(),
                "sessionId": "session-abc",
                "userId": "user-123",
                "metadata": {"test": True},
                "observations": [],
                "scores": []
            },
            {
                "id": "trace-002",
                "name": "TestAgent",
                "timestamp": (datetime.now() - timedelta(minutes=10)).isoformat(),
                "sessionId": "session-abc",
                "userId": "user-123",
                "metadata": {},
                "observations": []
            },
            {
                "id": "trace-003",
                "name": "AnotherAgent",
                "timestamp": (datetime.now() - timedelta(hours=1)).isoformat(),
                "sessionId": "session-def",
                "userId": "user-456",
                "metadata": {},
                "observations": []
            }
        ],
        "meta": {"page": 1, "limit": 20, "totalCount": 3}
    }


@pytest.fixture
def sample_sessions():
    """Return sample session data from Langfuse API."""
    return {
        "data": [
            {
                "id": "session-abc",
                "createdAt": (datetime.now() - timedelta(hours=2)).isoformat(),
                "traceCount": 2,
                "traces": [{"id": "trace-001"}, {"id": "trace-002"}]
            },
            {
                "id": "session-def",
                "createdAt": (datetime.now() - timedelta(days=1)).isoformat(),
                "traceCount": 1,
                "traces": [{"id": "trace-003"}]
            }
        ],
        "meta": {"page": 1, "limit": 20, "totalCount": 2}
    }


@pytest.fixture
def sample_trace_detail():
    """Return detailed trace data."""
    return {
        "id": "trace-001",
        "name": "TestAgent",
        "timestamp": (datetime.now() - timedelta(minutes=5)).isoformat(),
        "sessionId": "session-abc",
        "userId": "user-123",
        "metadata": {"test": True, "cli": True},
        "input": {"prompt": "Say hello"},
        "output": {"response": "Hello! How can I help you today?"},
        "observations": [
            {
                "id": "obs-1",
                "type": "span",
                "name": "llm-call",
                "startTime": (datetime.now() - timedelta(minutes=5, seconds=2)).isoformat(),
                "endTime": (datetime.now() - timedelta(minutes=5)).isoformat(),
                "level": "DEFAULT",
                "statusMessage": None
            }
        ],
        "scores": []
    }


# -----------------------------------------------------------------------------
# Langfuse API Client Tests
# -----------------------------------------------------------------------------

class TestLangfuseAPIClient:
    """Tests for the Langfuse API client module."""
    
    @patch("praisonai.cli.langfuse_client.requests.Session.get")
    def test_fetch_traces_success(self, mock_get, sample_traces):
        """Test successful trace fetching."""
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: sample_traces,
            raise_for_status=lambda: None
        )
        
        # Import the client module (to be created)
        from praisonai.cli.langfuse_client import LangfuseClient
        
        client = LangfuseClient(
            public_key="pk-test",
            secret_key="sk-test",
            host="http://localhost:3000"
        )
        
        traces = client.get_traces(limit=10)
        
        assert len(traces) == 3
        assert traces[0]["id"] == "trace-001"
        mock_get.assert_called_once()
    
    @patch("praisonai.cli.langfuse_client.requests.Session.get")
    def test_fetch_traces_with_session_filter(self, mock_get, sample_traces):
        """Test fetching traces filtered by session ID."""
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: sample_traces,
            raise_for_status=lambda: None
        )
        
        from praisonai.cli.langfuse_client import LangfuseClient
        
        client = LangfuseClient(
            public_key="pk-test",
            secret_key="sk-test",
            host="http://localhost:3000"
        )
        
        traces = client.get_traces(session_id="session-abc")
        
        # Verify session filter was passed
        call_args = mock_get.call_args
        assert "sessionId" in str(call_args)
    
    @patch("praisonai.cli.langfuse_client.requests.Session.get")
    def test_fetch_sessions_success(self, mock_get, sample_sessions):
        """Test successful session fetching."""
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: sample_sessions,
            raise_for_status=lambda: None
        )
        
        from praisonai.cli.langfuse_client import LangfuseClient
        
        client = LangfuseClient(
            public_key="pk-test",
            secret_key="sk-test",
            host="http://localhost:3000"
        )
        
        sessions = client.get_sessions()
        
        assert len(sessions) == 2
        assert sessions[0]["id"] == "session-abc"
    
    @patch("praisonai.cli.langfuse_client.requests.Session.get")
    def test_fetch_trace_detail_success(self, mock_get, sample_trace_detail):
        """Test fetching detailed trace information."""
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: sample_trace_detail,
            raise_for_status=lambda: None
        )
        
        from praisonai.cli.langfuse_client import LangfuseClient
        
        client = LangfuseClient(
            public_key="pk-test",
            secret_key="sk-test",
            host="http://localhost:3000"
        )
        
        trace = client.get_trace("trace-001")
        
        assert trace["id"] == "trace-001"
        assert "observations" in trace
    
    @patch("praisonai.cli.langfuse_client.requests.Session.get")
    def test_api_error_handling(self, mock_get):
        """Test graceful handling of API errors."""
        mock_get.return_value = MagicMock(
            status_code=401,
            text="Unauthorized",
            raise_for_status=lambda: (__ for __ in ()).throw(
                Exception("401 Client Error: Unauthorized")
            )
        )
        
        from praisonai.cli.langfuse_client import LangfuseClient, LangfuseAPIError
        
        client = LangfuseClient(
            public_key="pk-invalid",
            secret_key="sk-invalid",
            host="http://localhost:3000"
        )
        
        with pytest.raises(LangfuseAPIError):
            client.get_traces()
    
    def test_load_config_from_file(self, tmp_path, mock_langfuse_env):
        """Test loading configuration from praisonai langfuse.env file."""
        from praisonai.cli.langfuse_client import LangfuseClient
        
        # Copy the mock config file to the tmp_path location
        import shutil
        config_dir = tmp_path / ".praisonai"
        config_dir.mkdir(parents=True, exist_ok=True)
        dest_file = config_dir / "langfuse.env"
        shutil.copy(mock_langfuse_env, dest_file)
        
        # Mock the default config path
        with patch("pathlib.Path.home", return_value=tmp_path):
            client = LangfuseClient.from_config_file()
        
        assert client.public_key == "pk-test-12345"
        assert client.secret_key == "sk-test-67890"
        assert client.host == "http://localhost:3000"


# -----------------------------------------------------------------------------
# CLI Command Tests
# -----------------------------------------------------------------------------

class TestTracesCommand:
    """Tests for 'praisonai langfuse traces' command."""
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_traces_command_basic(self, mock_client_class, sample_traces, mock_langfuse_env):
        """Test basic traces command execution."""
        mock_client = MagicMock()
        mock_client.get_traces.return_value = sample_traces["data"]
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["traces"])
        
        assert result.exit_code == 0
        assert "trace-001" in result.output
        assert "TestAgent" in result.output
        mock_client.get_traces.assert_called_once_with(limit=20, session_id=None, name=None)
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_traces_command_with_limit(self, mock_client_class, sample_traces, mock_langfuse_env):
        """Test traces command with custom limit."""
        mock_client = MagicMock()
        mock_client.get_traces.return_value = sample_traces["data"][:2]
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["traces", "--limit", "5"])
        
        assert result.exit_code == 0
        mock_client.get_traces.assert_called_once_with(limit=5, session_id=None, name=None)
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_traces_command_with_session_filter(self, mock_client_class, sample_traces, mock_langfuse_env):
        """Test traces command filtered by session ID."""
        mock_client = MagicMock()
        mock_client.get_traces.return_value = [
            t for t in sample_traces["data"] if t["sessionId"] == "session-abc"
        ]
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["traces", "--session", "session-abc"])
        
        assert result.exit_code == 0
        mock_client.get_traces.assert_called_once_with(limit=20, session_id="session-abc", name=None)
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_traces_command_no_config(self, mock_client_class):
        """Test traces command when no config exists."""
        mock_client_class.from_config_file.side_effect = FileNotFoundError("Config not found")
        
        result = runner.invoke(app, ["traces"])
        
        assert result.exit_code != 0
        assert "config" in result.output.lower() or "Error" in result.output


class TestSessionsCommand:
    """Tests for 'praisonai langfuse sessions' command."""
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_sessions_command_basic(self, mock_client_class, sample_sessions, mock_langfuse_env):
        """Test basic sessions command execution."""
        mock_client = MagicMock()
        mock_client.get_sessions.return_value = sample_sessions["data"]
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["sessions"])
        
        assert result.exit_code == 0
        assert "session-abc" in result.output
        assert "2 traces" in result.output or "2" in result.output
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_sessions_command_empty(self, mock_client_class, mock_langfuse_env):
        """Test sessions command when no sessions exist."""
        mock_client = MagicMock()
        mock_client.get_sessions.return_value = []
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["sessions"])
        
        assert result.exit_code == 0
        assert "No sessions" in result.output or "empty" in result.output.lower()


class TestShowCommand:
    """Tests for 'praisonai langfuse show' command."""
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_show_command_basic(self, mock_client_class, sample_trace_detail, mock_langfuse_env):
        """Test basic show command execution."""
        mock_client = MagicMock()
        mock_client.get_trace.return_value = sample_trace_detail
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["show", "trace-001"])
        
        assert result.exit_code == 0
        assert "trace-001" in result.output
        assert "TestAgent" in result.output
        assert "observations" in result.output.lower() or "llm-call" in result.output
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_show_command_not_found(self, mock_client_class, mock_langfuse_env):
        """Test show command when trace doesn't exist."""
        mock_client = MagicMock()
        mock_client.get_trace.side_effect = Exception("Trace not found")
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["show", "nonexistent"])
        
        assert result.exit_code != 0
        assert "not found" in result.output.lower() or "Error" in result.output
    
    def test_show_command_missing_argument(self):
        """Test show command without required trace_id argument."""
        result = runner.invoke(app, ["show"])
        
        assert result.exit_code != 0
        assert "Missing argument" in result.output or "TRACE_ID" in result.output


# -----------------------------------------------------------------------------
# Integration with praisonaiagents.obs
# -----------------------------------------------------------------------------

class TestObservabilityConfigLoading:
    """Tests for auto-loading praisonai config in Agent observability."""
    
    def test_auto_load_from_praisonai_config(self, tmp_path, mock_langfuse_env):
        """Test that obs.auto() loads from praisonai config file."""
        from praisonaiagents.obs import _LazyObsModule
        
        # Create module instance
        obs_module = _LazyObsModule()
        
        # Mock the config file location and praisonai-tools import
        with patch("pathlib.Path.home", return_value=tmp_path):
            with patch.dict("os.environ", {}, clear=True):  # Clear env vars
                # Set only the env vars from our config
                with patch.dict("os.environ", {
                    "LANGFUSE_PUBLIC_KEY": "pk-test-12345",
                    "LANGFUSE_SECRET_KEY": "sk-test-67890",
                    "LANGFUSE_HOST": "http://localhost:3000"
                }):
                    # Mock the provider import to avoid needing praisonai-tools
                    with patch.object(obs_module, "_create_provider_factory", return_value=lambda **kwargs: "mock_provider"):
                        provider = obs_module.auto()
        
        # Should detect langfuse from env vars
        assert provider is not None
    
    @patch("importlib.import_module")
    def test_provider_factory_with_config(self, mock_import, mock_langfuse_env):
        """Test that provider factory uses correct credentials."""
        # Mock the praisonai-tools module
        mock_module = MagicMock()
        mock_instance = MagicMock()
        mock_provider_class = MagicMock(return_value=mock_instance)
        mock_module.LangfuseProvider = mock_provider_class
        mock_import.return_value = mock_module
        
        from praisonaiagents.obs import _LazyObsModule
        
        obs_module = _LazyObsModule()
        
        # Set env vars as if loaded from config
        with patch.dict("os.environ", {
            "LANGFUSE_PUBLIC_KEY": "pk-test-12345",
            "LANGFUSE_SECRET_KEY": "sk-test-67890"
        }):
            factory = obs_module._create_provider_factory("langfuse")
            provider = factory()
        
        mock_provider_class.assert_called_once()


# -----------------------------------------------------------------------------
# Error Handling Tests
# -----------------------------------------------------------------------------

class TestErrorHandling:
    """Tests for error handling in CLI commands."""
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_traces_api_error(self, mock_client_class, mock_langfuse_env):
        """Test graceful handling of API errors in traces command."""
        mock_client = MagicMock()
        mock_client.get_traces.side_effect = Exception("Connection refused")
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["traces"])
        
        assert result.exit_code != 0
        assert "connection" in result.output.lower() or "error" in result.output.lower()
    
    @patch("praisonai.cli.langfuse_client.LangfuseClient")
    def test_unauthorized_error(self, mock_client_class, mock_langfuse_env):
        """Test handling of 401 unauthorized errors."""
        mock_client = MagicMock()
        mock_client.get_traces.side_effect = Exception("401 Client Error: Unauthorized")
        mock_client_class.from_config_file.return_value = mock_client
        
        with patch("pathlib.Path.home", return_value=mock_langfuse_env.parent):
            result = runner.invoke(app, ["traces"])
        
        assert result.exit_code != 0
        assert "credentials" in result.output.lower() or "unauthorized" in result.output.lower()
    
    @pytest.mark.parametrize("command", [["traces"], ["sessions"], ["show", "trace-1"]])
    def test_missing_config(self, command):
        """A missing config names the command that creates it."""
        with patch("praisonai.cli.langfuse_client.LangfuseClient") as mock_client_class:
            mock_client_class.from_config_file.side_effect = FileNotFoundError("Config not found")
            result = runner.invoke(app, command)
        
        assert result.exit_code == 1
        assert "Config not found" in result.output
        assert "Run 'praisonai langfuse config" in result.output
    
    @pytest.mark.parametrize("command, method", [("traces", "get_traces"), ("sessions", "get_sessions")])
    @pytest.mark.parametrize("message, hint", [
        ("401 Unauthorized", "Check your LANGFUSE_PUBLIC_KEY"),
        ("Connection refused", "praisonai langfuse status"),
    ])
    def test_api_error_hint(self, command, method, message, hint):
        """An API error is shown with the matching hint."""
        with patch("praisonai.cli.langfuse_client.LangfuseClient") as mock_client_class:
            client = mock_client_class.from_config_file.return_value
            getattr(client, method).side_effect = LangfuseAPIError(message)
            result = runner.invoke(app, [command])
        
        assert result.exit_code == 1
        assert f"API Error: {message}" in result.output
        assert hint in result.output
    
    @pytest.mark.parametrize("value, trace_time, start_time", [
        ("2026-01-02T03:04:05Z", "2026-01-02 03:04:05", "03:04:05"),
        ("2026-01-02 03:04:05 local", "2026-01-02 03:04:05 local", "03:04:05"),
        (None, "unknown", "-"),
    ])
    def test_show_times(self, value, trace_time, start_time):
        """Times that do not parse are shown as they are."""
        with patch("praisonai.cli.langfuse_client.LangfuseClient") as mock_client_class:
            mock_client_class.from_config_file.return_value.get_trace.return_value = {
                "timestamp": value, "observations": [{"type": "SPAN", "name": "step", "startTime": value}],
            }
            result = runner.invoke(app, ["show", "trace-1"])
        
        assert result.exit_code == 0
        [time_line] = [line for line in result.output.splitlines() if "Timestamp:" in line]
        [step_line] = [line for line in result.output.splitlines() if "SPAN" in line]
        assert time_line.split("Timestamp:")[1].strip() == trace_time
        assert step_line.split("│")[3].strip() == start_time


# -----------------------------------------------------------------------------
# Address of the local server, and files that hold credentials
# -----------------------------------------------------------------------------

COMPOSE = """services:
  langfuse-worker:
    ports:
      - 127.0.0.1:3030:3030
  langfuse-web:
    ports:
      - 3000:3000
  minio:
    ports:
      - 9090:9000
"""


@pytest.fixture
def start(tmp_path):
    """Run `praisonai langfuse` on a cloned repository, with Docker stubbed."""
    repo = tmp_path / "langfuse"
    repo.mkdir()
    (repo / "docker-compose.yml").write_text(COMPOSE)

    def run(*args):
        done = MagicMock(returncode=0, stdout="", stderr="")
        with patch("praisonai.cli.commands.langfuse.subprocess.run", return_value=done), \
                patch("requests.get", return_value=MagicMock(status_code=200)) as get:
            result = runner.invoke(app, ["--data-dir", str(tmp_path), *args])
        run.asked = get.call_args and get.call_args.args[0]
        ports = [line.strip()[2:].strip("\"'") for line in
                 (repo / "docker-compose.yml").read_text().splitlines() if line.strip().startswith("- ")]
        return result, ports

    run.repo = repo
    return run


@pytest.mark.parametrize("args, mapping", [
    ([], "127.0.0.1:3000:3000"),
    (["--host", "localhost"], "127.0.0.1:3000:3000"),
    (["--host", "0.0.0.0", "--port", "8080"], "0.0.0.0:8080:3000"),
    (["--host", "::1"], "[::1]:3000:3000"),
])
def test_start_publishes_the_ui_on_the_chosen_address(start, args, mapping):
    result, ports = start(*args)
    assert result.exit_code == 0, result.output
    assert ports == ["127.0.0.1:3030:3030", mapping, "9090:9000"]
    services = yaml.safe_load((start.repo / "docker-compose.yml").read_text())["services"]
    assert services["langfuse-web"]["ports"] == [mapping]


def test_an_ipv6_address_is_in_brackets_in_links_and_checks(start):
    result, _ = start("--host", "::1")
    assert start.asked == "http://[::1]:3000"
    assert "Web UI: http://[::1]:3000" in result.output


@pytest.mark.parametrize("args, port", [(["start"], "8080"), (["start", "--port", "8081"], "8081")])
def test_options_before_start_are_kept(start, args, port):
    result, ports = start("--port", "8080", *args)
    assert result.exit_code == 0, result.output
    assert ports[1] == f"127.0.0.1:{port}:3000"


def test_a_value_over_several_lines_stays_whole(start):
    env = start.repo / ".env"
    env.write_text("LANGFUSE_INIT_ORG_NAME='Acme\nCorporation'\nSALT=abc\n")
    for _ in range(2):
        assert start()[0].exit_code == 0
    text = env.read_text()
    assert "LANGFUSE_INIT_ORG_NAME='Acme\nCorporation'\n" in text and "SALT=abc\n" in text
    assert text.count("Corporation") == 1


def test_a_later_start_changes_address_and_port(start):
    for args, mapping in [(["--port", "8080"], "127.0.0.1:8080:3000"),
                          (["--port", "8081", "--host", "::1"], "[::1]:8081:3000"),
                          ([], "127.0.0.1:3000:3000")]:
        assert start(*args)[1][1] == mapping


def test_quoted_mapping_with_a_comment(start):
    compose = start.repo / "docker-compose.yml"
    compose.write_text(COMPOSE.replace("- 3000:3000", '- "3000:3000"  # web UI'))
    start()
    assert '- "127.0.0.1:3000:3000"  # web UI' in compose.read_text()


def test_start_says_when_the_address_is_not_applied(start):
    (start.repo / "docker-compose.yml").write_text(COMPOSE.replace("3000:3000", "${UI_PORT}"))
    result, _ = start()
    assert "not applied" in " ".join(result.output.split())


def test_start_stops_on_a_host_without_address(start):
    with patch("praisonai.cli.commands.langfuse.socket.gethostbyname", side_effect=OSError):
        result, ports = start("--host", "no-such-host")
    assert result.exit_code != 0 and ports[1] == "3000:3000"


def _mode(path):
    return path.stat().st_mode & 0o777


@pytest.mark.skipif("os.name != 'posix'")
def test_files_with_credentials_are_private(start, tmp_path):
    start()
    assert _mode(start.repo / ".env") == 0o600
    config = tmp_path / ".praisonai" / "langfuse.env"
    with patch("pathlib.Path.home", return_value=tmp_path):
        for key in ("sk-one", "sk-two"):  # a new file, then one that others could read
            assert runner.invoke(app, ["config", "--secret-key", key]).exit_code == 0
            assert _mode(config) == 0o600 and key in config.read_text()
            config.chmod(0o644)


# -----------------------------------------------------------------------------
# The first password of a local instance
# -----------------------------------------------------------------------------

def _start(data_dir, *options):
    """Start without Docker; return the output and the password in the ``.env`` file."""
    (data_dir / "langfuse").mkdir(parents=True, exist_ok=True)
    with patch("praisonai.cli.commands.langfuse.subprocess.run", return_value=MagicMock(stdout="")), \
            patch("requests.get", return_value=MagicMock(status_code=200)):
        result = runner.invoke(app, ["--data-dir", str(data_dir), *options], env={"COLUMNS": "300"})
    assert result.exit_code == 0, result.output
    lines = (data_dir / "langfuse" / ".env").read_text().splitlines()
    return result.output, next(l.split("=", 1)[1] for l in lines if l.startswith("LANGFUSE_INIT_USER_PASSWORD="))


def test_each_new_instance_gets_its_own_password(tmp_path):
    shown, first = _start(tmp_path / "a")
    _, second = _start(tmp_path / "b")
    assert first != second and min(len(first), len(second)) >= 20
    assert shown.count(first) == 1


def test_a_later_start_keeps_the_password_and_does_not_show_it(tmp_path):
    _, first = _start(tmp_path)
    shown, again = _start(tmp_path)
    assert again == first and first not in shown


def test_a_given_password_is_kept_and_not_shown(tmp_path):
    given = "-".join(["my", "own", "words"])
    shown, saved = _start(tmp_path, "--password", given)
    assert saved == given and saved not in shown
    shown, again = _start(tmp_path, "--password", "another-one")
    assert again == given and "--password is not used" in shown



def test_an_instance_with_the_old_default_keeps_it_with_a_warning(tmp_path):
    (tmp_path / "langfuse").mkdir()
    env = tmp_path / "langfuse" / ".env"
    env.write_text("LANGFUSE_INIT_ORG_ID=o\nLANGFUSE_INIT_USER_PASSWORD=admin12345\n")
    shown, saved = _start(tmp_path)
    assert saved == "admin12345" and "Change it" in shown
    assert "LANGFUSE_INIT_ORG_ID=o" in env.read_text().splitlines()


@pytest.mark.parametrize("empty", ["", "LANGFUSE_INIT_ORG_ID=\n"])
def test_the_login_is_created_with_an_organisation(tmp_path, empty):
    # An older file has no organisation id, so Langfuse never created the login it names.
    (tmp_path / "langfuse").mkdir()
    env = tmp_path / "langfuse" / ".env"
    env.write_text(empty + "LANGFUSE_INIT_USER_PASSWORD=admin12345\n")
    shown, saved = _start(tmp_path)
    assert "LANGFUSE_INIT_ORG_ID=default-org" in env.read_text().splitlines()
    assert saved != "admin12345" and shown.count(saved) == 1
    assert "your own password still applies" in shown


def test_another_email_gets_a_password_of_its_own(tmp_path):
    _, first = _start(tmp_path)
    shown, second = _start(tmp_path, "--email", "new@example.com")
    assert second != first and shown.count(second) == 1
    env = (tmp_path / "langfuse" / ".env").read_text().splitlines()
    assert "LANGFUSE_INIT_USER_EMAIL=new@example.com" in env
    given = "-".join(["my", "own", "words"])
    assert _start(tmp_path, "--email", "third@example.com", "--password", given)[1] == given
    assert _start(tmp_path)[1] == given  # a later start keeps both
    assert "LANGFUSE_INIT_USER_EMAIL=third@example.com" in (tmp_path / "langfuse" / ".env").read_text().splitlines()


def test_a_given_password_counts_while_there_is_no_login(tmp_path):
    (tmp_path / "langfuse").mkdir()
    saved = "-".join(["from", "the", "file"])
    (tmp_path / "langfuse" / ".env").write_text(f"LANGFUSE_INIT_USER_PASSWORD={saved}\n")
    given = "-".join(["my", "own", "words"])
    assert _start(tmp_path, "--password", given)[1] == given
    (tmp_path / "langfuse" / ".env").write_text(f"LANGFUSE_INIT_USER_PASSWORD={saved}\n")
    assert _start(tmp_path)[1] == saved


def test_a_start_keeps_the_other_settings_of_the_env_file(start):
    env = start.repo / ".env"
    env.write_text("# mine\nENCRYPTION_KEY=mine\nSALT=mysalt\nLANGFUSE_INIT_ORG_NAME=Acme\n")

    for _ in range(2):
        result, _ports = start()
        assert result.exit_code == 0, result.output

    lines = env.read_text().splitlines()
    for line in ("# mine", "ENCRYPTION_KEY=mine", "SALT=mysalt", "LANGFUSE_INIT_ORG_NAME=Acme",
                 "LANGFUSE_INIT_ORG_ID=default-org"):
        assert lines.count(line) == 1


@pytest.mark.parametrize("args", [["start", "--port", "8080"], ["init", "-pw", "mypass123", "--port", "8080"]])
def test_start_and_init_start_the_server(tmp_path, args):
    (tmp_path / "langfuse").mkdir()
    (tmp_path / "langfuse" / "docker-compose.yml").write_text(COMPOSE)
    done = MagicMock(returncode=0, stdout="", stderr="")
    with patch("praisonai.cli.commands.langfuse.subprocess.run", return_value=done), \
            patch("requests.get", return_value=MagicMock(status_code=200)):
        result = runner.invoke(app, [*args, "--data-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "LANGFUSE_INIT_USER_EMAIL=admin@langfuse.com" in (tmp_path / "langfuse" / ".env").read_text()
