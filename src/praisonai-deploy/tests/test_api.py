"""
Unit tests for API server deploy functionality.
"""
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os
import sys


@patch('time.sleep', new=Mock())
@patch('subprocess.Popen')
def test_start_api_server_background_uses_sys_executable(mock_popen):
    """Background deploy must spawn the server with the same interpreter."""
    from praisonai_deploy.api import start_api_server
    from praisonai_deploy.models import APIConfig

    config = APIConfig(host="127.0.0.1", port=8005)
    mock_process = Mock()
    mock_process.pid = 12345
    mock_process.poll.return_value = None
    mock_popen.return_value = mock_process

    start_api_server("agents.yaml", config, background=True)

    argv = mock_popen.call_args.args[0]
    assert argv[0] == sys.executable


@patch('subprocess.Popen')
def test_start_api_server_foreground_uses_sys_executable(mock_popen):
    """Foreground deploy must spawn the server with the same interpreter."""
    from praisonai_deploy.api import start_api_server
    from praisonai_deploy.models import APIConfig

    config = APIConfig(host="127.0.0.1", port=8005)
    mock_process = Mock()
    mock_process.pid = 12345
    mock_process.wait.return_value = 0
    mock_popen.return_value = mock_process

    start_api_server("agents.yaml", config, background=False)

    argv = mock_popen.call_args.args[0]
    assert argv[0] == sys.executable


@patch('subprocess.Popen')
def test_start_api_server_foreground_waits(mock_popen):
    """Foreground API deploy blocks until the server process exits."""
    from praisonai_deploy.api import start_api_server
    from praisonai_deploy.models import APIConfig

    config = APIConfig(host="127.0.0.1", port=8005)
    mock_process = Mock()
    mock_process.pid = 12345
    mock_process.wait.return_value = 0
    mock_popen.return_value = mock_process

    result = start_api_server("agents.yaml", config, background=False)

    mock_process.wait.assert_called_once()
    assert result.success is True
    assert result.metadata["exit_code"] == 0


@patch('subprocess.Popen')
def test_start_api_server_success(mock_popen):
    """Test starting API server successfully."""
    from praisonai_deploy.api import start_api_server
    from praisonai_deploy.models import APIConfig
    
    config = APIConfig(host="127.0.0.1", port=8005)
    mock_process = Mock()
    mock_process.pid = 12345
    mock_process.wait.return_value = 0
    mock_popen.return_value = mock_process
    
    result = start_api_server("agents.yaml", config)
    
    assert result.success is True
    assert result.metadata["pid"] == 12345


@patch('time.sleep', new=Mock())
@patch('subprocess.Popen')
def test_start_api_server_background(mock_popen):
    """Test starting API server in background mode."""
    from praisonai_deploy.api import start_api_server
    from praisonai_deploy.models import APIConfig
    
    config = APIConfig(host="0.0.0.0", port=8080)
    mock_process = Mock()
    mock_process.pid = 12345
    mock_process.poll.return_value = None  # Process is still running
    mock_process.stderr.read.return_value = ""  # No error output
    mock_popen.return_value = mock_process
    
    result = start_api_server("agents.yaml", config, background=True)
    
    assert result.success is True
    assert "background" in result.message.lower() or "started" in result.message.lower()


def test_generate_api_server_code():
    """Test generating API server code."""
    from praisonai_deploy.api import generate_api_server_code
    
    code = generate_api_server_code("agents.yaml")
    
    assert "from flask import Flask" in code or "from fastapi import FastAPI" in code
    assert "agents.yaml" in code


def test_generate_api_server_code_with_auth():
    """Test generating API server code with authentication."""
    from praisonai_deploy.api import generate_api_server_code
    from praisonai_deploy.models import APIConfig
    
    config = APIConfig(auth_enabled=True, auth_token="secret123")
    code = generate_api_server_code("agents.yaml", config)
    
    assert "auth" in code.lower() or "token" in code.lower()


def test_generate_api_server_code_passes_chat_message():
    """Chat endpoint must forward the user message via cli_config topic."""
    from praisonai_deploy.api import generate_api_server_code

    code = generate_api_server_code("agents.yaml")

    assert 'cli_config={"topic": message}' in code
    assert "praisonai.run()" not in code


@patch('urllib.request.urlopen')
def test_check_api_health_success(mock_urlopen):
    """Test checking API health successfully."""
    from praisonai_deploy.api import check_api_health
    
    mock_response = Mock()
    mock_response.status = 200
    mock_response.__enter__ = Mock(return_value=mock_response)
    mock_response.__exit__ = Mock(return_value=False)
    mock_urlopen.return_value = mock_response
    
    result = check_api_health("http://localhost:8005")
    assert result is True


@patch('urllib.request.urlopen')
def test_check_api_health_failure(mock_urlopen):
    """Test checking API health failure."""
    from praisonai_deploy.api import check_api_health
    
    mock_urlopen.side_effect = Exception("Connection refused")
    
    result = check_api_health("http://localhost:8005")
    assert result is False


def test_stop_api_server():
    """Test stopping API server."""
    from praisonai_deploy.api import stop_api_server
    
    with patch('os.kill') as mock_kill:
        result = stop_api_server(12345)
        assert result is True
        mock_kill.assert_called_once()


def test_stop_api_server_not_found():
    """Test stopping API server when PID not found."""
    from praisonai_deploy.api import stop_api_server
    
    with patch('os.kill', side_effect=ProcessLookupError()):
        result = stop_api_server(99999)
        assert result is False
