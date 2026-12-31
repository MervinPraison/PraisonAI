"""
Unit tests for Docker deploy functionality.
"""
from unittest.mock import Mock, patch
import os


def test_generate_dockerfile_basic():
    """Test generating basic Dockerfile."""
    from praisonai_deploy.docker import generate_dockerfile
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig()
    dockerfile = generate_dockerfile("agents.yaml", config)
    
    assert "FROM python:3.11-slim" in dockerfile
    assert "COPY agents.yaml" in dockerfile
    assert "COPY api_server.py" in dockerfile
    assert "pip install" in dockerfile and "praisonai" in dockerfile
    assert "8005" in dockerfile


def test_generate_dockerfile_absolute_path_uses_basename():
    """Absolute agent paths must not break Docker COPY instructions."""
    from praisonai_deploy.docker import generate_dockerfile
    from praisonai_deploy.models import DockerConfig

    dockerfile = generate_dockerfile("/tmp/project/agents.yaml", DockerConfig())

    assert "COPY agents.yaml /app/agents.yaml" in dockerfile
    assert "/tmp/project" not in dockerfile


def test_collect_runtime_env_vars():
    """Runtime env vars from the host are collected for containers."""
    from praisonai_deploy.docker import collect_runtime_env_vars
    import os

    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False):
        env = collect_runtime_env_vars()

    assert env.get("OPENAI_API_KEY") == "sk-test"


def test_generate_dockerfile_includes_gunicorn_timeout():
    """Gunicorn CMD must set an explicit --timeout so LLM calls aren't SIGKILL'd."""
    from praisonai_deploy.docker import generate_dockerfile, DEFAULT_GUNICORN_TIMEOUT
    from praisonai_deploy.models import DockerConfig

    dockerfile = generate_dockerfile("agents.yaml", DockerConfig())

    assert DEFAULT_GUNICORN_TIMEOUT >= 120
    assert f'"--timeout", "{DEFAULT_GUNICORN_TIMEOUT}"' in dockerfile
    assert '"--graceful-timeout", "30"' in dockerfile
    assert '"gunicorn"' in dockerfile


def test_generate_dockerfile_custom_base():
    """Test generating Dockerfile with custom base image."""
    from praisonai_deploy.docker import generate_dockerfile
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(base_image="python:3.12-alpine")
    dockerfile = generate_dockerfile("agents.yaml", config)
    
    assert "FROM python:3.12-alpine" in dockerfile


def test_generate_dockerfile_multiple_ports():
    """Test generating Dockerfile with multiple exposed ports."""
    from praisonai_deploy.docker import generate_dockerfile
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(expose=[8005, 8006, 9090])
    dockerfile = generate_dockerfile("agents.yaml", config)
    
    assert "EXPOSE 8005" in dockerfile
    assert "EXPOSE 8006" in dockerfile
    assert "EXPOSE 9090" in dockerfile


@patch('subprocess.run')
def test_build_docker_image_success(mock_run):
    """Test building Docker image successfully."""
    from praisonai_deploy.docker import build_docker_image
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(image_name="test-app", tag="v1.0.0")
    mock_run.return_value = Mock(returncode=0)
    
    result = build_docker_image(config, "/tmp/test")
    
    assert result.success is True
    assert "test-app:v1.0.0" in result.message


@patch('subprocess.run')
def test_build_docker_image_failure(mock_run):
    """Test building Docker image failure."""
    from praisonai_deploy.docker import build_docker_image
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(image_name="test-app")
    mock_run.side_effect = Exception("Build failed")
    
    result = build_docker_image(config, "/tmp/test")
    
    assert result.success is False
    assert result.error is not None


@patch('subprocess.run')
def test_run_docker_container_success(mock_run):
    """Test running Docker container successfully."""
    from praisonai_deploy.docker import run_docker_container
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(image_name="test-app", tag="latest")
    mock_run.return_value = Mock(returncode=0, stdout="abc123def456")
    
    result = run_docker_container(config)
    
    assert result.success is True
    assert "container_id" in result.metadata


@patch('subprocess.run')
def test_run_docker_container_with_env(mock_run):
    """Test running Docker container with environment variables."""
    from praisonai_deploy.docker import run_docker_container
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(image_name="test-app")
    env_vars = {"MODEL": "gpt-4", "API_KEY": "secret\nline", "PATH": "/app/bin",
                "HTTPS_PROXY": "http://proxy.internal:3128"}
    in_file = []

    def run(cmd, **_):
        if "--env-file" in cmd:
            in_file.append(open(cmd[cmd.index("--env-file") + 1]).read())
        return Mock(returncode=0, stdout="abc123")

    mock_run.side_effect = run
    
    result = run_docker_container(config, env_vars=env_vars)
    
    assert result.success is True
    cmd, env = mock_run.call_args.args[0], mock_run.call_args.kwargs["env"]
    given = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-e"]
    # The values are in a private file or the environment of the docker command, not its arguments.
    assert given == ["API_KEY"] and "gpt-4" not in cmd
    assert cmd[-1] == "test-app:latest"
    assert env["API_KEY"] == "secret\nline"
    assert in_file == ["MODEL=gpt-4\nPATH=/app/bin\nHTTPS_PROXY=http://proxy.internal:3128\n"]
    # Those two would steer the docker command itself.
    assert env["PATH"] == os.environ["PATH"]
    assert env.get("HTTPS_PROXY") == os.environ.get("HTTPS_PROXY")


@patch('subprocess.run')
def test_push_docker_image_success(mock_run):
    """Test pushing Docker image successfully."""
    from praisonai_deploy.docker import push_docker_image
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(
        image_name="test-app",
        tag="v1.0.0",
        registry="ghcr.io/myorg",
        push=True
    )
    mock_run.return_value = Mock(returncode=0)
    
    result = push_docker_image(config)
    
    assert result.success is True


@patch('subprocess.run')
def test_push_docker_image_failure(mock_run):
    """Test pushing Docker image failure."""
    from praisonai_deploy.docker import push_docker_image
    from praisonai_deploy.models import DockerConfig
    
    config = DockerConfig(
        image_name="test-app",
        registry="ghcr.io/myorg",
        push=True
    )
    mock_run.side_effect = Exception("Push failed")
    
    result = push_docker_image(config)
    
    assert result.success is False


@patch('subprocess.run')
def test_stop_docker_container(mock_run):
    """Test stopping Docker container."""
    from praisonai_deploy.docker import stop_docker_container
    
    mock_run.return_value = Mock(returncode=0)
    
    result = stop_docker_container("abc123")
    assert result is True


@patch('subprocess.run')
def test_check_docker_installed_success(mock_run):
    """Test checking Docker installation successfully."""
    from praisonai_deploy.docker import check_docker_installed
    
    mock_run.return_value = Mock(returncode=0, stdout="Docker version 24.0.0")
    
    result = check_docker_installed()
    assert result is True


@patch('subprocess.run')
def test_check_docker_installed_failure(mock_run):
    """Test checking Docker installation failure."""
    from praisonai_deploy.docker import check_docker_installed
    
    mock_run.side_effect = FileNotFoundError()
    
    result = check_docker_installed()
    assert result is False


@patch('praisonai_deploy.main.run_docker_container')
@patch('praisonai_deploy.main.build_docker_image')
@patch('praisonai_deploy.main.prepare_docker_build_context')
@patch('praisonai_deploy.main.generate_api_server_code')
@patch('praisonai_deploy.main.save_dockerfile')
def test_deploy_docker_propagates_auth_disabled_env(
    mock_save, mock_gen, mock_ctx, mock_build, mock_run
):
    """`_deploy_docker` must forward PRAISONAI_API_AUTH=disabled to the container."""
    from praisonai_deploy.main import Deploy
    from praisonai_deploy.models import (
        DeployConfig, DeployType, DockerConfig, APIConfig, DeployResult,
    )

    mock_gen.return_value = "# api_server.py"
    mock_ctx.return_value = "."
    mock_build.return_value = DeployResult(success=True, message="built")
    mock_run.return_value = DeployResult(success=True, message="running")

    config = DeployConfig(
        type=DeployType.DOCKER,
        docker=DockerConfig(image_name="test-app", expose=[8016]),
        api=APIConfig(host="0.0.0.0", port=8016, auth_enabled=False),
    )
    result = Deploy(config, agents_file="agents.yaml").deploy()

    assert result.success is True
    env_vars = mock_run.call_args.kwargs["env_vars"]
    assert env_vars.get("PRAISONAI_API_AUTH") == "disabled"


@patch('praisonai_deploy.main.run_docker_container')
@patch('praisonai_deploy.main.build_docker_image')
@patch('praisonai_deploy.main.prepare_docker_build_context')
@patch('praisonai_deploy.main.generate_api_server_code')
@patch('praisonai_deploy.main.save_dockerfile')
def test_deploy_docker_auth_enabled_no_override(
    mock_save, mock_gen, mock_ctx, mock_build, mock_run
):
    """Auth enabled (default) must NOT inject the disabled override."""
    from praisonai_deploy.main import Deploy
    from praisonai_deploy.models import (
        DeployConfig, DeployType, DockerConfig, DeployResult,
    )

    mock_gen.return_value = "# api_server.py"
    mock_ctx.return_value = "."
    mock_build.return_value = DeployResult(success=True, message="built")
    mock_run.return_value = DeployResult(success=True, message="running")

    config = DeployConfig(
        type=DeployType.DOCKER,
        docker=DockerConfig(image_name="test-app", expose=[8005]),
    )
    Deploy(config, agents_file="agents.yaml").deploy()

    env_vars = mock_run.call_args.kwargs["env_vars"]
    assert "PRAISONAI_API_AUTH" not in env_vars


def _make_cp1252_stream():
    """A text stream backed by a cp1252 buffer, mimicking a legacy Windows console."""
    import io
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")


@patch('praisonai_deploy.docker.subprocess.run')
@patch('praisonai_deploy.docker.check_docker_installed', return_value=True)
def test_build_docker_image_status_print_survives_cp1252(mock_check, mock_run):
    """Regression for #3680: docker.py status prints must not crash on cp1252 stdout.

    The Python API path (Deploy.deploy) does not run the CLI's UTF-8 stdio
    bootstrap, so emoji in bare print() previously raised UnicodeEncodeError on
    default Windows consoles and was masked as "Docker build failed".
    """
    import sys
    from praisonai_deploy.docker import build_docker_image
    from praisonai_deploy.models import DockerConfig

    mock_run.return_value = Mock(returncode=0, stdout="", stderr="")

    stream = _make_cp1252_stream()
    with patch.object(sys, "stdout", stream):
        result = build_docker_image(DockerConfig(image_name="cp1252-app"))

    assert result.success is True
    assert "charmap" not in (result.error or "")


@patch('praisonai_deploy.docker.subprocess.run')
def test_run_docker_container_status_print_survives_cp1252(mock_run):
    """run_docker_container status print must not crash on cp1252 stdout (#3680)."""
    import sys
    from praisonai_deploy.docker import run_docker_container
    from praisonai_deploy.models import DockerConfig

    mock_run.return_value = Mock(returncode=0, stdout="cid123", stderr="")

    stream = _make_cp1252_stream()
    with patch.object(sys, "stdout", stream):
        result = run_docker_container(
            DockerConfig(image_name="cp1252-app"), replace_existing=False
        )

    assert result.success is True
    assert "charmap" not in (result.error or "")
