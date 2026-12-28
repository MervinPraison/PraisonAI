"""
Unit tests for deploy CLI commands.
"""
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os

import pytest


@patch('praisonai_deploy.Deploy')
def test_deploy_command_api(mock_deploy_class):
    """Test deploy command with API type."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.models import DeployResult
    
    mock_deploy = Mock()
    mock_deploy.deploy.return_value = DeployResult(success=True, message="Started", url="http://localhost:8005", metadata={})
    mock_deploy_class.return_value = mock_deploy
    
    handler = DeployHandler()
    # Properly configure Mock with spec to avoid Pydantic validation issues
    args = Mock()
    args.type = "api"
    args.file = "agents.yaml"
    args.json = False
    args.background = False
    args.host = "0.0.0.0"
    args.port = 8005
    args.workers = 1
    
    handler.handle_deploy(args)
    
    mock_deploy.deploy.assert_called_once()


@patch('praisonai_deploy.Deploy')
def test_deploy_command_docker(mock_deploy_class):
    """Test deploy command with Docker type."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.models import DeployResult
    
    mock_deploy = Mock()
    mock_deploy.deploy.return_value = DeployResult(success=True, message="Built successfully", metadata={})
    mock_deploy_class.return_value = mock_deploy
    
    handler = DeployHandler()
    args = Mock()
    args.type = "docker"
    args.file = "agents.yaml"
    args.json = False
    args.background = False
    args.image_name = "praisonai"
    args.tag = "latest"
    args.registry = ""
    args.push = False
    
    handler.handle_deploy(args)
    
    mock_deploy.deploy.assert_called_once()


@patch('praisonai_deploy.Deploy')
def test_deploy_command_cloud_aws(mock_deploy_class):
    """Test deploy command with AWS cloud type."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.models import DeployResult
    
    mock_deploy = Mock()
    mock_deploy.deploy.return_value = DeployResult(success=True, message="Deployed", url="https://test.execute-api.us-east-1.amazonaws.com", metadata={})
    mock_deploy_class.return_value = mock_deploy
    
    handler = DeployHandler()
    args = Mock()
    args.type = "cloud"
    args.provider = "aws"
    args.file = "agents.yaml"
    args.json = False
    args.background = False
    args.region = "us-east-1"
    args.service_name = "praisonai-service"
    args.resource_group = ""
    args.subscription_id = ""
    args.project_id = ""
    
    handler.handle_deploy(args)
    
    mock_deploy.deploy.assert_called_once()


@patch('praisonai_deploy.Deploy')
def test_deploy_command_from_yaml(mock_deploy_class):
    """Test deploy command loading config from YAML."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.models import DeployResult
    
    mock_deploy = Mock()
    mock_deploy.deploy.return_value = DeployResult(success=True, message="Deployed", metadata={})
    mock_deploy_class.from_yaml.return_value = mock_deploy
    
    handler = DeployHandler()
    args = Mock(type=None, file="agents.yaml", json=False, background=False)
    
    handler.handle_deploy(args)
    
    mock_deploy_class.from_yaml.assert_called_once()


@patch('praisonai_deploy.doctor.run_all_checks')
def test_doctor_command_all(mock_run_all):
    """Test doctor command with --all flag."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.doctor import DoctorReport, DoctorCheckResult
    
    mock_run_all.return_value = DoctorReport([
        DoctorCheckResult("Check 1", True, "OK"),
        DoctorCheckResult("Check 2", True, "OK")
    ])
    
    handler = DeployHandler()
    args = Mock(all=True, provider=None, file=None, verbose=False, json=False)
    
    handler.handle_doctor(args)
    
    mock_run_all.assert_called_once()


@patch('praisonai_deploy.doctor.run_aws_checks')
def test_doctor_command_aws(mock_run_aws):
    """Test doctor command with AWS provider."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.doctor import DoctorReport, DoctorCheckResult
    
    mock_run_aws.return_value = DoctorReport([
        DoctorCheckResult("AWS CLI", True, "Configured")
    ])
    
    handler = DeployHandler()
    args = Mock(all=False, provider="aws", file=None, verbose=False, json=False)
    
    handler.handle_doctor(args)
    
    mock_run_aws.assert_called_once()


@patch('praisonai_deploy.doctor.run_azure_checks')
def test_doctor_command_azure(mock_run_azure):
    """Test doctor command with Azure provider."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.doctor import DoctorReport, DoctorCheckResult
    
    mock_run_azure.return_value = DoctorReport([
        DoctorCheckResult("Azure CLI", True, "Logged in")
    ])
    
    handler = DeployHandler()
    args = Mock(all=False, provider="azure", file=None, verbose=False, json=False)
    
    handler.handle_doctor(args)
    
    mock_run_azure.assert_called_once()


@patch('praisonai_deploy.doctor.run_gcp_checks')
def test_doctor_command_gcp(mock_run_gcp):
    """Test doctor command with GCP provider."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.doctor import DoctorReport, DoctorCheckResult
    
    mock_run_gcp.return_value = DoctorReport([
        DoctorCheckResult("GCP CLI", True, "Configured")
    ])
    
    handler = DeployHandler()
    args = Mock(all=False, provider="gcp", file=None, verbose=False, json=False)
    
    handler.handle_doctor(args)
    
    mock_run_gcp.assert_called_once()


def test_init_command():
    """Test init command generates sample YAML."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = os.path.join(tmpdir, "agents.yaml")
        
        handler = DeployHandler()
        args = Mock(file=yaml_path, type="api", provider=None)
        
        handler.handle_init(args)
        
        assert os.path.exists(yaml_path)
        with open(yaml_path) as f:
            content = f.read()
            assert "deploy:" in content


@patch('praisonai_deploy.schema.validate_agents_yaml')
def test_validate_command_success(mock_validate):
    """Test validate command with valid YAML."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    from praisonai_deploy.models import DeployConfig, DeployType
    
    mock_validate.return_value = DeployConfig(type=DeployType.API)
    
    handler = DeployHandler()
    args = Mock(file="agents.yaml", json=False)
    
    handler.handle_validate(args)
    
    mock_validate.assert_called_once()


@patch('praisonai_deploy.schema.validate_agents_yaml')
def test_validate_command_failure(mock_validate):
    """Test validate command with invalid YAML."""
    import pytest
    from praisonai_deploy.cli.features.deploy import DeployHandler
    
    mock_validate.side_effect = ValueError("Invalid config")
    
    handler = DeployHandler()
    args = Mock(file="agents.yaml", json=False)
    
    with pytest.raises(SystemExit):
        handler.handle_validate(args)
    
    mock_validate.assert_called_once()


@patch('praisonai_deploy.Deploy')
def test_plan_command(mock_deploy_class):
    """Test plan command."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    
    mock_deploy = Mock()
    mock_deploy.plan.return_value = {"service_name": "test", "region": "us-east-1"}
    mock_deploy_class.from_yaml.return_value = mock_deploy
    
    handler = DeployHandler()
    args = Mock(file="agents.yaml", json=False)
    
    handler.handle_plan(args)
    
    mock_deploy.plan.assert_called_once()


def test_deploy_handler_json_output():
    """Test deploy handler with JSON output."""
    from praisonai_deploy.cli.features.deploy import DeployHandler
    
    handler = DeployHandler()
    
    with patch('json.dumps') as mock_json:
        mock_json.return_value = '{"success": true}'
        handler._print_json({"success": True})
        mock_json.assert_called_once()


@patch('praisonai_deploy.cli.features.deploy.DeployHandler.handle_deploy')
def test_handle_deploy_command_api_alias(mock_handle):
    """api subcommand maps to handle_deploy with type=api."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    rc = handle_deploy_command(["api", "agents.yaml"])
    assert rc == 0
    args = mock_handle.call_args[0][0]
    assert args.type == "api"
    assert args.file == "agents.yaml"


@patch('praisonai_deploy.cli.features.deploy.DeployHandler.handle_deploy')
def test_handle_deploy_command_cloud_alias(mock_handle):
    """cloud subcommand maps to handle_deploy with type=cloud and provider."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    rc = handle_deploy_command(["cloud", "agents.yaml", "--provider", "aws"])
    assert rc == 0
    args = mock_handle.call_args[0][0]
    assert args.type == "cloud"
    assert args.provider == "aws"


def test_build_deploy_config_from_args_merges_docker_yaml():
    """CLI docker shortcut should merge deploy.docker from YAML."""
    from unittest.mock import Mock
    import yaml
    from praisonai_deploy.cli.features.deploy import _build_deploy_config_from_args
    from praisonai_deploy.models import DeployType

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({
            "agents": {"a": {"role": "test", "goal": "g", "backstory": "b"}},
            "deploy": {
                "type": "docker",
                "docker": {
                    "image_name": "from-yaml",
                    "tag": "v1.0.0",
                    "expose": [9000],
                },
            },
        }, f)
        yaml_path = f.name

    try:
        args = Mock(
            type="docker",
            file=yaml_path,
            image_name="praisonai-app",
            tag="latest",
            registry=None,
            push=False,
        )
        config = _build_deploy_config_from_args(args)
        assert config.type == DeployType.DOCKER
        assert config.docker.image_name == "praisonai-app"
        assert config.docker.tag == "latest"
        assert config.docker.expose == [9000]
    finally:
        os.unlink(yaml_path)


@pytest.mark.parametrize("command, section, typo", [
    (["run", "--type", "docker"], "type: docker\n  docker: {image_name: shop, tagg: v3}", "tagg"),
    (["run", "--type", "cloud", "--provider", "azure"],
     "type: cloud\n  cloud: {provider: azure, region: westeurope, service_name: shop, max_instance: 2}",
     "max_instance"),
    (["docker"], "type: docker\n  dockerr: {image_name: shop}", "dockerr"),
])
def test_a_typo_in_the_deploy_section_stops_the_deploy(tmp_path, capsys, command, section, typo):
    """With --type the section was ignored after a typo, and defaults were deployed."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    path = tmp_path / "agents.yaml"
    path.write_text(f"deploy:\n  {section}\n", encoding="utf-8")
    with patch("praisonai_deploy.Deploy.deploy") as deploy:
        code = handle_deploy_command([*command, "--file", str(path), "--json"])
    deploy.assert_not_called()
    assert code == 1
    assert typo in capsys.readouterr().out


@pytest.mark.parametrize("command", [["docker"], ["validate"]])
@pytest.mark.parametrize("docker, shown", [
    ('{image_name: "[/shop]"}', "[/shop]"),  # looks like a closing tag of rich
    ("{tag: 1.2}", "input_value=1.2"),       # a number without quotes is no text
])
def test_the_text_of_the_file_check_is_shown_as_it_is(tmp_path, capsys, command, docker, shown):
    """An error with brackets ended in a MarkupError, or lost the text in brackets."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    path = tmp_path / "agents.yaml"
    path.write_text(f"deploy: {{type: docker, docker: {docker}}}\n", encoding="utf-8")
    assert handle_deploy_command([*command, "--file", str(path)]) == 1
    assert shown in capsys.readouterr().out.replace("\n", "")


def test_incomplete_cloud_section_is_not_deployed_with_launch_only_defaults(tmp_path, capsys):
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    path = tmp_path / "agents.yaml"
    path.write_text("deploy: {type: cloud, cloud: {service_name: shop, image: shop:v3}}\n", encoding="utf-8")

    with patch("praisonai_deploy.Deploy.deploy") as deploy:
        code = handle_deploy_command(["fly", "--region", "ams", "--file", str(path), "--json"])

    deploy.assert_not_called()
    assert code == 1
    assert "Cloud provider is required" in capsys.readouterr().out


def test_cloud_config_can_be_reloaded_for_deploy_status_and_destroy(tmp_path):
    from praisonai_deploy import Deploy
    from praisonai_deploy.cli.features.deploy import handle_deploy_command
    from praisonai_deploy.models import DeployResult, DeployStatus, DestroyResult, ServiceState

    path = tmp_path / "agents.yaml"
    path.write_text(
        "deploy: {type: cloud, cloud: {provider: fly, region: ams, service_name: shop, image: 'shop:v3'}}\n",
        encoding="utf-8",
    )

    deployed = DeployResult(success=True, message="Deployed")
    running = DeployStatus(state=ServiceState.RUNNING)
    destroyed = DestroyResult(success=True, message="Destroyed")
    with (
        patch.object(Deploy, "deploy", autospec=True, return_value=deployed) as run,
        patch.object(Deploy, "status", autospec=True, return_value=running) as status,
        patch.object(Deploy, "destroy", autospec=True, return_value=destroyed) as destroy,
    ):
        for command in (["fly"], ["status"], ["destroy", "--yes"]):
            assert handle_deploy_command([*command, "--file", str(path), "--json"]) == 0

    assert run.call_args.args[0].config == status.call_args.args[0].config == destroy.call_args.args[0].config
    assert destroy.call_args.kwargs["force"] is False



@pytest.mark.parametrize("command", ["plan", "status", "destroy"])
@pytest.mark.parametrize("flag, value", [("--provider", "fly"), ("-r", "lhr"),
                                         ("--project", "other"), ("--service-name", "other")])
def test_management_rejects_launch_target_flags_before_dispatch(capsys, command, flag, value):
    from praisonai_deploy.cli.features.deploy import DeployHandler, handle_deploy_command

    with patch.object(DeployHandler, f"handle_{command}") as manage:
        assert handle_deploy_command([command, flag, value]) == 1

    manage.assert_not_called()
    assert f"{command} uses the target from --file" in capsys.readouterr().out


@pytest.mark.parametrize("front_door", ["handler", "typer"])
@pytest.mark.parametrize("provider, yaml_region, launch_region", [
    ("fly", "ams", "lhr"), ("aws", "us-east-1", "us-west-2"),
])
def test_launch_reports_overridden_target_and_management_uses_yaml(
    tmp_path, capsys, front_door, provider, yaml_region, launch_region,
):
    from praisonai_deploy import Deploy
    from praisonai_deploy.cli.commands.deploy import app
    from praisonai_deploy.cli.features.deploy import handle_deploy_command
    from praisonai_deploy.models import DeployResult, DeployStatus, DestroyResult, ServiceState
    from typer.testing import CliRunner

    path = tmp_path / "agents.yaml"
    path.write_text(
        f"deploy: {{type: cloud, cloud: {{provider: {provider}, region: {yaml_region}, "
        "service_name: shop, image: 'shop:v3'}}\n", encoding="utf-8",
    )

    def invoke(command):
        if front_door == "typer":
            result = CliRunner().invoke(app, command)
            return result.exit_code, result.output
        code = handle_deploy_command(command)
        return code, capsys.readouterr().out

    with (
        patch.object(Deploy, "deploy", autospec=True,
                     return_value=DeployResult(success=True, message="Deployed")) as run,
        patch.object(Deploy, "status", autospec=True,
                     return_value=DeployStatus(state=ServiceState.RUNNING)) as status,
        patch.object(Deploy, "destroy", autospec=True,
                     return_value=DestroyResult(success=True, message="Destroyed")) as destroy,
    ):
        code, output = invoke([provider, str(path), "--region", launch_region])
        assert code == 0
        assert f"Configured target: {provider}/{launch_region}/shop" in output
        for manage in (["status"], ["destroy", "--yes"]):
            assert invoke([*manage, "--file", str(path), "--json"])[0] == 0
        assert invoke(["status", "--file", str(path), "--region", launch_region])[0] != 0

    assert run.call_args.args[0].config.cloud.region == launch_region
    assert status.call_args.args[0].config.cloud.region == yaml_region
    assert destroy.call_args.args[0].config.cloud.region == yaml_region
    assert status.call_count == 1


def test_build_deploy_config_from_args_api_yaml_wins_when_cli_unset():
    """API shortcut must honor deploy.api YAML when CLI flags are unset (None)."""
    from types import SimpleNamespace
    import yaml
    from praisonai_deploy.cli.features.deploy import _build_deploy_config_from_args
    from praisonai_deploy.models import DeployType

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({
            "deploy": {
                "type": "api",
                "api": {"host": "0.0.0.0", "port": 9000, "workers": 4},
            },
        }, f)
        yaml_path = f.name

    try:
        # Unset CLI flags => YAML values win.
        args = SimpleNamespace(type="api", file=yaml_path, host=None, port=None, workers=None)
        config = _build_deploy_config_from_args(args)
        assert config.type == DeployType.API
        assert config.api.host == "0.0.0.0"
        assert config.api.port == 9000
        assert config.api.workers == 4

        # Explicit CLI flag overrides YAML.
        args_override = SimpleNamespace(type="api", file=yaml_path, host="127.0.0.1", port=None, workers=None)
        config_override = _build_deploy_config_from_args(args_override)
        assert config_override.api.host == "127.0.0.1"
        assert config_override.api.port == 9000
    finally:
        os.unlink(yaml_path)


def test_build_deploy_config_from_args_cloud_yaml_wins_when_cli_unset():
    """Cloud shortcut must honor deploy.cloud YAML when CLI flags are unset (None)."""
    from types import SimpleNamespace
    import yaml
    from praisonai_deploy.cli.features.deploy import _build_deploy_config_from_args
    from praisonai_deploy.models import DeployType

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({
            "deploy": {
                "type": "cloud",
                "cloud": {
                    "provider": "gcp",
                    "region": "us-central1",
                    "service_name": "my-svc",
                    "project_id": "proj-123",
                },
            },
        }, f)
        yaml_path = f.name

    try:
        args = SimpleNamespace(
            type="cloud", provider="gcp", file=yaml_path,
            region=None, service_name=None, project_id=None,
            resource_group=None, subscription_id=None,
        )
        config = _build_deploy_config_from_args(args)
        assert config.type == DeployType.CLOUD
        assert config.cloud.region == "us-central1"
        assert config.cloud.service_name == "my-svc"
        assert config.cloud.project_id == "proj-123"
    finally:
        os.unlink(yaml_path)


def test_handle_deploy_command_compose_up_dispatch():
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_compose_up") as mock_up:
        code = handle_deploy_command(["compose", "up", "--file", "agents.yaml", "--stack-dir", "/tmp/stack"])
        assert code == 0
        mock_up.assert_called_once()
        args = mock_up.call_args[0][0]
        assert args.file == "agents.yaml"
        assert args.stack_dir == "/tmp/stack"


def test_handle_deploy_command_compose_down_volumes():
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_compose_down") as mock_down:
        code = handle_deploy_command(["compose", "down", "--volumes"])
        assert code == 0
        mock_down.assert_called_once()
        assert mock_down.call_args[0][0].volumes is True


def test_handle_deploy_command_compose_up_default_file():
    """`compose up` without --file must keep the default agents.yaml, not 'up'."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_compose_up") as mock_up:
        code = handle_deploy_command(["compose", "up"])
        assert code == 0
        mock_up.assert_called_once()
        assert mock_up.call_args[0][0].file == "agents.yaml"


def test_handle_deploy_command_compose_down_default_file():
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_compose_down") as mock_down:
        code = handle_deploy_command(["compose", "down"])
        assert code == 0
        mock_down.assert_called_once()
        assert mock_down.call_args[0][0].file == "agents.yaml"


def test_handle_deploy_command_region_short_flag():
    """`-r` must still map to region (not silently dropped by a duplicate key)."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_deploy") as mock_deploy:
        code = handle_deploy_command(["fly", "-r", "ams"])
        assert code == 0
        assert mock_deploy.call_args[0][0].region == "ams"


def test_handle_deploy_command_doctor_fly_provider_routed():
    """`doctor --provider fly` must reach the provider doctor, not 'Unknown provider'."""
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler._provider_doctor") as mock_pd:
        from praisonai_deploy.doctor import DoctorReport
        mock_pd.return_value = DoctorReport(checks=[])
        code = handle_deploy_command(["doctor", "--provider", "fly", "--json"])
        assert code == 0
        mock_pd.assert_called_once_with("fly")


def test_handle_deploy_command_create_dispatch():
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_create") as mock_create:
        code = handle_deploy_command(["create", "--template", "docker-api", "--dir", "/tmp/out"])
        assert code == 0
        mock_create.assert_called_once()
        args = mock_create.call_args[0][0]
        assert args.template == "docker-api"
        assert args.directory == "/tmp/out"


def test_handle_deploy_command_helm_dispatch():
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_helm") as mock_helm:
        code = handle_deploy_command([
            "helm", "--chart", "gateway", "--release", "gw", "--namespace", "prod", "--no-install",
        ])
        assert code == 0
        mock_helm.assert_called_once()
        args = mock_helm.call_args[0][0]
        assert args.chart == "gateway"
        assert args.release == "gw"
        assert args.namespace == "prod"
        assert args.install is False


def test_handle_deploy_command_fly_provider():
    from praisonai_deploy.cli.features.deploy import handle_deploy_command

    with patch("praisonai_deploy.cli.features.deploy.DeployHandler.handle_deploy") as mock_deploy:
        code = handle_deploy_command(["fly", "agents.yaml", "--region", "lhr"])
        assert code == 0
        mock_deploy.assert_called_once()
        args = mock_deploy.call_args[0][0]
        assert args.type == "cloud"
        assert args.provider == "fly"
        assert args.region == "lhr"


@pytest.mark.parametrize("success", [True, False])
def test_deploy_launch_json_output_contains_only_result(tmp_path, capsys, success):
    import json
    from praisonai_deploy import Deploy
    from praisonai_deploy.cli.features.deploy import handle_deploy_command
    from praisonai_deploy.models import DeployResult

    path = tmp_path / "agents.yaml"
    path.write_text("deploy: {type: docker, docker: {}}\n", encoding="utf-8")
    def deploy(*args, **kwargs):
        print("[docker] Building image")
        return DeployResult(success=success, message="Done")

    with patch.object(Deploy, "deploy", side_effect=deploy):
        handle_deploy_command(["run", "--file", str(path), "--json"])
    output = capsys.readouterr()
    assert json.loads(output.out)["success"] is success
    assert "[docker] Building image" in output.err
