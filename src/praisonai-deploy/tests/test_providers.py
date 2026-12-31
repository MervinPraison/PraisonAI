"""
Unit tests for cloud provider adapters.
"""
from unittest.mock import Mock, patch, MagicMock
import subprocess

import pytest

from praisonai_deploy.models import CloudConfig, CloudProvider


def test_base_provider_interface():
    """Test BaseProvider abstract interface."""
    from praisonai_deploy.providers.base import BaseProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    assert hasattr(BaseProvider, 'deploy')
    assert hasattr(BaseProvider, 'doctor')
    assert hasattr(BaseProvider, 'plan')


@patch('subprocess.run')
def test_aws_provider_doctor_success(mock_run):
    """Test AWS provider doctor check success."""
    from praisonai_deploy.providers.aws import AWSProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AWS,
        region="us-east-1",
        service_name="test-service"
    )
    
    mock_run.return_value = Mock(
        returncode=0,
        stdout='{"UserId": "test", "Account": "123456789012"}'
    )
    
    provider = AWSProvider(config)
    report = provider.doctor()
    
    assert report.total_checks > 0


@patch('subprocess.run')
def test_aws_provider_plan(mock_run):
    """Test AWS provider plan generation."""
    from praisonai_deploy.providers.aws import AWSProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AWS,
        region="us-east-1",
        service_name="test-service",
        cpu="256",
        memory="512"
    )
    
    provider = AWSProvider(config)
    plan = provider.plan()
    
    assert plan is not None
    assert "service_name" in plan
    assert plan["service_name"] == "test-service"
    assert plan["region"] == "us-east-1"


@patch('subprocess.run')
def test_aws_provider_deploy_success(mock_run):
    """Test AWS provider deploy success."""
    from praisonai_deploy.providers.aws import AWSProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AWS,
        region="us-east-1",
        service_name="test-service",
        image="test-image:latest"
    )
    
    mock_run.return_value = Mock(
        returncode=0,
        stdout='{"service": {"serviceArn": "arn:aws:ecs:us-east-1:123:service/test"}}'
    )
    
    provider = AWSProvider(config)
    result = provider.deploy()
    
    assert result.success is True


@patch('subprocess.run')
def test_aws_provider_deploy_failure(mock_run):
    """Test AWS provider deploy failure."""
    from praisonai_deploy.providers.aws import AWSProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AWS,
        region="us-east-1",
        service_name="test-service"
    )
    
    mock_run.side_effect = subprocess.CalledProcessError(1, 'aws')
    
    provider = AWSProvider(config)
    result = provider.deploy()
    
    assert result.success is False
    assert result.error is not None


@patch('subprocess.run')
def test_azure_provider_doctor_success(mock_run):
    """Test Azure provider doctor check success."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg"
    )
    
    mock_run.return_value = Mock(
        returncode=0,
        stdout='{"id": "sub-123", "state": "Enabled"}'
    )
    
    provider = AzureProvider(config)
    report = provider.doctor()
    
    assert report.total_checks > 0


@patch('subprocess.run')
def test_azure_provider_plan(mock_run):
    """Test Azure provider plan generation."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg"
    )
    
    provider = AzureProvider(config)
    plan = provider.plan()
    
    assert plan is not None
    assert "service_name" in plan
    assert plan["resource_group"] == "test-rg"


@patch('subprocess.run')
def test_azure_provider_deploy_success(mock_run):
    """Test Azure provider deploy success."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg",
        subscription_id="11111111-2222-3333-4444-555555555555",
        image="test-image:latest"
    )
    
    mock_run.return_value = Mock(
        returncode=0,
        stdout='{"properties": {"configuration": {"ingress": {"fqdn": "test.azurecontainerapps.io"}}}}'
    )
    
    provider = AzureProvider(config)
    result = provider.deploy()
    
    assert result.success is True
    # Every az invocation must target the configured subscription.
    for call in mock_run.call_args_list:
        argv = call.args[0]
        assert '--subscription' in argv
        assert config.subscription_id in argv


@pytest.mark.parametrize("size, cpu, memory", [
    ({}, "0.25", "0.5Gi"),                                     # the defaults
    ({"cpu": "0.5", "memory": "1024"}, "0.5", "1Gi"),          # MB, as documented
    ({"cpu": "0.5", "memory": "1.0"}, "0.5", "1Gi"),           # GiB, as in `deploy init`
    ({"cpu": "1", "memory": "2Gi"}, "1", "2Gi"),               # with its unit
    ({"cpu": "0.25", "memory": "512Mi"}, "0.25", "0.5Gi"),     # `az` takes only Gi
    ({"memory": "128Mi"}, "0.0625", "0.125Gi"),
    ({"cpu": "1", "memory": "2"}, "1", "2Gi"),
    ({"memory": "1024"}, "0.5", "1Gi"),                        # one alone: 2 GiB per core
    ({"cpu": "1"}, "1", "2Gi"),
    ({"cpu": None, "memory": "3Gi"}, "1.5", "3Gi"),
])
@patch('subprocess.run')
def test_azure_gets_cpu_and_memory_in_its_own_units(mock_run, size, cpu, memory):
    """`az` counts in cores and GiB: the default memory asked for 512 GiB."""
    from praisonai_deploy.providers.azure import AzureProvider

    # A failed create makes the provider try an update, so both commands are seen.
    mock_run.side_effect = lambda cmd, **kwargs: Mock(
        returncode=1, stdout="", stderr=f"{cmd[2]} was refused")
    provider = AzureProvider(CloudConfig(
        provider=CloudProvider.AZURE, region="eastus", service_name="svc",
        resource_group="rg", subscription_id="sub", **size))
    error = provider.deploy().error
    assert "create was refused" in error and "update was refused" in error
    commands = [call.args[0] for call in mock_run.call_args_list if "--image" in call.args[0]]
    assert [c[2] for c in commands] == ["create", "update"]
    for command in commands:
        assert command[command.index("--cpu") + 1] == cpu
        assert command[command.index("--memory") + 1] == memory
    assert (provider.plan()["cpu"], provider.plan()["memory"]) == (cpu, memory)


@pytest.mark.parametrize("size, expected", [
    ({"cpu": "1"}, ("1", "2Gi")),
    ({"memory": "3Gi"}, ("1.5", "3Gi")),
    ({"memory": "2"}, ("1", "2Gi")),
    ({"cpu": None, "memory": None}, (None, None)),
])
def test_azure_round_trip_preserves_size_inference(size, expected):
    from praisonai_deploy.providers.azure import AzureProvider

    config = CloudConfig(provider=CloudProvider.AZURE, region="eastus", service_name="svc", **size)
    for candidate in (config, CloudConfig.model_validate(config.model_dump())):
        plan = AzureProvider(candidate).plan()
        assert (plan["cpu"], plan["memory"]) == expected


@patch('subprocess.run')
def test_azure_provider_deploy_requires_subscription(mock_run):
    """Azure deploy fails fast when subscription_id is not configured."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider

    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg",
        image="test-image:latest"
    )

    provider = AzureProvider(config)
    result = provider.deploy()

    assert result.success is False
    mock_run.assert_not_called()


@patch('subprocess.run')
def test_azure_provider_deploy_failure(mock_run):
    """Test Azure provider deploy failure."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg",
        subscription_id="11111111-2222-3333-4444-555555555555"
    )
    
    mock_run.side_effect = subprocess.CalledProcessError(1, 'az')
    
    provider = AzureProvider(config)
    result = provider.deploy()
    
    assert result.success is False
    mock_run.assert_called()


@patch('subprocess.run')
def test_azure_provider_status_requires_subscription(mock_run):
    """Azure status fails fast when subscription_id is not configured."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider, ServiceState

    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg"
    )

    provider = AzureProvider(config)
    status = provider.status()

    assert status.state == ServiceState.UNKNOWN
    mock_run.assert_not_called()


@patch('subprocess.run')
def test_azure_provider_destroy_requires_subscription(mock_run):
    """Azure destroy fails fast when subscription_id is not configured."""
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider

    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test-service",
        resource_group="test-rg"
    )

    provider = AzureProvider(config)
    result = provider.destroy()

    assert result.success is False
    mock_run.assert_not_called()


@patch('subprocess.run')
def test_gcp_provider_doctor_success(mock_run):
    """Test GCP provider doctor check success."""
    from praisonai_deploy.providers.gcp import GCPProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.GCP,
        region="us-central1",
        service_name="test-service",
        project_id="test-project"
    )
    
    mock_run.return_value = Mock(
        returncode=0,
        stdout="test-project"
    )
    
    provider = GCPProvider(config)
    report = provider.doctor()
    
    assert report.total_checks > 0


@patch('subprocess.run')
def test_gcp_provider_plan(mock_run):
    """Test GCP provider plan generation."""
    from praisonai_deploy.providers.gcp import GCPProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.GCP,
        region="us-central1",
        service_name="test-service",
        project_id="test-project"
    )
    
    provider = GCPProvider(config)
    plan = provider.plan()
    
    assert plan is not None
    assert "service_name" in plan
    assert plan["project_id"] == "test-project"


@patch('subprocess.run')
def test_gcp_provider_deploy_success(mock_run):
    """Test GCP provider deploy success."""
    from praisonai_deploy.providers.gcp import GCPProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.GCP,
        region="us-central1",
        service_name="test-service",
        project_id="test-project",
        image="test-image:latest"
    )
    
    mock_run.return_value = Mock(
        returncode=0,
        stdout='{"status": {"url": "https://test-service-abc123.run.app"}}'
    )
    
    provider = GCPProvider(config)
    result = provider.deploy()
    
    assert result.success is True
    assert "run.app" in result.url


@patch('subprocess.run')
def test_gcp_provider_deploy_failure(mock_run):
    """Test GCP provider deploy failure."""
    from praisonai_deploy.providers.gcp import GCPProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.GCP,
        region="us-central1",
        service_name="test-service",
        project_id="test-project"
    )
    
    mock_run.side_effect = subprocess.CalledProcessError(1, 'gcloud')
    
    provider = GCPProvider(config)
    result = provider.deploy()
    
    assert result.success is False


def test_get_provider_aws():
    """Test getting AWS provider."""
    from praisonai_deploy.providers import get_provider
    from praisonai_deploy.providers.aws import AWSProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AWS,
        region="us-east-1",
        service_name="test"
    )
    
    provider = get_provider(config)
    assert isinstance(provider, AWSProvider)


def test_get_provider_azure():
    """Test getting Azure provider."""
    from praisonai_deploy.providers import get_provider
    from praisonai_deploy.providers.azure import AzureProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.AZURE,
        region="eastus",
        service_name="test",
        resource_group="test-rg"
    )
    
    provider = get_provider(config)
    assert isinstance(provider, AzureProvider)


def test_get_provider_gcp():
    """Test getting GCP provider."""
    from praisonai_deploy.providers import get_provider
    from praisonai_deploy.providers.gcp import GCPProvider
    from praisonai_deploy.models import CloudConfig, CloudProvider
    
    config = CloudConfig(
        provider=CloudProvider.GCP,
        region="us-central1",
        service_name="test",
        project_id="test-project"
    )
    
    provider = get_provider(config)
    assert isinstance(provider, GCPProvider)


def _fly(env_vars=None):
    from praisonai_deploy.models import CloudConfig
    from praisonai_deploy.providers.fly import FlyProvider

    return FlyProvider(CloudConfig(
        provider="fly", region="", service_name="demo", env_vars=env_vars or {}))


@pytest.mark.parametrize("name, page", [
    ("fly", "https://fly.io/docs/flyctl/install/"),
    ("railway", "https://docs.railway.com/cli"),
    ("render", "https://render.com/docs/cli"),
])
@patch('subprocess.run', side_effect=FileNotFoundError)
def test_missing_cli_names_its_own_install_page(mock_run, name, page):
    from praisonai_deploy.models import CloudConfig
    from praisonai_deploy.providers.fly import FlyProvider
    from praisonai_deploy.providers.railway import RailwayProvider
    from praisonai_deploy.providers.render import RenderProvider

    provider = {"fly": FlyProvider, "railway": RailwayProvider, "render": RenderProvider}[name]
    config = CloudConfig(provider=name, region="", service_name="demo")
    check = provider(config).doctor().checks[0]
    assert check.passed is False
    assert page in check.fix_suggestion


@patch('subprocess.run', return_value=Mock(returncode=0, stdout="", stderr=""))
def test_cli_that_prints_no_version_passes(mock_run):
    check = _fly().doctor().checks[0]
    assert (check.passed, check.message) == (True, "flyctl")


@pytest.mark.parametrize("force", [False, True])
@patch('subprocess.run', return_value=Mock(returncode=0, stdout="", stderr=""))
def test_fly_destroy_does_not_wait_for_an_answer(mock_run, force):
    result = _fly().destroy(force=force)
    assert result.success is True
    assert mock_run.call_args.args[0] == ["flyctl", "apps", "destroy", "demo", "--yes"]
