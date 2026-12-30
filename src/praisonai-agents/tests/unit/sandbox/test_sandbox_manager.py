"""
Unit tests for SandboxManager.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from praisonaiagents.sandbox._sandbox_bridge import _package_installed
from praisonaiagents.sandbox.manager import SandboxManager
from praisonaiagents.sandbox.config import SandboxConfig
from praisonaiagents.sandbox.protocols import SandboxResult, SandboxStatus


class TestSandboxManager:
    """Test SandboxManager functionality."""

    def test_init_default_config(self):
        manager = SandboxManager()
        assert manager.config is not None
        assert manager.config.sandbox_type == "subprocess"

    def test_init_with_config(self):
        config = SandboxConfig.docker("python:3.11")
        manager = SandboxManager(config)
        assert manager.config == config

    @patch('praisonaiagents.sandbox.manager.SandboxManager._create_sandbox')
    async def test_context_manager(self, mock_create_sandbox):
        mock_sandbox = AsyncMock()
        mock_create_sandbox.return_value = mock_sandbox

        manager = SandboxManager()

        async with manager as sandbox:
            assert sandbox == mock_sandbox
            mock_create_sandbox.assert_called_once()

        mock_sandbox.stop.assert_called_once()
        mock_sandbox.cleanup.assert_called_once()

    @patch('praisonaiagents.sandbox.manager.SandboxManager._create_sandbox')
    async def test_context_manager_cleanup_error(self, mock_create_sandbox):
        mock_sandbox = AsyncMock()
        mock_sandbox.stop.side_effect = Exception("Stop failed")
        mock_create_sandbox.return_value = mock_sandbox

        manager = SandboxManager()

        async with manager as sandbox:
            assert sandbox == mock_sandbox

        mock_sandbox.stop.assert_called_once()
        mock_sandbox.cleanup.assert_not_called()

    @patch('praisonaiagents.sandbox.manager.SandboxManager._create_sandbox')
    async def test_run_code_convenience_method(self, mock_create_sandbox):
        mock_sandbox = AsyncMock()
        mock_result = SandboxResult(status=SandboxStatus.COMPLETED, stdout="output")
        mock_sandbox.execute.return_value = mock_result
        mock_create_sandbox.return_value = mock_sandbox

        manager = SandboxManager()
        result = await manager.run_code("print('hello')", language="python")

        assert result == mock_result
        mock_sandbox.execute.assert_called_once_with("print('hello')", language="python")

    async def test_create_sandbox_subprocess(self):
        config = SandboxConfig.subprocess()
        manager = SandboxManager(config)

        mock_instance = AsyncMock()
        mock_instance.start = AsyncMock()
        mock_cls = Mock(return_value=mock_instance)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            return_value=mock_cls,
        ):
            sandbox = await manager._create_sandbox()

        mock_cls.assert_called_once_with(config=config)
        mock_instance.start.assert_called_once()
        assert sandbox is mock_instance

    async def test_create_sandbox_docker(self):
        config = SandboxConfig.docker("python:3.11")
        manager = SandboxManager(config)

        mock_instance = AsyncMock()
        mock_instance.start = AsyncMock()
        mock_cls = Mock(return_value=mock_instance)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            return_value=mock_cls,
        ):
            sandbox = await manager._create_sandbox()

        mock_cls.assert_called_once_with(config=config, image="python:3.11")
        assert sandbox is mock_instance

    async def test_create_sandbox_e2b(self):
        config = SandboxConfig.e2b()
        manager = SandboxManager(config)

        mock_instance = AsyncMock()
        mock_instance.start = AsyncMock()
        mock_cls = Mock(return_value=mock_instance)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            return_value=mock_cls,
        ):
            sandbox = await manager._create_sandbox()

        mock_cls.assert_called_once_with(config=config)
        assert sandbox is mock_instance

    async def test_create_sandbox_unknown_type(self):
        config = SandboxConfig(sandbox_type="totally_unknown_backend")
        manager = SandboxManager(config)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            side_effect=ValueError("Unknown plugin"),
        ):
            with pytest.raises(ValueError, match="Unknown sandbox type"):
                await manager._create_sandbox()

    async def test_create_sandbox_registry_plugin(self):
        config = SandboxConfig.capsule()
        manager = SandboxManager(config)

        mock_instance = AsyncMock()
        mock_instance.start = AsyncMock()
        mock_cls = Mock(return_value=mock_instance)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            return_value=mock_cls,
        ) as mock_resolve:
            sandbox = await manager._create_sandbox()

        mock_resolve.assert_called_once_with("capsule")
        mock_cls.assert_called_once_with(config=config)
        mock_instance.start.assert_called_once()
        assert sandbox is mock_instance

    async def test_create_sandbox_registry_import_error(self):
        config = SandboxConfig(sandbox_type="totally_unknown_backend")
        manager = SandboxManager(config)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            side_effect=ImportError("No module named 'praisonai_sandbox'"),
        ):
            with pytest.raises(ImportError):
                await manager._create_sandbox()

    def test_config_capsule_factory(self):
        config = SandboxConfig.capsule()
        assert config.sandbox_type == "capsule"
        assert config.security_policy.allow_network is False

    async def test_create_sandbox_unavailable(self):
        config = SandboxConfig.docker("python:3.11")
        manager = SandboxManager(config)

        mock_instance = Mock()
        mock_instance.is_available = False
        mock_cls = Mock(return_value=mock_instance)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            return_value=mock_cls,
        ):
            with pytest.raises(RuntimeError, match="not available"):
                await manager._create_sandbox()

    async def test_create_sandbox_import_error(self):
        config = SandboxConfig.e2b()
        manager = SandboxManager(config)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            side_effect=ImportError("Module not found"),
        ):
            with pytest.raises(ImportError, match="praisonai-sandbox"):
                await manager._create_sandbox()

    def test_get_available_types(self):
        manager = SandboxManager()

        mock_registry = Mock()
        mock_registry.list_names.return_value = ["subprocess", "docker"]

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.get_sandbox_registry',
        ) as mock_get_registry:
            mock_get_registry.return_value.default.return_value = mock_registry
            available = manager.get_available_types()

        assert "subprocess" in available
        assert "docker" in available
        assert isinstance(available["subprocess"], dict)

    async def test_create_sandbox_native_alias(self):
        config = SandboxConfig(sandbox_type="native")
        manager = SandboxManager(config)

        mock_instance = AsyncMock()
        mock_instance.start = AsyncMock()
        mock_cls = Mock(return_value=mock_instance)

        with patch(
            'praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class',
            return_value=mock_cls,
        ) as mock_resolve:
            await manager._create_sandbox()

        mock_resolve.assert_called_once_with("sandlock")


class TestSetupHints:
    """An unavailable backend names the thing that is missing."""

    BRIDGE = "praisonaiagents.sandbox._sandbox_bridge"

    @pytest.fixture(autouse=True)
    def machine(self, monkeypatch):
        """Everything installed, nothing configured, whatever this machine has."""
        monkeypatch.setattr(f"{self.BRIDGE}.sandbox_package_available", lambda: True)
        monkeypatch.setattr(f"{self.BRIDGE}._package_installed", lambda name: True)
        for key in ("E2B_API_KEY", "NOVITA_API_KEY", "DAYTONA_API_KEY"):
            monkeypatch.delenv(key, raising=False)

    @staticmethod
    def hint(name):
        from praisonaiagents.sandbox._sandbox_bridge import sandbox_setup_hint

        return sandbox_setup_hint(name)

    @pytest.mark.parametrize("name, package", [
        ("e2b", "e2b_code_interpreter"),
        ("novita", "novita_sandbox"),
        ("daytona", "daytona_sdk"),
        ("modal", "modal"),
        ("ssh", "asyncssh"),
        ("sandlock", "sandlock"),
    ])
    def test_missing_package(self, monkeypatch, name, package):
        monkeypatch.setattr(
            f"{self.BRIDGE}._package_installed", lambda asked: asked != package
        )
        assert self.hint(name) == f'pip install "praisonai-sandbox[{name}]"'

    @pytest.mark.parametrize("name, key", [
        ("e2b", "E2B_API_KEY"),
        ("novita", "NOVITA_API_KEY"),
        ("daytona", "DAYTONA_API_KEY"),
    ])
    def test_missing_or_blank_key(self, monkeypatch, name, key):
        assert self.hint(name) == f"set {key}"
        monkeypatch.setenv(key, "  ")
        assert self.hint(name) == f"set {key}"
        monkeypatch.setenv(key, "secret-value")
        assert self.hint(name) == f'pip install "praisonai-sandbox[{name}]"'

    @pytest.mark.parametrize("path, expected", [
        (None, "install Docker"),
        ("/usr/bin/docker", "start Docker (check with: docker info)"),
    ])
    def test_docker(self, monkeypatch, path, expected):
        monkeypatch.setattr("shutil.which", lambda name: path)
        assert self.hint("docker") == expected

    def test_sandlock_without_landlock(self):
        assert self.hint("sandlock") == (
            "needs Linux with Landlock support, run from a project folder (not / or home)"
        )

    def test_plugin_backend(self, monkeypatch):
        assert self.hint("boxd") == "see the setup notes of the plugin that provides it"
        monkeypatch.setattr(f"{self.BRIDGE}.sandbox_package_available", lambda: False)
        assert self.hint("boxd") == (
            "Install sandbox backends: pip install praisonai-sandbox"
        )

    def test_package_check_does_not_import(self, monkeypatch, tmp_path):
        import importlib
        import sys

        (tmp_path / "fake_backend_sdk.py").write_text("raise RuntimeError('imported')")
        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()

        assert _package_installed("fake_backend_sdk") is True
        assert "fake_backend_sdk" not in sys.modules
        assert _package_installed("no_such_backend_sdk") is False

    def available_types(self, classes):
        registry = Mock()
        registry.list_names.return_value = list(classes)
        registry.resolve.side_effect = classes.__getitem__
        with patch(f"{self.BRIDGE}.get_sandbox_registry") as get_registry:
            get_registry.return_value.default.return_value = registry
            return SandboxManager().get_available_types()

    def test_ssh_is_available_and_says_it_needs_a_host(self, monkeypatch):
        class SSHSandbox:
            def __init__(self, host, user="root"):
                raise AssertionError("must not be built without a host")

        row = self.available_types({"ssh": SSHSandbox})["ssh"]
        assert row["available"] is True
        assert row["requires"] == ["needs host: pass SSHSandbox(host=...) in Python"]

        monkeypatch.setattr(f"{self.BRIDGE}._package_installed", lambda name: False)
        row = self.available_types({"ssh": SSHSandbox})["ssh"]
        assert row["available"] is False
        assert row["requires"] == ['pip install "praisonai-sandbox[ssh]"']

    def test_types_report_the_missing_key_and_the_plugin(self):
        class Unavailable:
            is_available = False

        class PluginWithRequiredArgument:
            def __init__(self, token):
                pass

        types = self.available_types({
            "e2b": Unavailable,
            "boxd": Unavailable,
            "capsule": PluginWithRequiredArgument,
        })
        assert types["e2b"]["requires"] == ["set E2B_API_KEY"]
        for name in ("boxd", "capsule"):
            assert types[name]["available"] is False
            assert types[name]["requires"] == [
                "see the setup notes of the plugin that provides it"
            ]

    async def test_create_sandbox_error_names_the_missing_key(self):
        mock_cls = Mock(return_value=Mock(is_available=False))
        with patch(f"{self.BRIDGE}.resolve_sandbox_class", return_value=mock_cls):
            with pytest.raises(RuntimeError, match="not available. set E2B_API_KEY"):
                await SandboxManager(SandboxConfig.e2b())._create_sandbox()


class TestConstructorIntrospection:
    """SandboxManager passed config= to every backend, including the two that
    do not accept it -- so ssh and modal raised "unexpected keyword argument
    'config'" before the sandbox was ever built."""

    @pytest.mark.asyncio
    async def test_a_backend_that_takes_no_config_is_not_handed_one(self):
        """Every built-in backend takes one by now; a plugin's need not."""
        from praisonaiagents.sandbox import SandboxConfig, SandboxManager

        class NoConfig:
            is_available = True

            def __init__(self, gpu=None):
                self.started = False

            async def start(self):
                self.started = True

        with patch("praisonaiagents.sandbox._sandbox_bridge.resolve_sandbox_class", return_value=NoConfig):
            sandbox = await SandboxManager(SandboxConfig(sandbox_type="plugin"))._create_sandbox()

        assert sandbox.started

    @pytest.mark.asyncio
    async def test_a_missing_required_argument_says_what_to_build(self):
        """SSH needs a host, which a SandboxConfig cannot carry. Say that,
        rather than raising TypeError from deep inside the constructor."""
        from praisonaiagents.sandbox import SandboxConfig, SandboxManager

        with pytest.raises(TypeError) as exc:
            await SandboxManager(SandboxConfig(sandbox_type="ssh"))._create_sandbox()

        message = str(exc.value)
        assert "host" in message
        assert "SSHSandbox" in message
        assert "unexpected keyword" not in message, "the raw TypeError leaked through"

    @pytest.mark.asyncio
    async def test_a_backend_that_takes_config_still_receives_it(self):
        from praisonaiagents.sandbox import SandboxConfig, SandboxManager

        config = SandboxConfig(sandbox_type="subprocess")
        sandbox = await SandboxManager(config)._create_sandbox()
        try:
            assert sandbox.config is config
        finally:
            await sandbox.stop()
