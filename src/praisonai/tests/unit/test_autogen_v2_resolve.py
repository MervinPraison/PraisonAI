"""An explicitly selected AutoGen v0.2 adapter must resolve to itself.

Variant selection belongs to ``AutoGenFamilyAdapter`` (the ``"autogen"``
router). The concrete ``autogen_v2`` adapter used to re-run its own copy of
that logic, so ambient ``AUTOGEN_VERSION`` could raise or re-route an explicit
``autogen_v2`` selection.
"""

import pytest

from praisonai.framework_adapters.autogen_adapter import AutoGenAdapter


class _RegistryWithAvailableV4:
    """Registry that would hand out a runnable v0.4 adapter if consulted."""

    def list_names(self):
        return ["autogen_v2", "autogen_v4"]

    def is_available(self, name):
        return True

    def create(self, name):  # pragma: no cover - must not be reached
        raise AssertionError(f"autogen_v2.resolve() consulted the registry for {name!r}")


@pytest.mark.parametrize("env_version", ["auto", "v0.2", "v0.4", "ag2"])
def test_autogen_v2_resolve_returns_self_regardless_of_env(monkeypatch, env_version):
    monkeypatch.setenv("AUTOGEN_VERSION", env_version)
    adapter = AutoGenAdapter()
    adapter._owning_registry = _RegistryWithAvailableV4()

    assert adapter.resolve(config={}) is adapter


def test_autogen_v2_resolve_ignores_config_version_pin(monkeypatch):
    monkeypatch.delenv("AUTOGEN_VERSION", raising=False)
    adapter = AutoGenAdapter()
    adapter._owning_registry = _RegistryWithAvailableV4()

    assert adapter.resolve(config={"autogen_version": "v0.4"}) is adapter
