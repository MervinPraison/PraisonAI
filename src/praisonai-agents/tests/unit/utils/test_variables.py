import pytest

from praisonaiagents.utils.variables import (
    DynamicVariableProvider,
    VariableProviderRegistry,
)


class FixedProvider(DynamicVariableProvider):
    def __init__(self, value):
        self._value = value

    def get_value(self):
        return self._value


def test_overwrite_builtin_provider_with_callable():
    registry = VariableProviderRegistry()

    registry.register("today", lambda: "2026-01-01", overwrite=True)

    assert registry.resolve("today") == "2026-01-01"
    assert registry.list_providers().count("today") == 1
    assert registry.unregister("today") is True
    assert registry.has("today") is False
    assert registry.resolve("today") is None


def test_overwrite_callable_with_provider_instance():
    registry = VariableProviderRegistry()
    registry.register("env", lambda: "from-func")

    registry.register("env", FixedProvider("from-provider"), overwrite=True)

    assert registry.resolve("env") == "from-provider"
    assert registry.list_providers().count("env") == 1
    assert registry.unregister("env") is True
    assert registry.has("env") is False
    assert registry.resolve("env") is None


def test_overwrite_with_invalid_provider_keeps_existing():
    registry = VariableProviderRegistry()
    registry.register("custom", lambda: "original")

    with pytest.raises(TypeError):
        registry.register("custom", 123, overwrite=True)

    assert registry.has("custom") is True
    assert registry.resolve("custom") == "original"


def test_register_duplicate_without_overwrite_raises():
    registry = VariableProviderRegistry()
    registry.register("custom", lambda: "original")

    with pytest.raises(ValueError):
        registry.register("today", lambda: "2026-01-01")

    with pytest.raises(ValueError):
        registry.register("custom", FixedProvider("new"))
