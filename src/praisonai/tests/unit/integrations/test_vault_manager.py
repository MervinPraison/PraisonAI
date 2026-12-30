"""VaultManager sends what the anthropic SDK accepts."""

from types import SimpleNamespace

import pytest

from praisonai.integrations.managed_agents import VaultManager

BEARER = {"type": "static_bearer", "mcp_server_url": "https://mcp.example.com", "token": "t"}


class FakeCredentials:
    def __init__(self, fail=False):
        self.fail = fail
        self.created = []

    # Same keywords as anthropic.resources.beta.vaults.Credentials.create
    def create(self, vault_id, *, auth, display_name=None, metadata=None):
        if self.fail:
            raise RuntimeError("invalid credential")
        self.created.append((vault_id, auth, display_name))


class FakeVaults:
    def __init__(self, fail=False):
        self.credentials = FakeCredentials(fail)
        self.items = {}

    # Same keywords as anthropic.resources.beta.vaults.Vaults.create
    def create(self, *, display_name, metadata=None):
        vault = SimpleNamespace(
            id=f"vlt_{len(self.items) + 1}", display_name=display_name,
            metadata=metadata, created_at="c", updated_at="u",
        )
        self.items[vault.id] = vault
        return vault

    def list(self, **kwargs):
        return SimpleNamespace(data=list(self.items.values()))

    def retrieve(self, vault_id):
        return self.items[vault_id]

    def delete(self, vault_id):
        del self.items[vault_id]


def make(fail=False):
    vaults = FakeVaults(fail)
    return VaultManager(SimpleNamespace(beta=SimpleNamespace(vaults=vaults))), vaults


def test_create_makes_a_vault_with_one_credential():
    manager, vaults = make()
    vault_id = manager.create("github", BEARER, name="github-prod")
    assert vaults.credentials.created == [(vault_id, BEARER, "github-prod")]
    assert manager.list() == [
        {"id": vault_id, "provider": "github", "name": "github-prod", "created_at": "c"}
    ]
    assert manager.retrieve(vault_id)["updated_at"] == "u"


def test_the_provider_is_the_default_name():
    manager, _ = make()
    assert manager.retrieve(manager.create("slack", BEARER))["name"] == "slack"


def test_a_refused_credential_leaves_no_empty_vault():
    manager, vaults = make(fail=True)
    with pytest.raises(RuntimeError, match="invalid credential"):
        manager.create("github", BEARER)
    assert vaults.items == {}


def test_a_credential_without_type_is_refused_before_any_call():
    manager, vaults = make()
    with pytest.raises(ValueError, match="type"):
        manager.create("github", {"access_token": "t"})
    assert vaults.items == {}
