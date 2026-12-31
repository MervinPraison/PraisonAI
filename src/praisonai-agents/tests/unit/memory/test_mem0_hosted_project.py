"""A hosted mem0 client that takes no organisation or project says so."""
import sys
import types

import pytest

from praisonaiagents.memory.adapters.factories import create_mem0_memory_adapter


class _ClientTwo:
    def __init__(self, api_key=None):
        self.api_key = api_key


class _ClientOne:
    def __init__(self, api_key=None, host=None, org_id=None, project_id=None):
        self.scope = (org_id, project_id)


def _mem0(monkeypatch, client):
    module = types.ModuleType("mem0")
    module.MemoryClient = client
    monkeypatch.setitem(sys.modules, "mem0", module)


@pytest.mark.parametrize("settings", [{"org_id": "o", "project_id": "p"}, {"org_id": "o"}, {"project_id": "p"}])
def test_a_client_without_projects_refuses_them(monkeypatch, settings):
    _mem0(monkeypatch, _ClientTwo)
    with pytest.raises(ValueError, match="API key of that project"):
        create_mem0_memory_adapter(config={"api_key": "k", **settings})


def test_a_client_without_projects_still_starts_without_them(monkeypatch):
    _mem0(monkeypatch, _ClientTwo)
    assert create_mem0_memory_adapter(config={"api_key": "k"}).mem0_client.api_key == "k"


def test_a_client_with_projects_is_given_them(monkeypatch):
    _mem0(monkeypatch, _ClientOne)
    adapter = create_mem0_memory_adapter(config={"api_key": "k", "org_id": "o", "project_id": "p"})
    assert adapter.mem0_client.scope == ("o", "p")
