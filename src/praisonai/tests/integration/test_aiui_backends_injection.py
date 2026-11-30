"""Cross-repo test — wrapper build_host_app + aiui backend injection."""

from __future__ import annotations

import pytest

pytest.importorskip("praisonaiui")


@pytest.fixture
def host_app(monkeypatch):
    from praisonai.integration import host_app

    monkeypatch.delenv("PRAISONAI_HOST_LEGACY", raising=False)
    host_app.reset_configuration()
    yield host_app
    host_app.reset_configuration()


def test_build_host_injects_backends(host_app):
    import praisonaiui.backends as backends

    app = host_app.build_host_app(pages=["chat"], no_context=True)
    assert app is not None
    registered = backends.list_backends()
    assert "hooks" in registered
    assert "workflows" in registered
