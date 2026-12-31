"""Both agent card paths answer without a key, and name an address a client can reach."""
import pytest

from praisonai.cli.features.serve import ServeHandler


@pytest.mark.parametrize("build", ["_create_unified_app", "_create_a2a_app"])
def test_the_card_is_public_and_reachable(build, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    agents = tmp_path / "agents.yaml"
    agents.write_text("framework: praisonai\ntopic: t\nroles: {}\n", encoding="utf-8")
    app = getattr(ServeHandler(), build)(
        {"host": "0.0.0.0", "port": 8000, "file": str(agents), "api_key": "secret"})
    client = TestClient(app, base_url="http://example.org:8000")

    cards = [client.get(f"/.well-known/{name}.json") for name in ("agent-card", "agent")]
    assert [card.status_code for card in cards] == [200, 200]
    assert cards[0].json() == cards[1].json()
    assert "http://example.org:8000/a2a" in str(cards[0].json())
