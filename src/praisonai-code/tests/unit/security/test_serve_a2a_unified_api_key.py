"""serve a2a / serve unified: --api-key is accepted and reaches the server.

On a public bind both servers refuse to start without a key and tell the user
to pass --api-key, so the Typer commands must declare and forward it.
"""

from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
from starlette.testclient import TestClient
from typer.testing import CliRunner

from praisonai_code.cli.commands.serve import app as serve_app

# Not a public path on either server: without the key the middleware answers
# 401; with it the request reaches routing and gets 404.
PROTECTED = "/no-such-route"


@pytest.fixture(autouse=True)
def _no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("PRAISONAI_SERVE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agents.yaml").write_text("roles: {}\n", encoding="utf-8")


def _serve(*args):
    with patch("uvicorn.run") as run:
        res = CliRunner().invoke(serve_app, list(args))
    return res, run


@pytest.mark.parametrize("command", ["a2a", "unified"])
def test_public_bind_with_api_key_starts(command):
    res, run = _serve(command, "--host", "0.0.0.0", "--api-key", "k")
    assert res.exit_code == 0, res.output
    run.assert_called_once()
    assert run.call_args.kwargs["host"] == "0.0.0.0"


@pytest.mark.parametrize("command", ["a2a", "unified"])
def test_public_bind_without_api_key_still_refuses(command):
    res, run = _serve(command, "--host", "0.0.0.0")
    assert res.exit_code != 0
    run.assert_not_called()


@pytest.mark.parametrize("command", ["a2a", "unified"])
def test_api_key_starting_with_dashes_is_forwarded_intact(command):
    res, run = _serve(command, "--host", "0.0.0.0", "--api-key=--k")
    assert res.exit_code == 0, res.output
    run.assert_called_once()


@pytest.mark.parametrize("command", ["a2a", "unified"])
@pytest.mark.parametrize("key", ["s3cret", "--s3cret"])
def test_served_app_enforces_the_given_key(command, key):
    res, run = _serve(command, "--host", "0.0.0.0", f"--api-key={key}")
    assert res.exit_code == 0, res.output
    client = TestClient(run.call_args.args[0])

    assert client.get(PROTECTED).status_code == 401
    assert client.get(PROTECTED, headers={"Authorization": "Bearer other"}).status_code == 401
    assert client.get(PROTECTED, headers={"Authorization": f"Bearer {key}"}).status_code == 404
    assert client.get(PROTECTED, headers={"X-API-Key": key}).status_code == 404
