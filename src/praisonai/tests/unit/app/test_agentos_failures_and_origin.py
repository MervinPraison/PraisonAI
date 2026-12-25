"""AgentOS: what a client learns of a failure, and who a keyless local server answers."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from praisonai.app import AgentOS

CAUSE = "cause: /srv/app/settings.py"


def _fail(message, **kwargs):
    raise RuntimeError(CAUSE)


def _app(**kwargs):
    failing = SimpleNamespace(name="x", start=_fail)
    return AgentOS(
        agents=[SimpleNamespace(name="ok", chat=lambda m: "hello"), SimpleNamespace(name="bad", chat=_fail)],
        teams=[failing], flows=[failing], **kwargs,
    )


@pytest.mark.parametrize("path, status", [
    ("/api/chat", 500), ("/api/teams/x/run", 500), ("/api/flows/x/run", 500), ("/api/chat/stream", 200),
])
def test_the_cause_of_a_failure_stays_in_the_log(caplog, path, status):
    client = TestClient(_app().get_app())
    response = client.post(path, json={"message": "hi", "agent_name": "bad"})
    assert response.status_code == status
    assert CAUSE not in response.text and "failed (error id " in response.text
    # The id leads from the answer to the cause.
    error_id = response.text.split("error id ")[1][:32]
    assert error_id in caplog.text and CAUSE in caplog.text


def test_the_cause_of_a_failed_websocket_turn_stays_in_the_log(caplog):
    with TestClient(_app().get_app()).websocket_connect("/api/chat/stream") as ws:
        ws.send_json({"message": "hi", "agent_name": "bad"})
        error = ws.receive_json()["error"]
    assert CAUSE not in error and "failed (error id " in error
    assert CAUSE in caplog.text
