"""The seven core SDK scenarios a release must not break (issue #5780).

Core Tests runs this file and the automatic release waits for Core Tests, so each
test is named after its scenario. The model is the local stub server of
test_chat_path_contract: no key, no network. The AG-UI scenario needs FastAPI, an
optional dependency, and is skipped where that is not installed.
"""

import json
import re

import pytest
from pydantic import BaseModel

import praisonaiagents
from tests.unit.contract import test_chat_path_contract as contract

stub = contract.stub  # the fixture: local server, temporary cwd and PRAISONAI_HOME

FACT = "codename ORANGE-PANDA"


class City(BaseModel):
    name: str
    population: int


def _first_request_of_a_new_agent(stub, memory):
    """What the model is sent when a new agent with ``memory`` is asked for the fact."""
    contract.REQUESTS.clear()
    # The question shares the word "codename" with the fact: SQLite recall matches words.
    assert contract._agent("openai_client", stub, memory=memory).chat("What is the codename?") == "hello"
    return json.dumps(contract.REQUESTS[0][1]["messages"])


def test_agent_chat_minimal(stub):
    assert contract._agent("openai_client", stub).chat("go") == "hello"


def test_structured_output_pydantic(stub, monkeypatch):
    answer = '{"name": "Paris", "population": 2100000}'
    monkeypatch.setattr(contract, "_chat_reply", lambda req: ({"role": "assistant", "content": answer}, "stop"))

    result = contract._agent("openai_client", stub).chat("go", output_pydantic=City)

    assert isinstance(result, City), f"got {type(result).__name__}: {result!r}"
    assert result == City(name="Paris", population=2100000)
    # The stub always answers with JSON, so check that the model was told the fields.
    assert "population" in json.dumps(contract.REQUESTS[0][1])


def test_single_tool_invocation(stub):
    calls = []

    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"

    assert contract._agent("openai_client", stub, tools=[lookup]).chat("go") == "hello"

    assert calls == ["x"]
    assert [output.strip('"') for output in contract._tool_outputs()] == ["found it"]


def test_memory_cross_instance_user_id(stub):
    contract._agent("openai_client", stub, memory={"user_id": "u1"}).chat(FACT)

    assert FACT in _first_request_of_a_new_agent(stub, {"user_id": "u1"})
    assert "ORANGE-PANDA" not in _first_request_of_a_new_agent(stub, {"user_id": "u2"})


def test_memory_dict_db_path_string(stub, tmp_path):
    short_db, long_db = tmp_path / "short.db", tmp_path / "long.db"

    def memory(user_id):
        return {"backend": "sqlite", "user_id": user_id,
                "config": {"short_db": str(short_db), "long_db": str(long_db)}}

    contract._agent("openai_client", stub, memory=memory("u1")).chat(FACT)

    assert short_db.is_file() and long_db.is_file()
    assert FACT in _first_request_of_a_new_agent(stub, memory("u1"))
    assert "ORANGE-PANDA" not in _first_request_of_a_new_agent(stub, memory("u2"))


def test_agui_sse_live_agent(stub):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from praisonaiagents.ui.agui import AGUI

    app = FastAPI()
    app.include_router(AGUI(agent=contract._agent("openai_client", stub)).get_router())
    response = TestClient(app).post(
        "/agui", json={"thread_id": "t", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200, response.text
    events = [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]
    types = [event["type"] for event in events]
    assert "RUN_ERROR" not in types, events
    assert "RUN_STARTED" in types and "RUN_FINISHED" in types, types
    assert "".join(event.get("delta", "") for event in events) == "hello", events


def test_package_version():
    version = praisonaiagents.__version__
    assert version != "unknown"
    assert re.match(r"\d+\.\d+\.\d+", version), version
