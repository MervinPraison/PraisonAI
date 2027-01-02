"""Every local server answers this machine, the sites it lists and callers with its token.

No socket is opened: the tests take the app that uvicorn would serve.
"""

import ast
from unittest.mock import MagicMock, patch

import pytest

from tests.source_scan import names_text, parse
from tests.unit.security.test_bind_guard_coverage import SERVER_CALLS, SRC, _dotted, _matches, _package_files

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from starlette.testclient import TestClient  # noqa: E402

LOCAL = "http://127.0.0.1:8000"
UI = "https://ui.example"
OTHERS = [{"Origin": "https://foreign.example"}, {"Origin": "null"}, {"Host": "foreign.example:8000"}]
SELF = [{}, {"Origin": "http://localhost:3000"}, {"Host": "localhost:8000"}]


@pytest.fixture
def launched(monkeypatch):
    """``launched(target, host)``: a client of what ``launch()`` hands to uvicorn."""
    from praisonaiagents.agent import launch_security, server_registry
    from praisonaiagents.agents import agents

    monkeypatch.delenv("PRAISONAI_LAUNCH_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(launch_security, "_GENERATED_TOKEN", None)
    registry = server_registry._AgentServerRegistry()
    monkeypatch.setattr(registry, "keep_alive_at_exit", lambda: None)
    monkeypatch.setattr(server_registry, "_server_registry", registry)
    monkeypatch.setattr(agents, "_server_registry", registry)

    def launch(target, host="127.0.0.1"):
        with patch("uvicorn.Config") as config, patch("uvicorn.Server", return_value=MagicMock(started=True)):
            target.launch(path="/ask", port=1, host=host)
        return TestClient(config.call_args.args[0], base_url=LOCAL)
    return launch


@pytest.fixture(params=["agent", "team"])
def served(request, launched, monkeypatch):
    """``served(**launch options)``: (client, url of the agent, its questions so far)."""
    from praisonaiagents import Agent, AgentTeam

    asked = []
    agent = Agent(name="a", instructions="x")
    monkeypatch.setattr(agent, "chat", lambda prompt, *args, **kwargs: asked.append(prompt) or "ok")
    target = agent if request.param == "agent" else AgentTeam(agents=[agent])
    url = "/ask" if request.param == "agent" else "/ask/a"
    return lambda **options: (launched(target, **options), url, asked)


def test_launch_answers_this_machine_only(served):
    client, url, asked = served()
    for headers in OTHERS:
        refused = client.post(url, json={"query": "no"}, headers=headers)
        assert refused.status_code == 403 and "PRAISONAI_LAUNCH_AUTH_TOKEN" in refused.json()["error"]
    for headers in SELF:
        assert client.post(url, json={"query": "yes"}, headers=headers).status_code == 200
    assert asked == ["yes"] * len(SELF)


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_launch_with_a_token_answers_whoever_has_it(served, monkeypatch, host):
    monkeypatch.setenv("PRAISONAI_LAUNCH_AUTH_TOKEN", "t0k")
    client, url, asked = served(host=host)
    for headers in OTHERS + SELF:
        assert client.post(url, json={"query": "no"}, headers=headers).status_code == 401
        signed = {**headers, "Authorization": "Bearer t0k"}
        assert client.post(url, json={"query": "yes"}, headers=signed).status_code == 200
    assert set(asked) == {"yes"}


def test_launch_goes_by_the_token_of_the_moment(served, monkeypatch):
    client, url, _asked = served()
    other = {**OTHERS[2], "Authorization": "Bearer t0k"}
    assert client.post(url, json={"query": "x"}, headers=other).status_code == 403
    monkeypatch.setenv("PRAISONAI_LAUNCH_AUTH_TOKEN", "t0k")  # as a later launch() may do
    assert client.post(url, json={"query": "x"}, headers=other).status_code == 200
    monkeypatch.delenv("PRAISONAI_LAUNCH_AUTH_TOKEN")
    assert client.post(url, json={"query": "x"}, headers=other).status_code == 403


def _agent_server(**config):
    from praisonaiagents.server.server import AgentServer, ServerConfig

    server = AgentServer(config=ServerConfig(**config))
    with patch.object(AgentServer, "_run_server"):
        server.start(blocking=True)
    return TestClient(server._app, base_url=LOCAL)


def _publish(client, headers):
    body = '{"type": "note"}'
    return client.post("/publish", content=body, headers={"Content-Type": "text/plain", **headers}).status_code


def test_agent_server_answers_this_machine_and_the_listed_sites():
    client = _agent_server(cors_origins=[UI])
    assert [_publish(client, h) for h in OTHERS] == [403] * len(OTHERS)
    assert [_publish(client, h) for h in SELF + [{"Origin": UI}]] == [200] * (len(SELF) + 1)
    assert _publish(client, {"Origin": UI, "Host": "foreign.example"}) == 403
    assert _publish(_agent_server(cors_origins=["*"]), OTHERS[0]) == 200
    refused = client.post("/publish", headers=OTHERS[0]).json()["error"]
    assert "auth_token" in refused and "cors_origins" in refused


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_agent_server_with_a_token_answers_whoever_has_it(host):
    client = _agent_server(host=host, auth_token="t0k")
    for headers in OTHERS + SELF:
        assert _publish(client, headers) == 401
        assert _publish(client, {**headers, "Authorization": "Bearer t0k"}) == 200


# How each server decides who may call it. A new server uses the shared check
# (praisonaiagents.agent.origin_guard) or gets a line here with its reason.
SHARED = {"guard_loopback_requests", "is_loopback_request", "guard_browser_app"}
OWN_CHECK = {
    "praisonai-agents/praisonaiagents/mcp/oauth_provider.py": "one sign-in answer, matched by its state value",
    "praisonai/praisonai/api/call.py": "every call needs CALL_SERVER_TOKEN",
    "praisonai-code/praisonai_code/cli/configuration/oauth.py": "one sign-in answer, matched by its state value",
    "praisonai-code/praisonai_code/runtime/server.py": "every request needs the token of the process",
    "praisonai-code/praisonai_code/ship/ui_plugin.py": "PraisonAI UI checks Host and Origin itself",
    "praisonai-bot/praisonai_bot/bots/_http_approval.py": "each link holds a random request id",
    "praisonai-bot/praisonai_bot/bots/agentmail.py": "webhook of an outside service",
    "praisonai-bot/praisonai_bot/bots/linear.py": "webhook of an outside service",
    "praisonai-bot/praisonai_bot/bots/telegram.py": "webhook of an outside service",
    "praisonai-bot/praisonai_bot/bots/webhook.py": "webhook of an outside service",
    "praisonai-bot/praisonai_bot/bots/whatsapp.py": "webhook of an outside service",
    "praisonai-mcp/praisonai_mcp/mcp_server/transports/http_stream.py": "checks Origin by the MCP rules",
    "praisonai-browser/praisonai_browser/server.py": "checks Origin for the browser extension",
}


def _servers():
    """(file, names its code uses) of each file that starts a server; an import or a comment is no use."""
    for path in _package_files():
        text = path.read_text(encoding="utf-8")
        names = names_text(text)
        if any(all(part in names for part in call.split(".")) for call in SERVER_CALLS):
            nodes = list(ast.walk(parse(text, filename=str(path))))
            opened = [n.func for n in nodes if isinstance(n, ast.Call)]
            opened += [base for n in nodes if isinstance(n, ast.ClassDef) for base in n.bases]
            if any(_matches(_dotted(node)) for node in opened):
                yield path.relative_to(SRC).as_posix(), {n.id for n in nodes if isinstance(n, ast.Name)}


def test_every_server_has_a_check():
    servers = dict(_servers())
    assert "praisonai-agents/praisonaiagents/agent/server_registry.py" in servers
    unchecked = [name for name, used in servers.items() if name not in OWN_CHECK and not used & SHARED]
    assert not unchecked, f"Use guard_loopback_requests(app, host) of praisonaiagents.agent.origin_guard in {unchecked}"
    gone = [name for name in OWN_CHECK if (SRC / name).exists() and name not in servers]
    assert not gone, f"No longer a server, drop the line: {gone}"
