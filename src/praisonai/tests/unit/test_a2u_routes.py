"""The A2U routes answer on a real local server, and a subscription's stream_url is its own stream."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")


def _fastapi_app():
    from fastapi import FastAPI
    from praisonai.endpoints.a2u_server import create_a2u_routes

    app = FastAPI()
    create_a2u_routes(app)
    return app


def _starlette_app():
    from starlette.applications import Starlette
    from praisonai.endpoints.a2u_server import create_a2u_routes

    app = Starlette()
    create_a2u_routes(app)
    return app


def _serve_a2u_app():
    from praisonai.cli.features.serve import ServeHandler

    return ServeHandler()._create_a2u_app({"host": "127.0.0.1", "port": 0})


@pytest.fixture(params=[_serve_a2u_app, _fastapi_app, _starlette_app])
def base_url(request, monkeypatch):
    from praisonai.endpoints import a2u_server

    monkeypatch.setattr(a2u_server, "_event_bus", a2u_server.A2UEventBus())
    monkeypatch.delenv("A2U_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("PRAISONAI_A2U_BIND_HOST", "127.0.0.1")
    config = uvicorn.Config(request.param(), host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = server.force_exit = True
    thread.join(10)


def _json(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=5) as reply:
        return json.load(reply)


def test_routes_answer(base_url):
    assert _json(f"{base_url}/a2u/info")["name"] == "A2U Event Stream"
    assert _json(f"{base_url}/a2u/health")["status"] == "healthy"


def test_stream_url_gives_the_events_of_the_subscription(base_url):
    from praisonai.endpoints.a2u_server import emit_agent_response, emit_agent_thinking

    from praisonai.endpoints import get_provider

    client = get_provider("a2u", base_url=base_url)
    result = client.invoke("events", {"filters": ["agent.response"]})
    assert result.ok
    sub = result.data
    emit_agent_thinking("a1", "filtered out")
    emit_agent_response("a1", "hello")

    with urllib.request.urlopen(sub["stream_url"], timeout=5) as stream:
        assert stream.readline() == b"event: agent.response\n"
        assert json.loads(stream.readline()[len(b"data: "):])["response"] == "hello"
    done = _json(f"{base_url}/a2u/unsubscribe", {"subscription_id": sub["subscription_id"]})
    assert done == {"status": "unsubscribed"}


def test_client_lists_the_streams(base_url):
    from praisonai.endpoints import get_provider

    names = [e.name for e in get_provider("a2u", base_url=base_url).list_endpoints()]
    assert "events" in names


def test_subscribe_accepts_an_empty_body(base_url):
    request = urllib.request.Request(f"{base_url}/a2u/subscribe", data=b"")
    with urllib.request.urlopen(request, timeout=5) as response:
        assert json.load(response)["stream_name"] == "events"


def test_subscribe_rejects_malformed_json(base_url):
    request = urllib.request.Request(f"{base_url}/a2u/subscribe", data=b"{")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=5)
    assert error.value.code == 400


@pytest.mark.parametrize("failure", [ValueError, RecursionError])
def test_subscribe_rejects_decoder_errors(base_url, monkeypatch, failure):
    from types import SimpleNamespace

    from praisonai.endpoints import a2u_server

    def decode(_body):
        raise failure("decoder limit")

    monkeypatch.setattr(a2u_server, "json", SimpleNamespace(loads=decode, dumps=json.dumps))
    with pytest.raises(urllib.error.HTTPError) as error:
        _json(f"{base_url}/a2u/subscribe", {})
    assert error.value.code == 400


@pytest.mark.parametrize("body", [
    [], "events", {"stream": 5}, {"filters": 5}, {"filters": [5]},
    *({"filters": value} for value in (False, 0, "", {}, None)),
])
def test_a_wrong_subscribe_body_gives_400(base_url, body):
    with pytest.raises(urllib.error.HTTPError) as error:
        _json(f"{base_url}/a2u/subscribe", body)
    assert error.value.code == 400



@pytest.mark.parametrize("body", [[], {}, {"subscription_id": []}, {"subscription_id": 123}])
def test_an_invalid_unsubscribe_body_gives_400(base_url, body):
    with pytest.raises(urllib.error.HTTPError) as error:
        _json(f"{base_url}/a2u/unsubscribe", body)
    assert error.value.code == 400


def _next_response(stream):
    while not (line := stream.readline()).startswith(b"data: "):
        assert line, "the stream ended"
    return json.loads(line[len(b"data: "):])["response"]


def _wait_until_nobody_reads(subscription_id):
    from praisonai.endpoints.a2u_server import get_event_bus

    deadline = time.monotonic() + 5
    while get_event_bus()._subscriptions[subscription_id].readers:
        assert time.monotonic() < deadline, "the server did not notice the closed connection"
        time.sleep(0.01)


def test_a_client_can_connect_again_and_unread_subscriptions_end(base_url, monkeypatch):
    from praisonai.endpoints import a2u_server

    unread, read = [_json(f"{base_url}/a2u/subscribe", {}) for _ in range(2)]
    for text in ("first", "second"):  # each on its own connection
        a2u_server.emit_agent_response("a1", text)
        with urllib.request.urlopen(read["stream_url"], timeout=5) as stream:
            assert _next_response(stream) == text
        _wait_until_nobody_reads(read["subscription_id"])

    a2u_server.emit_agent_response("a1", "third")
    with urllib.request.urlopen(read["stream_url"], timeout=5) as stream:
        assert _next_response(stream) == "third"
        monkeypatch.setattr(a2u_server, "_IDLE_SECONDS", 0)
        _json(f"{base_url}/a2u/subscribe", {})
        a2u_server.emit_agent_response("a1", "fourth")
        assert _next_response(stream) == "fourth"
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(unread["stream_url"], timeout=5)
    assert error.value.code == 404
