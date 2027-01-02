"""The recipe registry, the recipe runner and the Jobs API answer this machine, listed sites and callers with a token."""

import io
import json
from unittest.mock import patch

import pytest

UI = "https://ui.example"
OTHERS = [{"Origin": "https://foreign.example"}, {"Origin": "null"}, {"Host": "foreign.example:7777"}]
SELF = [{}, {"Origin": "http://localhost:3000"}, {"Host": "localhost:7777"}]


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """``registry(**options)``: ``ask(method, headers)`` on the app that ``run_server`` serves."""
    monkeypatch.delenv("PRAISONAI_REGISTRY_TOKEN", raising=False)
    from praisonai.recipe import server

    def start(**options):
        with patch("wsgiref.simple_server.make_server") as make:
            server.run_server(registry_path=tmp_path, **options)
        return asker(make.call_args.args[2])

    def asker(app):
        def ask(method, headers):
            path = "/v1/recipes" if method == "GET" else "/v1/recipes/demo/1.0.0"
            environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "HTTP_HOST": "127.0.0.1:7777",
                       "CONTENT_TYPE": "multipart/form-data; boundary=b", "wsgi.input": io.BytesIO()}
            environ.update({f"HTTP_{name.upper()}": value for name, value in headers.items()})
            seen = []
            body = b"".join(app(environ, lambda status, _headers: seen.append(int(status.split()[0]))))
            return seen[0], json.loads(body).get("code")
        return ask
    start.asker = asker
    return start


def test_registry_answers_this_machine_only(registry):
    ask = registry()
    for method in ("GET", "POST", "DELETE"):
        assert [ask(method, h) for h in OTHERS] == [(403, "cross_site")] * len(OTHERS)
    assert ask("GET", {"Origin": ""}) == (403, "cross_site")
    assert [ask("GET", h)[0] for h in SELF] == [200] * len(SELF)
    assert [ask("POST", h)[0] for h in SELF] == [400] * len(SELF)  # read, and no bundle in it


@pytest.mark.parametrize("from_env", [True, False])
def test_registry_token_is_accepted_under_another_name(registry, monkeypatch, from_env):
    if from_env:
        monkeypatch.setenv("PRAISONAI_REGISTRY_TOKEN", "t0k")
    ask = registry(**({} if from_env else {"token": "t0k"}))
    for headers in OTHERS:
        assert ask("GET", headers) == (403, "cross_site")
        assert ask("GET", {**headers, "Authorization": "Bearer nope"}) == (403, "cross_site")
        assert ask("GET", {**headers, "Authorization": "Bearer t0k"})[0] == 200
    assert ask("GET", {})[0] == 200


def test_registry_on_a_network_address_answers_every_name(registry):
    ask = registry(host="0.0.0.0", read_only=True)
    assert [ask("GET", h)[0] for h in OTHERS + SELF] == [200] * len(OTHERS + SELF)


def test_registry_app_for_another_server_checks_the_page(registry, tmp_path):
    """``create_wsgi_app()`` does not know its address, so ``Host`` is not looked at."""
    from praisonai.recipe.server import create_wsgi_app

    ask = registry.asker(create_wsgi_app(tmp_path))
    assert [ask("POST", h)[0] for h in OTHERS] == [403, 403, 400]
    assert [ask("POST", h)[0] for h in SELF] == [400] * len(SELF)
    ask = registry.asker(create_wsgi_app(tmp_path, token="t0k"))
    assert ask("POST", {**OTHERS[0], "Authorization": "Bearer t0k"})[0] == 400


@pytest.mark.parametrize("body, text", [
    (b'{"error": "Start it with a token."}', "Start it with a token."),
    (b"<html>", "Token may lack"), (b"[]", "Token may lack"),
])
def test_registry_client_shows_the_reason_of_the_server(tmp_path, body, text):
    from urllib.error import HTTPError

    from praisonai.recipe.registry import HttpRegistry, RegistryAuthError

    client = HttpRegistry("http://127.0.0.1:7777")
    for call in (client.health, lambda: client._download_file("/x", tmp_path / "x")):
        with patch("urllib.request.urlopen", side_effect=HTTPError("u", 403, "no", {}, io.BytesIO(body))):
            with pytest.raises(RegistryAuthError, match=text):
                call()


@pytest.mark.parametrize("options", [{}, {"reload": True}, {"workers": 2}], ids=["plain", "reload", "workers"])
def test_recipe_runner_answers_this_machine_only(monkeypatch, options):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from praisonai.recipe import serve

    monkeypatch.setenv(serve._SERVE_CONFIG_ENV, "")  # restored after the test
    monkeypatch.setattr("praisonai_code.cli.features._approval_bridge.mark_served_to_others", lambda: None)
    monkeypatch.setattr("praisonai_code.cli.features._approval_bridge.apply_user_permissions", lambda: None)
    with patch("uvicorn.run") as run:
        serve.serve(**options)
    app = run.call_args.args[0]
    client = TestClient(serve._app_factory() if isinstance(app, str) else app, base_url="http://127.0.0.1:8765")
    assert [client.get("/health", headers=h).status_code for h in OTHERS] == [403] * len(OTHERS)
    assert [client.get("/health", headers=h).status_code for h in SELF] == [200] * len(SELF)


@pytest.fixture
def jobs(monkeypatch):
    """``jobs(key, bind)``: status of a job list request with the given headers."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from praisonai.jobs.server import create_app
    from praisonai.jobs.store import InMemoryJobStore

    for name in ("PRAISONAI_JOBS_API_KEY", "JOBS_CORS_ORIGINS", "ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)

    def start(key=None, bind="127.0.0.1", **options):
        monkeypatch.setenv("PRAISONAI_JOBS_BIND_HOST", bind)
        if key:
            monkeypatch.setenv("PRAISONAI_JOBS_API_KEY", key)
        client = TestClient(create_app(store=InMemoryJobStore(max_jobs=1), **options),
                            base_url="http://127.0.0.1:8005")
        return lambda headers: client.get("/api/v1/runs", headers=headers).status_code
    return start


@pytest.mark.parametrize("listed", ["argument", "environment"])
def test_jobs_api_answers_this_machine_and_the_listed_sites(jobs, monkeypatch, listed):
    if listed == "environment":
        monkeypatch.setenv("JOBS_CORS_ORIGINS", UI)
        ask = jobs()
    else:
        ask = jobs(cors_origins=[UI])
    assert [ask(h) for h in OTHERS] == [403] * len(OTHERS)
    assert [ask(h) for h in SELF + [{"Origin": UI}]] == [200] * (len(SELF) + 1)
    assert ask({"Origin": UI, "Host": "foreign.example"}) == 403


@pytest.mark.parametrize("bind", ["127.0.0.1", "0.0.0.0"])
def test_jobs_api_with_a_key_answers_whoever_has_it(jobs, bind):
    ask = jobs(key="k-1", bind=bind)
    for headers in OTHERS + SELF:
        assert ask(headers) == 401
        assert ask({**headers, "Authorization": "Bearer k-1"}) == 200


def test_keyless_jobs_api_on_a_network_address_stays_closed(jobs):
    ask = jobs(bind="0.0.0.0")
    assert [ask(h) for h in OTHERS + SELF] == [401] * len(OTHERS + SELF)
