"""Each failover profile keeps to its own address, model and key, checked with local servers."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.config.feature_configs import LLMConfig  # noqa: E402
from praisonaiagents.llm.failover import AuthProfile, FailoverManager  # noqa: E402
from praisonaiagents.llm.llm import LLM  # noqa: E402

MODES = ["chat", "chat_stream", "achat", "achat_stream", "iter_stream"]


class _Handler(BaseHTTPRequestHandler):
    """Refuses the key k1 with a rate limit, has no /responses, answers everything else."""

    def log_message(self, *args):
        pass

    def _reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key = self.headers.get("Authorization", "").removeprefix("Bearer ")
        self.server.seen.append((self.server.name, key, request["model"]))
        if key == "k1":
            return self._reply(429, json.dumps({"error": {"message": "Rate limit exceeded"}}).encode())
        if self.path.endswith("/responses"):
            return self._reply(404, b"{}")
        base = {"id": "c", "created": 1, "model": request["model"]}
        if request.get("stream"):
            chunks = [({"role": "assistant", "content": "hello"}, None), ({}, "stop")]
            lines = [json.dumps({**base, "object": "chat.completion.chunk",
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": end}]})
                     for delta, end in chunks]
            return self._reply(200, "".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"]).encode(),
                               "text/event-stream")
        message = {"role": "assistant", "content": "hello"}
        self._reply(200, json.dumps({**base, "object": "chat.completion", "choices": [
            {"index": 0, "message": message, "finish_reason": "stop"}]}).encode())


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def servers(monkeypatch):
    """``first`` and ``default`` (where a request without an address goes), and what they received."""
    seen, urls, running = [], {}, []
    for name in ("first", "default"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.name, server.seen = name, seen
        threading.Thread(target=server.serve_forever, daemon=True).start()
        running.append(server)
        urls[name] = f"http://127.0.0.1:{server.server_address[1]}/v1"
    for variable in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "OPENAI_API_BASE"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", urls["default"])
    monkeypatch.setenv("GROQ_API_BASE", urls["default"])
    monkeypatch.setenv("OPENAI_API_KEY", "k-env")
    yield urls["first"], seen
    for server in running:
        server.shutdown()
        server.server_close()


def _turn(agent, mode):
    if mode == "iter_stream":
        return "".join(agent.iter_stream("hi"))
    if mode.startswith("achat"):
        return asyncio.run(agent.achat("hi", stream=mode == "achat_stream"))
    return agent.chat("hi", stream=mode == "chat_stream")


def _places(seen):
    return {(server, key) for server, key, _ in seen}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", ["openai/gpt-4o-mini", "gpt-4o-mini", "openai/local-model"])
def test_a_profile_without_an_address_uses_the_default_one(servers, model, mode):
    first, seen = servers
    agent = Agent(name="a", instructions="x", output="silent", llm=LLMConfig(model=model, auth_profiles=[
        {"name": "one", "api_key": "k1", "base_url": first},
        {"name": "two", "api_key": "k2", "priority": 1}]))
    assert _turn(agent, mode) == "hello"
    assert _places(seen) == {("first", "k1"), ("default", "k2")}


@pytest.mark.parametrize("mode", MODES)
def test_an_address_of_the_whole_config_is_shared(servers, mode):
    first, seen = servers
    agent = Agent(name="a", instructions="x", output="silent", llm=LLMConfig(
        model="openai/gpt-4o-mini", base_url=first,
        auth_profiles=[{"name": "one", "api_key": "k1"}, {"name": "two", "api_key": "k2", "priority": 1}]))
    assert _turn(agent, mode) == "hello"
    assert _places(seen) == {("first", "k1"), ("first", "k2")}


def _llm(*profiles, **options):
    manager = FailoverManager()
    for priority, options_of_profile in enumerate(profiles):
        manager.add_profile(AuthProfile(**{"name": f"p{priority}", "provider": "openai", "priority": priority,
                                           **options_of_profile}))
    return LLM(**{"model": "openai/shared-model", "failover_manager": manager, "retry_delay": 0.01, **options})


def _ask(llm, how):
    if how == "async":
        return asyncio.run(llm.get_response_async("hi", verbose=False))
    if how == "stream":
        return "".join(llm.get_response_stream("hi", verbose=False))
    return llm.get_response("hi", verbose=False)


@pytest.mark.parametrize("how", ["sync", "async", "stream"])
def test_the_model_of_a_profile_stays_with_it(servers, how):
    first, seen = servers
    llm = _llm({"api_key": "k1", "model": "openai/own-model", "base_url": first}, {"api_key": "k2"})
    assert _ask(llm, how) == "hello"
    assert list(dict.fromkeys(seen)) == [("first", "k1", "own-model"), ("default", "k2", "shared-model")]


@pytest.mark.parametrize("how", ["sync", "async", "stream"])
def test_a_profile_of_another_provider_does_not_use_the_shared_address(servers, how):
    first, seen = servers
    llm = _llm({"api_key": "k1"}, {"api_key": "k2", "provider": "groq", "model": "groq/llama"}, base_url=first)
    assert _ask(llm, how) == "hello"
    assert _places(seen) == {("first", "k1"), ("default", "k2")}


def test_the_shared_address_returns_after_a_first_profile_of_another_provider(servers):
    first, seen = servers
    llm = _llm({"api_key": "k1", "provider": "groq", "model": "groq/llama"}, {"api_key": "k2"}, base_url=first)
    assert _ask(llm, "sync") == "hello"
    assert _places(seen) == {("default", "k1"), ("first", "k2")}


def test_a_third_profile_does_not_get_the_address_of_the_second():
    llm = _llm({"api_key": "k1"}, {"api_key": "k2", "base_url": "http://second/v1"}, {"api_key": "k3"})
    one, two, three = llm._failover_manager.list_profiles()
    kwargs = llm._apply_profile_to_kwargs(two, {"model": "openai/shared-model", "api_key": "k1"}, one)
    assert (kwargs["api_key"], kwargs["base_url"]) == ("k2", "http://second/v1")
    kwargs = llm._apply_profile_to_kwargs(three, kwargs, two)
    assert (kwargs["api_key"], kwargs["base_url"]) == ("k3", None)


def test_a_profile_without_a_key_does_not_get_the_key_of_the_one_before():
    llm = _llm({"api_key": "k1"}, {"api_key": "", "base_url": "http://second/v1"}, api_key="shared")
    one, two = llm._failover_manager.list_profiles()
    kwargs = llm._apply_profile_to_kwargs(two, {"model": "openai/shared-model", "api_key": "k1"}, one)
    assert (kwargs["api_key"], kwargs["base_url"]) == ("shared", "http://second/v1")


def test_an_nvidia_key_from_the_environment_stays_with_its_profile(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    llm = _llm({"api_key": "", "model": "nvidia/nemotron-super"}, {"api_key": ""}, model="gpt-4o-mini", api_key="shared")
    first, second = llm._failover_manager.list_profiles()
    request = llm._apply_profile_to_kwargs(first, {"model": "gpt-4o-mini", "api_key": "shared"}, second)
    assert request["api_key"] == "nv"
    assert llm._apply_profile_to_kwargs(second, request, first)["api_key"] == "shared"


def test_an_address_given_for_one_call_is_kept_within_a_provider():
    llm = _llm({"api_key": "k1", "model": "groq/llama"}, {"api_key": "k2", "model": "groq/llama2"})
    second = llm._failover_manager.list_profiles()[1]
    request = {"model": "groq/llama", "api_key": "k1", "base_url": "http://mine/v1"}
    kwargs = llm._apply_profile_to_kwargs(second, request)
    assert (kwargs["model"], kwargs["api_key"], kwargs["base_url"]) == ("groq/llama2", "k2", "http://mine/v1")


def test_values_given_for_one_call_are_kept():
    llm = _llm({"api_key": "k1", "base_url": "http://first/v1"}, {"api_key": "k2"})
    kwargs = llm._apply_profile_to_kwargs(
        llm._failover_manager.list_profiles()[1], {"model": "openai/mine", "base_url": "http://mine/v1"})
    assert (kwargs["model"], kwargs["base_url"]) == ("openai/mine", "http://mine/v1")


@pytest.mark.parametrize("third", [False, True])
@pytest.mark.parametrize("how", ["sync", "async", "stream"])
def test_a_profile_of_another_provider_without_a_model_is_passed_over(servers, monkeypatch, how, third):
    first, seen = servers
    monkeypatch.setenv("GROQ_API_BASE", first)
    llm = _llm({"api_key": "k1", "provider": "groq"}, {"api_key": "k2", "provider": "anthropic"},
               *[{"api_key": "k3", "provider": "groq"}] * third, model="groq/llama")
    if third:
        assert _ask(llm, how) == "hello"
    else:
        with pytest.raises(Exception, match="Rate limit exceeded"):
            _ask(llm, how)
    assert _places(seen) == {("first", "k1")} | ({("first", "k3")} if third else set())
    # Another agent with the same manager may be able to use the profile.
    assert llm._failover_manager.get_profile("p1").is_available
    claude = LLM(model="claude-3-5-haiku-20241022", failover_manager=llm._failover_manager)
    assert claude._current_profile.name == "p1"


@pytest.mark.parametrize("model, own, keeps_key", [
    ("claude-3-5-haiku-20241022", "anthropic/claude-3-5-sonnet-20241022", True),
    ("claude-3-5-haiku-20241022", "gpt-4o-mini", False),
    ("gpt-4o-mini", "claude-3-5-haiku-20241022", False),
    ("gpt-4o-mini", "openai/gpt-4o", True),
    ("my-own-model", "gpt-4o-mini", True),
    ("nvidia/nemotron-super", "nvidia/nemotron-super", True),
])
def test_the_shared_key_stays_with_its_provider(model, own, keeps_key):
    llm = _llm({"model": own, "api_key": ""}, model=model, api_key="shared")
    assert (llm.api_key == "shared") is keeps_key
    kwargs = llm._apply_profile_to_kwargs(AuthProfile(name="n", provider="openai", api_key="", model=own),
                                          {"model": model, "api_key": "shared"})
    assert (kwargs.get("api_key") == "shared") is keeps_key


@pytest.mark.parametrize("options, own", [
    ({"base_url": "http://gateway/v1"}, {}), ({}, {"base_url": "http://own/v1"}),
    ({}, {"model": "anthropic/claude"}), ({"model": "claude-3-5-haiku-20241022"}, {}), ({}, {"provider": "my-label"})])
def test_a_profile_that_can_serve_is_used(monkeypatch, options, own):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    llm = _llm({"api_key": "k", "provider": "anthropic", **own}, **{"model": "gpt-4o-mini", **options})
    assert llm._current_profile.api_key == "k"
