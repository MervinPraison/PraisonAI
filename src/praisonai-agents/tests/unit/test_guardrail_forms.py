"""Every form of an output guardrail that an Agent accepts is applied, also next to a plugin or in a chain."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import GuardrailConfig
from praisonaiagents.guardrails import GuardrailChain, GuardrailResult, GuardrailRetry, build_tool_guardrails
from praisonaiagents.plugins import get_plugin_manager
from praisonaiagents.plugins.plugin import Plugin, PluginInfo, PluginType

ANSWER = "the code is 1234"
BLOCKED = "did not pass the safety guardrail"


def as_tuple(output):
    return (True, output) if "1234" not in output.raw else (False, "no codes")


def as_bool(output) -> bool:
    return "1234" not in output.raw


def as_result(output) -> GuardrailResult:
    ok = "1234" not in output.raw
    return GuardrailResult(success=ok, result=None, error="" if ok else "no codes")


def as_retry(output):
    return True if "1234" not in output.raw else GuardrailRetry("no codes")


async def as_async(output):
    await asyncio.sleep(0)
    return as_tuple(output)


async def as_async_result(output):
    return as_result(output)


FORMS = [as_tuple, as_bool, as_result, as_retry, as_async, as_async_result]


class Accepts:
    def validate_output(self, content, **kwargs):
        return True, content


class Checks:
    """A guardrail object around one of the forms."""

    def __init__(self, outcome):
        self._outcome = outcome

    def validate_output(self, content, **kwargs):
        return self._outcome(content)


@pytest.fixture
def guardrail_plugin():
    class _Plugin(Plugin):
        @property
        def info(self):
            return PluginInfo(name="forms_test", plugin_type=PluginType.GUARDRAIL)

        def as_guardrail(self):
            return Accepts()

    manager = get_plugin_manager()
    manager.register(_Plugin())
    manager.enable("forms_test")
    yield
    manager.disable("forms_test")
    manager.unregister("forms_test")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        base = {"id": "c1", "created": 0, "model": "gpt-4o-mini"}
        message = {"role": "assistant", "content": ANSWER}
        body = json.dumps({**base, "object": "chat.completion",
                           "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def stub(monkeypatch, tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    yield base
    server.shutdown()


def _agent(guardrail, **options):
    agent = Agent(name="g", instructions="x", llm=options.pop("llm", "gpt-4o-mini"), output="silent",
                  guardrails=guardrail, **options)
    agent.max_guardrail_retries = 0
    return agent


@pytest.mark.parametrize("form", FORMS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ["openai_client", "litellm"])
def test_function_is_applied_next_to_a_plugin(stub, guardrail_plugin, route, mode, form):
    options = {}
    if route == "litellm":
        pytest.importorskip("litellm")
        options = {"llm": "openai/local-model", "base_url": stub, "api_key": "sk-local-fake"}
    agent = _agent(form, **options)
    reply = agent.chat("hi") if mode == "chat" else asyncio.run(agent.achat("hi"))
    assert "1234" not in reply and BLOCKED in reply


@pytest.mark.parametrize("form", FORMS, ids=lambda f: f.__name__)
def test_function_is_applied_in_a_chain(form):
    chain = GuardrailChain([form])
    assert chain.validate_output(ANSWER)[0] is False
    assert chain.validate_output("fine") == (True, "fine")
    ok, _, error = _agent(chain)._validate_with_guardrail(ANSWER)
    assert not ok and error in ("no codes", "Guardrail validation failed")


@pytest.mark.parametrize("outcome", [
    lambda text: "1234" not in text,
    lambda text: GuardrailResult(success="1234" not in text, result=None, error="no codes"),
], ids=["bool", "result"])
def test_object_may_return_any_form(outcome):
    chain = GuardrailChain([Checks(outcome)])
    assert chain.validate_output(ANSWER)[0] is False
    assert chain.validate_output("fine") == (True, "fine")


def test_async_object_method_is_awaited():
    class AsyncCheck:
        async def validate_output(self, content, **kwargs):
            return (True, content) if "1234" not in content else (False, "no codes")

    chain = GuardrailChain([AsyncCheck()])
    assert chain.validate_output(ANSWER) == (False, "no codes")
    assert chain.validate_output("fine") == (True, "fine")


class AsyncToolCheck:
    """Async tool directions: approve with a rewrite, block the code."""

    async def validate_tool_call(self, tool_name, arguments, **kwargs):
        if "1234" in str(arguments):
            return False, arguments
        return True, {**arguments, "checked": True}

    async def validate_tool_result(self, tool_name, result, **kwargs):
        if "1234" in str(result):
            return False, result
        return True, str(result).replace("code", "****")


@pytest.mark.parametrize("fail_open", [False, True])
def test_async_tool_methods_are_awaited(fail_open):
    chain = GuardrailChain([AsyncToolCheck()], fail_open=fail_open)
    assert chain.validate_tool_call("lookup", {"q": "1234"}) == (False, {"q": "1234"})
    assert chain.validate_tool_call("lookup", {"q": "fine"}) == (True, {"q": "fine", "checked": True})
    assert chain.validate_tool_result("lookup", ANSWER) == (False, ANSWER)
    assert chain.validate_tool_result("lookup", "the code is fine") == (True, "the **** is fine")


@pytest.mark.parametrize("fail_open", [False, True])
@pytest.mark.parametrize("style", ["returned", "raised"])
def test_tool_retry_blocks_whatever_fail_open_says(fail_open, style):
    class Retry:
        def _verdict(self, value):
            if style == "raised":
                raise GuardrailRetry("no codes")
            return GuardrailRetry("no codes")

        def validate_tool_call(self, tool_name, arguments, **kwargs):
            return self._verdict(arguments)

        async def validate_tool_result(self, tool_name, result, **kwargs):
            return self._verdict(result)

    chain = GuardrailChain([Retry()], fail_open=fail_open)
    assert chain.validate_tool_call("lookup", {"q": "x"}) == (False, {"q": "x"})
    assert chain.validate_tool_result("lookup", "x") == (False, "x")


class ToolVerdict:
    """One verdict form (or a raised signal) from both tool directions."""

    def __init__(self, outcome, asynchronous=False, raise_outcome=False):
        self._outcome = outcome
        self._asynchronous = asynchronous
        self._raise_outcome = raise_outcome

    def _give(self):
        if self._raise_outcome:
            raise self._outcome
        return self._outcome

    async def _give_async(self):
        return self._give()

    def validate_tool_call(self, tool_name, arguments, **kwargs):
        return self._give_async() if self._asynchronous else self._give()

    def validate_tool_result(self, tool_name, result, **kwargs):
        return self._give_async() if self._asynchronous else self._give()


# (kind, outcome from (value, rewrite), reason the per-tool chain reports;
#  None there means the direction's default reason)
TOOL_VERDICTS = [
    ("deny", lambda v, r: (False, "no codes"), "no codes"),
    ("deny", lambda v, r: (False, v), None),
    ("allow-rewrite", lambda v, r: (True, r), ""),
    ("allow-keep", lambda v, r: (True, None), ""),
    ("deny", lambda v, r: False, None),
    ("allow-keep", lambda v, r: True, ""),
    ("deny", lambda v, r: GuardrailResult(success=False, result=None, error="no codes"), "no codes"),
    ("deny", lambda v, r: GuardrailResult(success=False, result=None, error=""), None),
    ("allow-rewrite", lambda v, r: GuardrailResult(success=True, result=r, error=""), ""),
    ("allow-keep", lambda v, r: GuardrailResult(success=True, result=None, error=""), ""),
    ("deny", lambda v, r: GuardrailRetry("no codes"), "no codes"),
    ("deny", lambda v, r: GuardrailRetry("no codes"), "no codes"),  # raised below
    ("error", lambda v, r: RuntimeError("unavailable"), None),
    ("error", lambda v, r: None, None),
    ("error", lambda v, r: "no codes", None),
]
TOOL_VERDICT_IDS = ["tuple-deny", "tuple-deny-value", "tuple-allow", "tuple-allow-none",
                    "bool-deny", "bool-allow", "result-deny", "result-deny-no-error",
                    "result-allow", "result-allow-none", "retry-returned", "retry-raised",
                    "error-raised", "unreadable-none", "unreadable-text"]


@pytest.mark.parametrize("case", range(len(TOOL_VERDICTS)), ids=TOOL_VERDICT_IDS)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("fail_open", [False, True])
@pytest.mark.parametrize("direction", ["input", "output"])
def test_tool_verdict_forms(case, asynchronous, fail_open, direction):
    kind, make, reason = TOOL_VERDICTS[case]
    value, rewrite = ({"q": "x"}, {"q": "y"}) if direction == "input" else ("x", "y")
    outcome = make(value, rewrite)
    member = ToolVerdict(outcome, asynchronous,
                         raise_outcome=TOOL_VERDICT_IDS[case].endswith("-raised"))
    method = "validate_tool_call" if direction == "input" else "validate_tool_result"

    # An explicit denial blocks whatever fail_open says; only an error or an
    # unreadable verdict follows it. A success without a value keeps it,
    # except a tuple (True, None) in the base chain's result direction:
    # that is an explicit rewrite to None. The per-tool convention reads
    # (True, None) as unchanged, as does the arguments direction, where
    # None is not a dict of arguments.
    ok = kind != "deny" and (kind != "error" or fail_open)
    threaded = rewrite if kind == "allow-rewrite" else value
    base_threaded = None if TOOL_VERDICT_IDS[case] == "tuple-allow-none" and direction == "output" else threaded
    chain = GuardrailChain([member], fail_open=fail_open)
    assert getattr(chain, method)("lookup", value) == (ok, base_threaded if ok else value)

    per_tool = build_tool_guardrails(
        GuardrailChain([member], fail_open=fail_open), direction)
    got_ok, got = getattr(per_tool, method)("lookup", value)
    assert got_ok is ok
    if ok:
        assert got == threaded
    elif kind == "deny":
        # A denial echoing a string result back is read as its reason, as
        # before; echoing the arguments dict carries no reason.
        echoed = value if TOOL_VERDICT_IDS[case] == "tuple-deny-value" and isinstance(value, str) else None
        assert got == (reason or echoed or f"rejected by an {direction} guardrail")
    else:
        assert "failed" in got


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("rewrite", [None, "", {}], ids=["none", "empty-text", "empty-dict"])
def test_explicit_falsy_tool_result_rewrite_is_preserved(rewrite, asynchronous):
    seen = []

    class Observe:
        def validate_tool_result(self, tool_name, result, **kwargs):
            seen.append(result)
            return True, result

    chain = GuardrailChain([ToolVerdict((True, rewrite), asynchronous), Observe()])
    ok, got = chain.validate_tool_result("lookup", "secret")
    assert ok and got == rewrite and type(got) is type(rewrite)
    assert seen == [rewrite]  # the next member threads the rewrite, not the original


@pytest.mark.parametrize("rewrite, expected", [(None, {"q": "x"}), ({}, {})],
                         ids=["none-keeps-arguments", "empty-dict-clears-arguments"])
def test_tool_call_none_and_empty_dict(rewrite, expected):
    chain = GuardrailChain([ToolVerdict((True, rewrite))])
    assert chain.validate_tool_call("lookup", {"q": "x"}) == (True, expected)


@pytest.mark.parametrize("direction, method, value", [
    ("input", "validate_tool_call", {"q": "x"}),
    ("output", "validate_tool_result", "secret"),
])
def test_per_tool_function_none_means_unchanged(direction, method, value):
    chain = build_tool_guardrails(lambda v: (True, None), direction)
    assert getattr(chain, method)("lookup", value) == (True, value)


@pytest.mark.parametrize("method", ["validate_input", "validate_output"])
@pytest.mark.parametrize("rewrite, expected", [("", ""), (None, "x"), ({}, "x")],
                         ids=["empty-text", "none-keeps-text", "dict-keeps-text"])
def test_text_rewrite_forms(method, rewrite, expected):
    class Text:
        def validate_input(self, content, **kwargs):
            return True, rewrite

        def validate_output(self, content, **kwargs):
            return True, rewrite

    assert getattr(GuardrailChain([Text()]), method)("x") == (True, expected)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", [
    lambda text: False,
    lambda text: (False, "no codes"),
    lambda text: GuardrailResult(success=False, result=None, error="no codes"),
    lambda text: GuardrailRetry("no codes"),
], ids=["bool", "tuple", "result", "retry"])
def test_text_denials_block_whatever_fail_open_says(outcome, asynchronous):
    class Text:
        def _give(self, content):
            verdict = outcome(content)
            if not asynchronous:
                return verdict

            async def give():
                return verdict

            return give()

        def validate_input(self, content, **kwargs):
            return self._give(content)

        def validate_output(self, content, **kwargs):
            return self._give(content)

    chain = GuardrailChain([Text()], fail_open=True)
    assert chain.validate_input("x")[0] is False
    assert chain.validate_output("x")[0] is False


@pytest.mark.parametrize("unchanged", [None, {"seen": 1}])
def test_a_later_member_without_a_text_keeps_the_rewrite(unchanged):
    redact = Checks(lambda text: (True, text.replace("1234", "****")))
    chain = GuardrailChain([redact, Checks(lambda text: (True, unchanged))])
    assert _agent(chain)._validate_with_guardrail(ANSWER) == (True, "the code is ****", None)


@pytest.mark.parametrize("later", ["plugin", "chain"])
def test_a_rewritten_output_object_is_kept(later, request):
    def rewrite(output):
        from praisonaiagents.main import TaskOutput
        return True, TaskOutput(description="d", agent="a", raw=output.raw.replace("1234", "****"))

    if later == "plugin":
        request.getfixturevalue("guardrail_plugin")
    agent = _agent(rewrite if later == "plugin" else GuardrailChain([rewrite, Accepts()]))
    assert agent._validate_with_guardrail(ANSWER) == (True, "the code is ****", None)


@pytest.mark.parametrize("verdict", [None, "ab", {"a": 1, "b": 2}], ids=["none", "text", "dict"])
def test_unreadable_verdict_blocks_as_without_a_plugin(guardrail_plugin, verdict):
    assert _agent(lambda output: verdict)._validate_with_guardrail(ANSWER)[0] is False
    assert GuardrailChain([Checks(lambda text: verdict)]).validate_output(ANSWER)[0] is False
    # In a chain it is an error like any other, so fail_open settles it.
    chain = GuardrailChain([Checks(lambda text: verdict)], fail_open=True)
    assert chain.validate_output(ANSWER) == (True, ANSWER)


def test_failing_function_follows_fail_open():
    def broken(output):
        raise RuntimeError("unavailable")

    assert GuardrailChain([broken]).validate_output(ANSWER)[0] is False
    assert GuardrailChain([broken], fail_open=True).validate_output(ANSWER) == (True, ANSWER)


@pytest.mark.parametrize("direction, method", [("input", "validate_tool_call"), ("output", "validate_tool_result")])
def test_function_in_a_chain_guards_a_tool(direction, method):
    chain = build_tool_guardrails(GuardrailChain([lambda value: (False, "no codes")]), direction)
    assert getattr(chain, method)("lookup", {"q": "1234"}) == (False, "no codes")


def test_task_accepts_a_chain_of_functions():
    from praisonaiagents import Task
    from praisonaiagents.main import TaskOutput

    task = Task(description="d", agent=Agent(name="t", instructions="x"), guardrails=[GuardrailChain([as_tuple])])
    verdict = task._process_guardrail(TaskOutput(description="d", agent="t", raw=ANSWER))
    assert (verdict.success, verdict.error) == (False, "no codes")


def lookup(q: str) -> str:
    return f"result {q}"


class CallableAsyncToolCheck:
    """A callable output guardrail with async tool methods.

    Being callable, it passes agent init unwrapped and is registered
    directly for the tool surface, unlike a protocol-only object, which is
    chain-wrapped. Its tool verdicts must still be awaited.
    """

    def __call__(self, output):
        return True, output

    async def validate_tool_call(self, tool_name, arguments, **kwargs):
        if "1234" in str(arguments):
            return False, "no codes"
        return True, {"q": arguments["q"] + "!"}

    async def validate_tool_result(self, tool_name, result, **kwargs):
        if "1234" in str(result):
            return False, "no codes"
        return True, str(result).upper()


def _direct_agent(guardrail):
    return _agent(guardrail, tools=[lookup])


def _function_with_async_tool_methods():
    def check(output):
        return True, output

    async def validate_tool_call(tool_name, arguments, **kwargs):
        if "1234" in str(arguments):
            return False, "no codes"
        return True, {"q": arguments["q"] + "!"}

    async def validate_tool_result(tool_name, result, **kwargs):
        if "1234" in str(result):
            return False, "no codes"
        return True, str(result).upper()

    check.validate_tool_call = validate_tool_call
    check.validate_tool_result = validate_tool_result
    return check


@pytest.mark.parametrize("make_guardrail", [
    CallableAsyncToolCheck,
    _function_with_async_tool_methods,
    lambda: GuardrailConfig(validator=CallableAsyncToolCheck()),
], ids=["callable-object", "function-with-methods", "config-validator"])
def test_directly_registered_async_tool_guardrail_is_awaited(make_guardrail):
    agent = _direct_agent(make_guardrail())
    # Allow + rewrite in both directions, not a coroutine unpacking denial.
    assert agent._check_tool_policy_and_guardrails("lookup", {"q": "fine"}) == (
        None, {"q": "fine!"})
    assert agent._apply_tool_result_guardrails("lookup", "the code is fine") == (
        "THE CODE IS FINE")
    # Deny + reason in both directions.
    denied = agent._check_tool_policy_and_guardrails("lookup", {"q": "1234"})
    assert denied["guardrail_denied"] is True and "no codes" in denied["error"]
    denied = agent._apply_tool_result_guardrails("lookup", ANSWER)
    assert denied["guardrail_denied"] is True and "no codes" in denied["error"]
    # End to end: the rewrite reaches the tool, the denial stops it.
    assert agent.execute_tool("lookup", {"q": "fine"}) == "RESULT FINE!"
    denied = agent.execute_tool("lookup", {"q": "1234"})
    assert isinstance(denied, dict) and denied["guardrail_denied"] is True


class CallableToolVerdict:
    """One verdict form from both tool directions of a callable guardrail."""

    def __init__(self, make, asynchronous=False, raise_outcome=False):
        self._make = make
        self._asynchronous = asynchronous
        self._raise_outcome = raise_outcome

    def __call__(self, output):
        return True, output

    def _give(self, value, rewrite):
        outcome = self._make(value, rewrite)
        if self._raise_outcome:
            raise outcome
        return outcome

    async def _give_async(self, value, rewrite):
        return self._give(value, rewrite)

    def validate_tool_call(self, tool_name, arguments, **kwargs):
        if self._asynchronous:
            return self._give_async(arguments, {"q": "y"})
        return self._give(arguments, {"q": "y"})

    def validate_tool_result(self, tool_name, result, **kwargs):
        if self._asynchronous:
            return self._give_async(result, "y")
        return self._give(result, "y")


@pytest.mark.parametrize("case", range(len(TOOL_VERDICTS)), ids=TOOL_VERDICT_IDS)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_directly_registered_tool_verdict_forms(case, asynchronous):
    # The agent-wide surface has no fail_open: a denial blocks with its
    # reason, an error or unreadable verdict fails closed, and a success
    # threads its rewrite -- (True, None) keeping the arguments but
    # rewriting the result to None, as in the chain.
    kind, make, reason = TOOL_VERDICTS[case]
    member = CallableToolVerdict(make, asynchronous,
                                 raise_outcome=TOOL_VERDICT_IDS[case].endswith("-raised"))
    agent = _direct_agent(member)

    got = agent._check_tool_policy_and_guardrails("lookup", {"q": "x"})
    if kind in ("deny", "error"):
        assert isinstance(got, dict) and got["guardrail_denied"] is True
        if reason:
            assert reason in got["error"]
    elif kind == "allow-rewrite":
        assert got == (None, {"q": "y"})
    else:
        assert got == (None, {"q": "x"})

    got = agent._apply_tool_result_guardrails("lookup", "x")
    if kind in ("deny", "error"):
        assert isinstance(got, dict) and got["guardrail_denied"] is True
        if reason:
            assert reason in got["error"]
    elif kind == "allow-rewrite":
        assert got == "y"
    elif TOOL_VERDICT_IDS[case] == "tuple-allow-none":
        assert got is None
    else:
        assert got == "x"
