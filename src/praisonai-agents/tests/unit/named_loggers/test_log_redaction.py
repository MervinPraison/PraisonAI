"""Provider error text is logged and displayed with credentials masked."""
import asyncio
import importlib
import io
import json
import logging
import subprocess
import sys
import threading
import traceback
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import main
from praisonaiagents._logging import StructuredFormatter, get_logger
from praisonaiagents.secrets import redact_outbound

KEY = "sk-proj-" + "Ab12" * 8


@pytest.mark.parametrize("name", [
    "agent.chat_mixin", "agent.execution_mixin", "agent.skill_review",
    "agents.autoagents", "compaction.compactor", "context.conversation", "knowledge.adapters.factories",
    "llm.llm", "llm.openai_client", "llm.failover", "memory.learn.manager", "process.process",
    "agent.tool_execution", "agent.memory_mixin", "agent.unified_execution_mixin", "context.optimizer",
    "compaction.memory_flush", "session.title", "tools.call_executor", "tools.base",
    "gateway.adapters.recipe_adapter",
])
def test_module_loggers_mask_credentials(name, caplog):
    logger = importlib.import_module(f"praisonaiagents.{name}").logger
    logger.error(f"failed: {KEY}")
    logger.error("failed: %s", Exception(KEY))
    assert KEY not in caplog.text
    assert caplog.messages[-2:] == ["failed: [REDACTED]"] * 2


def test_compressor_masks_credentials(caplog):
    from praisonaiagents.context.compressor import ContextCompressor

    llm = MagicMock(spec=["achat"], achat=AsyncMock(side_effect=RuntimeError(KEY)))
    asyncio.run(ContextCompressor(llm)._summarize_with_llm([{"role": "user", "content": "hi"}], 10))
    assert "LLM summarization failed: [REDACTED]" in caplog.text


@pytest.mark.parametrize("call,message", [
    ("generate", "Error generating image"), ("edit", "Error editing image"),
    ("variation", "Error generating variations"),
    ("chat", "Failed to generate image"), ("achat", "Failed to generate image"),
])
def test_image_agent_errors_are_masked(call, message, caplog, monkeypatch, tmp_path):
    import litellm
    from praisonaiagents import ImageAgent

    fail = MagicMock(side_effect=RuntimeError(f"401 {KEY}"))
    monkeypatch.setattr(litellm, "image_edit", fail)
    monkeypatch.setattr(litellm, "image_variation", fail)
    console = MagicMock()
    monkeypatch.setattr(ImageAgent, "console", console)
    agent = ImageAgent(llm="openai/gpt-image-1")
    agent._litellm, agent.verbose = fail, True
    photo = tmp_path / "cat.png"
    photo.write_bytes(b"png")
    try:
        result = getattr(agent, call)(*[str(photo), "add a hat"][:2 if call == "edit" else 1])
        if call == "achat":
            asyncio.run(result)
    except RuntimeError:
        pass
    printed = str(console.print.call_args_list)
    assert f"{message}: 401 [REDACTED]" in printed
    assert KEY not in printed + caplog.text


def test_redaction_does_not_wait_for_the_registry_lock(monkeypatch):
    # A finalizer or signal handler can log while its own thread holds the lock.
    lock = threading.Lock()
    monkeypatch.setattr("praisonaiagents.secrets._redaction_lock", lock)
    result = []
    with lock:
        thread = threading.Thread(target=lambda: result.append(redact_outbound(f"at {KEY}")), daemon=True)
        thread.start()
        thread.join(5)
        assert result == ["at [REDACTED]"]


@pytest.mark.parametrize("formatter", [logging.Formatter(), StructuredFormatter()])
def test_tracebacks_are_masked(formatter, caplog):
    try:
        raise ValueError(f"401 {KEY}")
    except ValueError:
        get_logger("log_redaction_test").error("call failed", exc_info=True)
    out = formatter.format(caplog.records[-1])
    assert KEY not in out
    assert "ValueError: 401 [REDACTED]" in out


def _log_error(error, caplog):
    try:
        try:
            raise ValueError(f"inner {KEY}")
        except ValueError as inner:
            raise error from inner
    except Exception:
        get_logger("log_redaction_test").error("call failed", exc_info=True)
    return caplog.records[-1]


@pytest.mark.parametrize("error,message", [
    (ValueError(f"401 {KEY}"), "401 [REDACTED]"),
    (FileNotFoundError(2, f"no {KEY}"), "[Errno 2] no [REDACTED]"),
    (RuntimeError("outer"), "outer"),
])
def test_masked_record_keeps_exception_type_and_traceback(error, message, caplog):
    original = str(error)
    record = _log_error(error, caplog)
    kind, masked, tb = record.exc_info
    assert (kind, str(masked), tb) == (type(error), message, error.__traceback__)
    assert str(masked.__cause__) == "inner [REDACTED]" and str(error) == original
    assert KEY in str(error.__cause__)
    for formatter in (logging.Formatter(), StructuredFormatter()):
        out = formatter.format(record)
        assert "ValueError: inner [REDACTED]" in out and message in out and KEY not in out


def test_debug_console_shows_the_chained_error(caplog):
    from rich.console import Console
    from rich.logging import RichHandler

    out = io.StringIO()
    RichHandler(rich_tracebacks=True, console=Console(file=out, width=200)).emit(
        _log_error(RuntimeError("outer"), caplog))
    assert "ValueError: inner [REDACTED]" in out.getvalue() and "RuntimeError: outer" in out.getvalue()
    assert KEY not in out.getvalue()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("on_error", ["continue", "stop"])
@pytest.mark.parametrize("retryable", [False, True])
def test_failed_workflow_step_is_masked_on_the_console(nested, on_error, retryable, capsys, monkeypatch):
    from praisonaiagents import AgentFlow, Task
    from praisonaiagents.workflows import loop, workflows

    def fail(context):
        error = RuntimeError(f"401 {KEY}")
        error.is_retryable = retryable
        raise error

    monkeypatch.setattr(workflows.time, "sleep", lambda seconds: None)
    step = Task(name="s", handler=fail, on_error=on_error, max_retries=1)
    flow = AgentFlow(steps=[loop(step, over="items") if nested else step], output="verbose", variables={"items": [1]})
    result = flow.start("go")
    printed = capsys.readouterr().out
    assert "401 [REDACTED]" in printed and KEY not in printed
    assert KEY in str(result)  # callers still get the original error


def test_exception_that_needs_more_than_a_message_is_logged_as_text(caplog):
    class ProviderError(Exception):
        def __init__(self, *, body):
            self.body = body

        def __str__(self):
            return f"body {self.body}"

    record = _log_error(ProviderError(body=KEY), caplog)
    assert record.exc_info is None
    assert "ProviderError: body [REDACTED]" in record.exc_text and KEY not in record.exc_text


def test_records_without_credentials_are_untouched(caplog, monkeypatch):
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {"test_log_redaction"})
    # A value found only in a stack frame (here, this file's name) is no credential.
    error = ValueError("plain")
    try:
        raise error
    except ValueError:
        get_logger("log_redaction_test").error("call %s failed", "x", exc_info=True)
    record = caplog.records[-1]
    assert (record.msg, record.args, record.exc_info[1]) == ("call %s failed", ("x",), error)


def test_adapter_logger_masks_credentials(caplog):
    get_logger("log_redaction_test", extra_data={"a": 1}).error("failed: %s", KEY)
    assert caplog.messages[-1] == "failed: [REDACTED]"
    assert json.loads(StructuredFormatter().format(caplog.records[-1]))["a"] == 1


@pytest.mark.parametrize("is_async", [False, True])
def test_display_error_masks_credentials(is_async):
    from rich.console import Console

    out = io.StringIO()
    console = Console(file=out, width=200)
    if is_async:
        asyncio.run(main.adisplay_error(f"401 {KEY}", console=console))
    else:
        main.display_error(f"401 {KEY}", console=console)
    assert "401 [REDACTED]" in out.getvalue()
    assert KEY not in out.getvalue()
    assert main.error_logs[-1] == "401 [REDACTED]"


@pytest.mark.parametrize("is_async", [False, True])
def test_display_error_masks_before_it_shortens(is_async, monkeypatch):
    from rich.console import Console

    value = "A1" * 16
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {value})
    message, console = "x " * 9984 + "y" + value, Console(file=io.StringIO())
    if is_async:
        asyncio.run(main.adisplay_error(message, console=console))
    else:
        main.display_error(message, console=console)
    assert main.error_logs[-1].endswith("y[REDACTED]")


@pytest.mark.parametrize("is_async", [False, True])
def test_structured_output_error_is_masked_in_log(is_async, caplog):
    from praisonaiagents.llm.openai_client import OpenAIClient

    client = OpenAIClient(api_key="not-a-key")
    error = RuntimeError(f"401 {KEY}")
    with pytest.raises(RuntimeError) as raised:
        if is_async:
            client._async_client = MagicMock()
            client._async_client.beta.chat.completions.parse = AsyncMock(side_effect=error)
            asyncio.run(client.aparse_structured_output([], dict))
        else:
            client._sync_client = MagicMock()
            client._sync_client.beta.chat.completions.parse.side_effect = error
            client.parse_structured_output([], dict)
    assert raised.value is error
    assert "401 [REDACTED]" in caplog.text
    assert KEY not in caplog.text


@pytest.mark.parametrize("name", [
    "praisonai.agents_generator", "praisonai_bot.bots.telegram", "praisonai_code.cli", "praisonaiagents.plain",
])
def test_every_package_logger_masks_credentials(name, caplog):
    logger = logging.getLogger(name)  # as those packages create theirs
    logger.error("failed: %s for password=%s, tokens=%d", Exception(KEY), "x1" * 4, 1234)
    try:
        raise RuntimeError(f"401 {KEY}")
    except RuntimeError:
        logger.exception("call failed")
    assert caplog.messages[0] == "failed: [REDACTED] for password=[REDACTED], tokens=1234"
    assert KEY not in caplog.text and "RuntimeError: 401 [REDACTED]" in caplog.text


def test_other_loggers_and_record_factories_are_left_alone(caplog, monkeypatch):
    from praisonaiagents import _logging

    class HostRecord(logging.LogRecord):
        pass

    logging.getLogger("host.app").error(f"password={KEY}")
    assert caplog.messages == [f"password={KEY}"]
    monkeypatch.setattr(logging, "_logRecordFactory", HostRecord)
    _logging._mask_package_records()
    installed = logging.getLogRecordFactory()
    _logging._mask_package_records()
    assert logging.getLogRecordFactory() is installed
    logging.getLogger("praisonai.x").error(f"password={KEY}", extra={"extra_data": {"password": KEY}})
    assert isinstance(caplog.records[-1], HostRecord)
    assert caplog.messages[-1] == "password=[REDACTED]"
    assert caplog.records[-1].extra_data == {"password": "[REDACTED]"}


def test_reloading_keeps_one_record_factory(monkeypatch):
    from praisonaiagents import _logging

    monkeypatch.setattr(logging, "_logRecordFactory", logging.LogRecord)
    _logging._mask_package_records()
    installed = logging.getLogRecordFactory()
    importlib.reload(_logging)
    assert logging.getLogRecordFactory() is installed


def test_source_lines_of_a_masked_error_stay_readable(caplog):
    def connect(password):
        raise RuntimeError(f"401 {password}")

    pw = KEY
    try:
        connect(password=pw)
    except RuntimeError:
        get_logger("log_redaction_test").exception("call failed")
    record = caplog.records[-1]
    assert record.exc_info[0] is RuntimeError and str(record.exc_info[1]) == "401 [REDACTED]"
    assert "connect(password=pw)" in caplog.text and KEY not in caplog.text


@pytest.fixture
def registered(monkeypatch):
    value = "Zebra9" + "quartz77"
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {value})
    return value


def _printed(record):
    from rich.console import Console
    from rich.logging import RichHandler

    out = io.StringIO()
    RichHandler(rich_tracebacks=True, console=Console(file=out, width=200)).emit(record)
    return [logging.Formatter().format(record), StructuredFormatter().format(record), out.getvalue()]


def test_extra_data_is_masked_in_a_copy(caplog, registered):
    extra = {"url": f"at {KEY}", "nested": [{"v": (registered, 1)}], "password": "plain-words", "token": "beautiful", "n": 5}
    before = repr(extra)
    get_logger("log_redaction_test", extra_data=extra).error("x")
    out = json.loads(StructuredFormatter().format(caplog.records[-1]))
    assert {k: out[k] for k in extra} == {
        "url": "at [REDACTED]", "nested": [{"v": ["[REDACTED]", 1]}], "password": "[REDACTED]", "token": "beautiful", "n": 5}
    assert repr(extra) == before
    plain = {"component": "memory", "ids": [1, 2]}
    get_logger("log_redaction_test", extra_data=plain).error("x")
    assert caplog.records[-1].extra_data is plain
    get_logger("log_redaction_test", extra_data={"password": " two words"}).error("x")
    assert caplog.records[-1].extra_data == {"password": "[REDACTED]"}


@pytest.mark.skipif(sys.version_info < (3, 11), reason="exception groups")
@pytest.mark.parametrize("shape", ["wide", "deep", "cause", "cycle"])
@pytest.mark.parametrize("name", ["praisonaiagents.log_redaction_test", "praisonai.groups"])
def test_every_member_of_an_exception_group_is_checked(name, shape, caplog, registered):
    get_logger("log_redaction_test")
    member = ValueError(f"at {registered}")
    if shape == "cause":
        member, member.__cause__ = ValueError("outer"), member
    if shape == "cycle":
        member.__context__ = other = ValueError("other")
        other.__context__ = member
    error = ExceptionGroup("g", [ValueError(str(i)) for i in range(20)] + [member])  # noqa: F821
    for _ in range(12 if shape == "deep" else 0):
        error = ExceptionGroup("g", [error])  # noqa: F821
    try:
        raise error
    except Exception:
        logging.getLogger(name).exception("call failed")
    outputs = _printed(caplog.records[-1])
    assert all("ExceptionGroup" in out and registered not in out for out in outputs)
    assert registered in str(member) or registered in str(member.__cause__)


@pytest.mark.parametrize("shape", ["group", "cause"])
def test_error_check_time_grows_linearly(shape):
    import time

    from praisonaiagents._logging import _error_text

    if shape == "group" and sys.version_info < (3, 11):
        pytest.skip("exception groups")

    def seconds(depth):
        error = ValueError("innermost")
        for _ in range(depth):
            cause = error
            error = ExceptionGroup("g", [cause]) if shape == "group" else ValueError("outer")  # noqa: F821
            error.__cause__ = None if shape == "group" else cause
        start = time.perf_counter()
        assert "innermost" in _error_text(error)
        return time.perf_counter() - start

    assert seconds(4000) < 40 * seconds(400) + 0.2


def test_all_texts_of_an_error_are_checked(caplog, registered):
    class Unreadable(Exception):
        def __str__(self):
            raise RuntimeError

    noted, syntax = ValueError("a"), SyntaxError("bad", ("f.py", 1, 1, f"x = {registered}"))
    noted.__notes__ = [f"at {registered}"]
    for error in (noted, syntax):
        error.__cause__ = Unreadable()
        get_logger("log_redaction_test").error("failed", exc_info=error)
        text = logging.Formatter().format(caplog.records[-1])
        assert registered not in text and "[REDACTED]" in text


class _Unreadable(str):
    def __str__(self):
        raise RuntimeError


class _NoLength(list):
    def __len__(self):
        raise RuntimeError


class _Proxy(Exception):
    def __getattr__(self, name):
        raise KeyError(name)


class _NoText(Exception):
    @property
    def exceptions(self):
        raise RuntimeError


@pytest.mark.parametrize("kind,notes", [
    (ValueError, [_Unreadable("a"), "at {0}"]), (ValueError, _NoLength(["at {0}"])), (_Proxy, None), (_NoText, None),
])
def test_unreadable_parts_do_not_stop_the_masking(kind, notes, caplog, registered):
    error = kind(f"bad {registered}")
    if notes is not None:
        error.__notes__ = type(notes)(n if type(n) is _Unreadable else n.format(registered) for n in notes)
    get_logger("log_redaction_test").error("failed", exc_info=error, extra={"extra_data": {"k": registered}},
                                           stack_info=True)
    record = caplog.records[-1]
    assert registered not in logging.Formatter().format(record)
    assert record.extra_data == {"k": "[REDACTED]"}


def test_an_unreadable_source_line_is_masked(caplog, registered):
    error = SyntaxError("bad", ("a.py", 1, 1, _Unreadable(f"x = {registered}")))
    get_logger("log_redaction_test").error("failed", exc_info=error)
    assert registered not in logging.Formatter().format(caplog.records[-1])


@pytest.mark.parametrize("exc_info", [(), (None, None, None), False])
def test_a_record_without_an_error_is_logged(exc_info, caplog):
    get_logger("log_redaction_test").error("failed", exc_info=exc_info)
    assert caplog.records[-1].getMessage() == "failed"


def test_a_record_made_while_python_stops_is_logged():
    code = (
        "import logging; logging.basicConfig(); from praisonaiagents._logging import get_logger\n"
        "class Client:\n"
        "    def __del__(self, log=get_logger('client')): log.warning('client not closed')\n"
        "client = Client()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "client not closed" in done.stderr and "ImportError" not in done.stderr


@pytest.mark.skipif(sys.version_info < (3, 11), reason="exception groups")
def test_a_value_of_many_lines_is_masked_in_a_group(caplog, monkeypatch):
    value = "first-line-x1\nsecond-line-x2"
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {value})
    get_logger("log_redaction_test").error(
        "failed", exc_info=ExceptionGroup("g", [ValueError(f"bad {value}")]))  # noqa: F821
    text = logging.Formatter().format(caplog.records[-1])
    assert "second-line" not in text and "ValueError: bad [REDACTED]" in text


@pytest.mark.parametrize("line", ["raise ValueError('plain') if '{0}' else None", "x = '{0}'; y = 1\n    raise ValueError('plain')"])
def test_a_registered_value_in_a_source_line_is_masked(line, tmp_path, caplog, registered):
    path = tmp_path / "job.py"
    path.write_text("def run():\n    " + line.format(registered) + "\n")
    scope = {}
    exec(compile(path.read_text(), str(path), "exec"), scope)
    try:
        scope["run"]()
    except ValueError:
        get_logger("log_redaction_test").error("call failed", exc_info=True, stack_info=True)
    outputs = _printed(caplog.records[-1])
    assert all("ValueError: plain" in out and "job.py" in out and registered not in out for out in outputs)


class _ApiError(Exception):
    def __init__(self, *, body, response):
        self.body, self.response = body, response

    def __str__(self):
        return f"api: {self.body}"


_CLEAN_ERRORS = {
    "ValueError": lambda: ValueError("plain"),
    "KeyError": lambda: KeyError("plain"),
    "FileNotFoundError": lambda: FileNotFoundError(2, "plain", "a.txt"),
    "_ApiError": lambda: _ApiError(body="plain", response=object()),
}
if sys.version_info >= (3, 11):
    _CLEAN_ERRORS["ExceptionGroup"] = lambda: ExceptionGroup("plain", [KeyError("member")])  # noqa: F821


@pytest.mark.parametrize("name", _CLEAN_ERRORS)
@pytest.mark.parametrize("body", [
    "    value = '{0}'\n    raise make()\n",
    "    try:\n        raise ValueError('{0}')\n    except ValueError as error:\n        raise make() from error\n",
    "    try:\n        raise ValueError(value)\n    except ValueError:\n        raise make() from None\n",
])
def test_handlers_get_the_error_when_its_own_text_is_clean(name, body, tmp_path, caplog, registered):
    path = tmp_path / "job.py"
    path.write_text("def outer():\n    run()\n\n\n\n\n\ndef run():\n" + body.format(registered))
    scope = {"make": _CLEAN_ERRORS[name], "value": registered}
    exec(compile(path.read_text(), str(path), "exec"), scope)
    try:
        scope["outer"]()
    except Exception as raised:
        error, frames = raised, traceback.format_tb(raised.__traceback__)
        get_logger("log_redaction_test").error("call failed", exc_info=True)
    record = caplog.records[-1]
    if name == "_ApiError" and "from error" in body:  # its text needs attributes, which can repeat a masked value
        assert record.exc_info is None and "api: plain" in record.exc_text and registered not in record.exc_text
        return
    kind, given, tb = record.exc_info
    assert kind is type(given) is type(error) and str(given) == str(error)
    assert getattr(given, "body", None) == getattr(error, "body", None)
    assert "outer" in [frame.name for frame in traceback.extract_tb(tb)]
    # A handler that formats the error itself reads the source lines from disk.
    for text in ("".join(traceback.format_exception(kind, given, tb)), *_printed(record)):
        assert name in text and "job.py" in text and registered not in text
    assert "in run" in record.exc_text
    assert given is not error and traceback.format_tb(error.__traceback__) == frames
    assert not hasattr(error, "__notes__")


@pytest.mark.skipif(sys.version_info < (3, 11), reason="exception groups")
def test_a_masked_group_keeps_its_margins(caplog, registered):
    get_logger("log_redaction_test").error("failed", exc_info=ExceptionGroup("g", [  # noqa: F821
        _ApiError(body=registered, response=None), ValueError("b")]))
    record = caplog.records[-1]
    assert "    | " in record.exc_text and "_ApiError: api: [REDACTED]" in record.exc_text
    assert registered not in record.exc_text


def test_only_loggers_of_this_project_are_masked(caplog):
    from pathlib import Path

    from praisonaiagents._logging import _PACKAGES

    source = Path(__file__).resolve().parents[4]
    if (source / "praisonai-bot").is_dir():
        assert _PACKAGES == {path.parent.name for path in source.glob("praisonai*/praisonai*/__init__.py")}
    for name in ("praisonaiapp", "praisonai_myapp", "praisonai_myapp.db", "praisonai-app"):
        logging.getLogger(name).error(f"password={KEY}")
        assert caplog.messages[-1] == f"password={KEY}" and not logging.getLogger(name).filters
    for name in _PACKAGES:
        for logger in (logging.getLogger(name), logging.getLogger(f"{name}.x")):
            logger.error(f"password={KEY}")
            assert caplog.messages[-1] == "password=[REDACTED]"


def test_a_plain_message_skips_the_patterns(caplog, monkeypatch, registered):
    monkeypatch.setattr("praisonaiagents.secrets.redact_outbound", MagicMock(side_effect=AssertionError))
    get_logger("log_redaction_test").error("step 3: wrote 5 lines at %s", registered)
    assert caplog.messages[-1] == "step 3: wrote 5 lines at [REDACTED]"


def test_the_quick_check_finds_every_pattern():
    import re

    from praisonaiagents import secrets
    from praisonaiagents._logging import _mask

    pem = "-----BEGIN {0}PRIVATE KEY-----\nabc\n-----END {0}PRIVATE KEY-----"
    samples = [KEY, "sk-ab****yz", "AKIA" + "A1" * 8, *(f"gh{c}_" + "a1" * 10 for c in "pousr"),
               "github_pat_" + "a1" * 12, "AIza" + "a" * 35, *(f"xox{c}-" + "1" * 12 for c in "baprs"),
               *(start + "a1" * 10 for start in ("tvly-", "xai-", "gsk_", "hf_")),
               "Bearer " + "a1" * 10, "eyJ" + "a" * 9 + ".b." + "c" * 9, pem.format(""), pem.format("RSA ")]
    for pattern in secrets._CREDENTIAL_SHAPE_PATTERNS:  # a new pattern needs a sample here
        assert any(re.search(pattern, sample) for sample in samples), pattern
    names = ["password", "passwd", "PASSPHRASE", "passcode", "pwd", "client_secret", "\u017fecret", "token",
             "authorization", *(f"{word}_key" for word in (
                 "api", "access", "private", "signing", "encryption", "account", "master", "auth")), "api\u212aey"]
    samples += ["db://me:x1y2z3@host", *(f"{name}={'x1' * 6}" for name in names)]
    for sample in samples:
        assert _mask(f"at {sample}") == redact_outbound(f"at {sample}", assignments=True) != f"at {sample}"
