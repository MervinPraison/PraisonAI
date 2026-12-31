"""What the user sees when a turn calls tools.

The chat path had no test at all, which is why this shipped: a turn whose tools
all ran and succeeded was reported to the user as "the engine produced no
output". The published praisonaiagents 1.7.1 ends the stream after running
tools without ever asking the model for its answer, so the generator yields
nothing -- and the engine could not tell that apart from a turn where nothing
happened.

The agent is stubbed. These tests never reach a provider and never need a key:
the point is what the engine does with a given stream, not what a model says.
"""

import concurrent.futures
import contextvars
import json
import logging
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_HOME = tempfile.mkdtemp(prefix="praison-chat-test-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ.setdefault("PRAISONAI_KEYCHAIN_SERVICE", "ai.praison.desktop.test")

import server                                            # noqa: E402


class StubAgent:
    """An agent whose stream is whatever the test says it is.

    It records the history it was given, because what the model is shown is the
    thing under test.
    """

    def __init__(self, chunks=(), tools=()):
        self.chunks = list(chunks)
        self.tools = list(tools)
        self.started = 0
        self.chat_history = []
        self.seen_history = None
        self.seen_kwargs = None
        self.seen_prompt = None
        self.seen_attachments = None

    def _append_to_chat_history(self, message):
        self.chat_history.append(message)

    def start(self, prompt, stream=True, **kwargs):
        self.started += 1
        self.seen_history = list(self.chat_history)
        self.seen_kwargs = dict(kwargs)
        self.seen_prompt = prompt
        self.seen_attachments = kwargs.get("attachments")
        # Tools "run" before the model's answer would arrive, exactly as the
        # display callback records them during a real turn.
        for tool in self.tools:
            server._tool_queue().append(tool)
        for chunk in self.chunks:
            yield chunk


def _tool(name="current_time", ok=True, output="2026-08-27 00:13:35"):
    return {"call_id": f"c-{name}", "name": name, "args": {},
            "ok": ok, "output": output, "seconds": 0.01}


class ChatStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = server.EngineServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(_HOME, ignore_errors=True)

    def setUp(self):
        server._agents.clear()
        server._tool_queue().clear()

    def _install(self, chunks=(), tools=()):
        agent = StubAgent(chunks, tools)
        # _get_agent returns from this cache when the key is present, so this
        # replaces the agent without the real one ever being constructed.
        server._agents["t"] = agent
        server._agents["t\x00notools"] = agent
        return agent

    def _chat(self, prompt="what is the current time"):
        """POST /chat and return the SSE frames as (event, data) pairs."""
        body = json.dumps({"prompt": prompt, "chat_id": "t", "session": "t"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        frames, kind = [], None
        with urllib.request.urlopen(req, timeout=30) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: ") and kind:
                    frames.append((kind, json.loads(line[6:] or "{}")))
                    kind = None
        return frames

    # -- the reported bug ------------------------------------------------

    def test_a_turn_whose_tools_ran_is_not_reported_as_no_output(self):
        self._install(chunks=(), tools=[_tool()])
        frames = self._chat()
        kinds = [k for k, _ in frames]
        errors = [d for k, d in frames if k == "error"]
        self.assertTrue(errors, f"no error was reported at all: {kinds}")
        self.assertNotEqual(
            errors[0].get("kind"), "empty",
            "a turn whose tools all ran was reported as producing nothing")
        self.assertEqual(errors[0].get("kind"), "no_answer")

    def test_the_tool_results_are_still_shown_when_the_answer_never_comes(self):
        # The work happened. Losing it is the part the user actually feels.
        self._install(chunks=(), tools=[_tool(output="2026-08-27 00:13:35")])
        frames = self._chat()
        kinds = [k for k, _ in frames]
        self.assertIn("tool_call", kinds, f"the tool call was never shown: {kinds}")
        self.assertIn("tool_result", kinds, f"the tool result was never shown: {kinds}")
        results = [d for k, d in frames if k == "tool_result"]
        self.assertEqual(results[0]["output"], "2026-08-27 00:13:35")

    def test_a_stream_that_yielded_something_first_still_counts_its_tools(self):
        # Every tool-then-die test above uses chunks=(), which is the one path
        # where the loop body never runs -- so the drain inside the loop was
        # never exercised and its discarded return value went unnoticed. One
        # frame of anything is enough to take the other path.
        self._install(chunks=[{"type": "reasoning", "text": "thinking"}], tools=[_tool()])
        frames = self._chat()
        errors = [d for k, d in frames if k == "error"]
        self.assertTrue(errors, "no error was reported")
        self.assertEqual(
            errors[0].get("kind"), "no_answer",
            "a stream that yielded a non-text frame lost its tool count")
        self.assertIn("1 tool call(s)", errors[0]["message"])

    def test_an_empty_text_chunk_does_not_lose_the_tool_count(self):
        self._install(chunks=[""], tools=[_tool()])
        errors = [d for k, d in self._chat() if k == "error"]
        self.assertTrue(errors, "no error was reported")
        self.assertEqual(errors[0].get("kind"), "no_answer")

    def test_tools_are_counted_once_not_twice(self):
        # The queue is drained in two places now. Counting the same event in
        # both would inflate the number the user is shown.
        self._install(chunks=[{"type": "reasoning", "text": "x"}],
                      tools=[_tool("a"), _tool("b")])
        errors = [d for k, d in self._chat() if k == "error"]
        self.assertIn("2 tool call(s)", errors[0]["message"])

    def test_the_message_says_how_many_tools_ran(self):
        self._install(chunks=(), tools=[_tool("a"), _tool("b")])
        errors = [d for k, d in self._chat() if k == "error"]
        self.assertIn("2 tool call(s)", errors[0]["message"])

    # -- the failures that must still look like failures -----------------

    def test_a_turn_that_did_nothing_at_all_is_still_empty(self):
        self._install(chunks=(), tools=())
        errors = [d for k, d in self._chat() if k == "error"]
        self.assertEqual(errors[0].get("kind"), "empty",
                         "a genuinely empty turn must not be excused as no_answer")

    # -- the paths that already worked must keep working -----------------

    def test_a_plain_text_turn_still_streams_and_ends(self):
        self._install(chunks=["The current time ", "is 00:13:35."])
        frames = self._chat()
        kinds = [k for k, _ in frames]
        self.assertIn("delta", kinds)
        self.assertIn("end", kinds)
        self.assertNotIn("error", kinds, f"a good turn reported an error: {kinds}")
        text = "".join(d.get("text", "") for k, d in frames if k == "delta")
        self.assertEqual(text, "The current time is 00:13:35.")

    def test_a_tool_turn_that_does_answer_shows_both(self):
        # The success path drains the tool queue too. This is a regression
        # guard: the drain used to live only in the success branch, and moving
        # it must not have lost it.
        self._install(chunks=["It is 00:13:35."], tools=[_tool()])
        frames = self._chat()
        kinds = [k for k, _ in frames]
        self.assertIn("tool_result", kinds, f"tools vanished on the success path: {kinds}")
        self.assertIn("delta", kinds)
        self.assertIn("end", kinds)
        self.assertNotIn("error", kinds)


class HistoryAcrossSessions(unittest.TestCase):
    """Reopening a chat must not hand the model a blank slate.

    The transcript on disk is what the sidebar renders; the agent's
    chat_history is what the model is shown. Nothing copied one into the other,
    and the agent cache does not survive a restart, a settings change, or the
    tools toggle. So the user saw their whole conversation on screen while the
    model answered "I don't have access to your previous questions."
    """

    @classmethod
    def setUpClass(cls):
        cls.server = server.EngineServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        server._agents.clear()
        server._tool_queue().clear()
        # One transcript per test: these persist to disk, so a shared id let
        # one test's turns leak into the next one's replay.
        self.chat = f"revisited-{self._testMethodName}"

    def _say(self, prompt, chunks, tools_on=True):
        agent = StubAgent(chunks)
        key = self.chat if tools_on else self.chat + "\x00notools"
        server._agents[key] = agent
        body = json.dumps({"prompt": prompt, "chat_id": self.chat,
                           "session": self.chat, "tools": tools_on}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()
        return agent

    def _roles_and_text(self, agent):
        return [(m["role"], m["content"]) for m in (agent.seen_history or [])]

    def test_a_returning_session_is_given_the_earlier_turns(self):
        self._say("what tools do you have", ["I have current_time."])
        # Navigating away and back drops the cached agent -- as a restart, a
        # settings change or the tools toggle all do.
        server._agents.clear()
        agent = self._say("what were my previous questions", ["You asked about tools."])
        seen = self._roles_and_text(agent)
        self.assertTrue(seen, "the model was given no history at all")
        self.assertIn(("user", "what tools do you have"), seen)
        self.assertIn(("assistant", "I have current_time."), seen)

    def test_the_replay_is_in_order(self):
        self._say("first", ["one"])
        self._say("second", ["two"])
        server._agents.clear()
        agent = self._say("third", ["three"])
        roles = [r for r, _ in self._roles_and_text(agent)]
        texts = [t for _, t in self._roles_and_text(agent)]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant"])
        self.assertEqual(texts, ["first", "one", "second", "two"])

    def test_an_agent_that_already_has_history_is_not_replayed_over(self):
        # Mid-session the agent already holds the turns, including tool
        # messages the transcript never stored. Replaying would duplicate them.
        self._say("first", ["one"])
        agent = StubAgent(["two"])
        agent._append_to_chat_history({"role": "user", "content": "first"})
        agent._append_to_chat_history({"role": "assistant", "content": "one"})
        server._agents[self.chat] = agent
        body = json.dumps({"prompt": "second", "chat_id": self.chat,
                           "session": self.chat}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()
        self.assertEqual(len(agent.seen_history), 2,
                         f"history was duplicated: {agent.seen_history}")

    def test_toggling_tools_does_not_lose_the_conversation(self):
        # The tools flag keys a different agent for the same session.
        self._say("what tools do you have", ["I have current_time."], tools_on=True)
        agent = self._say("and now", ["Sure."], tools_on=False)
        self.assertIn(("user", "what tools do you have"), self._roles_and_text(agent))

    def test_a_chat_with_no_transcript_starts_clean(self):
        agent = StubAgent(["hi"])
        server._agents["brand-new"] = agent
        body = json.dumps({"prompt": "hello", "chat_id": "brand-new",
                           "session": "brand-new"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()
        self.assertEqual(agent.seen_history, [])

    def test_a_failed_turn_is_not_replayed_as_an_empty_answer(self):
        # A turn that errored leaves nothing useful; feeding an empty
        # assistant message back teaches the model that silence is fine.
        self._say("first", ["one"])
        path = pathlib.Path(server.DATA_DIR) / "chats" / f"{self.chat}.json"
        chat = json.loads(path.read_text())
        chat["messages"].append({"role": "assistant", "content": "   "})
        path.write_text(json.dumps(chat))
        server._agents.clear()
        agent = self._say("second", ["two"])
        self.assertTrue(all(t.strip() for _, t in self._roles_and_text(agent)),
                        f"a blank turn was replayed: {agent.seen_history}")


class ReasoningEffortReachesTheModel(unittest.TestCase):
    """The GUI setting must actually arrive at the turn.

    reasoning_effort is a first-class Agent kwarg -- the engine forwards it
    through start() alongside temperature/top_p, and only when the user chose a
    real level. "off" is the default no-op and must not be sent, or it would
    override a provider default the user never touched.
    """

    @classmethod
    def setUpClass(cls):
        cls.server = server.EngineServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        server._agents.clear()
        server._tool_queue().clear()
        self._orig = server.load_settings

    def tearDown(self):
        server.load_settings = self._orig

    def _install(self):
        agent = StubAgent(chunks=["ok"])
        server._agents["t"] = agent
        server._agents["t\x00notools"] = agent
        return agent

    def _chat(self):
        body = json.dumps({"prompt": "hi", "chat_id": "t", "session": "t"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()

    def test_a_chosen_level_is_forwarded_to_start(self):
        server.load_settings = lambda: dict(self._orig(), reasoning_effort="high")
        agent = self._install()
        self._chat()
        self.assertEqual(agent.seen_kwargs.get("reasoning_effort"), "high",
                         "the GUI reasoning_effort never reached the turn")

    def test_off_is_the_default_and_is_not_sent(self):
        # Forwarding "off" unasked would override a provider default the user
        # never touched, exactly as sending temperature=0.7 unasked would.
        agent = self._install()
        self._chat()
        self.assertNotIn("reasoning_effort", agent.seen_kwargs,
                         "the no-op default was forwarded and overrode the provider")

    def test_the_setting_round_trips_through_save(self):
        # It is a real storage key, not a value dropped by load_settings.
        server.save_settings({"reasoning_effort": "low"})
        self.assertEqual(server.load_settings()["reasoning_effort"], "low")
        server.save_settings({"reasoning_effort": "off"})


class FetchUrlDoesNotFollowRedirects(unittest.TestCase):
    """The approval card names one URL; the fetch must not reach another.

    urllib.request.urlopen follows 3xx by default, so a page the user approved
    could 302 the fetch to any host or port -- including this engine on
    loopback -- and its body would land back in the model's context under an
    approval that never named it. This stands up two servers: A returns a 302
    to B, B returns a secret. The gate is set to allow, and A's URL is
    fetched. The secret from B must not come back.
    """

    def _fetch_url(self):
        """The fetch_url closure out of _builtin_tools()."""
        for tool in server._builtin_tools():
            if getattr(tool, "__name__", "") == "fetch_url":
                return tool
        self.fail("fetch_url is no longer a builtin tool")

    def setUp(self):
        server._tool_queue().clear()
        # approval_mode "never" makes the gate allow without a stream to ask on.
        self._orig = server.load_settings
        server.load_settings = lambda: dict(self._orig(), approval_mode="never")

        secret = "SECRET-BODY-9c1f"
        # A request reaching B is a breach on its own -- the fetch is a side
        # effect (it can trigger actions, log the caller, exhaust rate limits)
        # regardless of whether its body ever comes back. So the test records
        # that B was contacted, not just that its body leaked.
        b_hits = []

        class _Secret(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: A003 - quiet
                pass

            def do_GET(inner):  # noqa: N805
                b_hits.append(inner.path)
                inner.send_response(200)
                inner.send_header("Content-Length", str(len(secret)))
                inner.end_headers()
                inner.wfile.write(secret.encode())

        self.secret = secret
        self.b_hits = b_hits
        self.b = ThreadingHTTPServer(("127.0.0.1", 0), _Secret)
        b_url = f"http://127.0.0.1:{self.b.server_address[1]}/leak"

        class _Redirect(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: A003 - quiet
                pass

            def do_GET(inner):  # noqa: N805
                inner.send_response(302)
                inner.send_header("Location", b_url)
                inner.send_header("Content-Length", "0")
                inner.end_headers()

        self.a = ThreadingHTTPServer(("127.0.0.1", 0), _Redirect)
        self.a_url = f"http://127.0.0.1:{self.a.server_address[1]}/blog"
        for srv in (self.a, self.b):
            threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()

    def tearDown(self):
        server.load_settings = self._orig
        for srv in (self.a, self.b):
            srv.shutdown()
            srv.server_close()

    def test_a_redirect_does_not_reach_the_unapproved_target(self):
        result = self._fetch_url()(self.a_url)
        self.assertNotIn(self.secret, result,
                         "the approved URL redirected to an unapproved host "
                         "and its body was returned anyway")
        self.assertEqual(self.b_hits, [],
                         "the unapproved redirect target was contacted at all")

    def test_the_body_of_the_approved_url_still_comes_back(self):
        # A page that does not redirect must still be fetched normally.
        result = self._fetch_url()(f"http://127.0.0.1:{self.b.server_address[1]}/leak")
        self.assertIn(self.secret, result,
                      "a direct, approved fetch stopped working")


class ImageAttachmentsReachTheModel(unittest.TestCase):
    """A dropped image must reach a vision model as bytes, not stringified text.

    The desktop read every file with ``f.text()`` and folded the result into the
    prompt string, so an image arrived as a wall of mojibake and never touched
    the multimodal path. Here the UI's data: URL for a 1x1 PNG is posted as an
    attachment; the engine must forward it as ``attachments=`` and keep it out of
    the prompt the model is shown.
    """

    # A real 1x1 transparent PNG as the UI's FileReader would produce it.
    PNG_DATA_URL = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
        "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )

    @classmethod
    def setUpClass(cls):
        cls.server = server.EngineServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        server._agents.clear()
        server._tool_queue().clear()

    def _install(self, chunks=("ok",)):
        agent = StubAgent(chunks)
        server._agents["img"] = agent
        return agent

    def _post(self, attachments, prompt="what is in this image"):
        body = json.dumps({"prompt": prompt, "chat_id": "img", "session": "img",
                           "attachments": attachments}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()

    def test_the_image_is_forwarded_as_an_attachment(self):
        agent = self._install()
        self._post([{"name": "bug.png", "url": self.PNG_DATA_URL}])
        self.assertEqual(agent.seen_attachments, [self.PNG_DATA_URL],
                         "the image never reached the agent as an attachment")

    def test_the_image_bytes_are_not_pasted_into_the_prompt(self):
        agent = self._install()
        self._post([{"name": "bug.png", "url": self.PNG_DATA_URL}])
        self.assertNotIn("base64", agent.seen_prompt,
                         "the image was stringified into the prompt")
        self.assertNotIn("bug.png", agent.seen_prompt,
                         "the image was folded into the prompt as text")

    def test_text_files_still_go_into_the_prompt(self):
        agent = self._install()
        self._post([{"name": "notes.txt", "text": "hello world"}])
        self.assertIn("hello world", agent.seen_prompt,
                      "a text attachment stopped reaching the prompt")
        self.assertIsNone(agent.seen_attachments,
                          "a text file was mis-routed to the multimodal path")


class ContextVarEmitterPropagation(unittest.TestCase):
    """Worker threads spawned with copy_context must inherit the SSE emitter."""

    def setUp(self):
        self._orig_settings = server.load_settings
        server.load_settings = lambda: dict(self._orig_settings(), approval_mode="ask")
        server._clear_emitter()
        server._tool_queue().clear()

    def tearDown(self):
        server.load_settings = self._orig_settings
        server._clear_emitter()
        server._tool_queue().clear()

    def _builtin(self, name):
        for fn in server._builtin_tools():
            if fn.__name__ == name:
                return fn
        self.fail(f"missing builtin tool: {name}")

    def test_gate_emits_approval_request_from_executor_worker_thread(self):
        emitted = []
        lock = threading.Lock()

        def fake_emit(event, payload):
            with lock:
                emitted.append((event, payload))
            if event == "approval_request":
                threading.Thread(
                    target=lambda: server.resolve_approval(payload["approval_id"], "allow"),
                    daemon=True,
                ).start()

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
            fh.write("worker-thread-ok")
            file_path = fh.name
        self.addCleanup(lambda: os.unlink(file_path))

        server._set_emitter(fake_emit)
        ctx = contextvars.copy_context()
        read_file = self._builtin("read_file")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(ctx.run, read_file, file_path).result(timeout=10)

        self.assertEqual(result, "worker-thread-ok")
        approvals = [p for e, p in emitted if e == "approval_request"]
        self.assertEqual(len(approvals), 1, f"expected approval_request from worker thread, got {emitted}")
        self.assertEqual(approvals[0]["name"], "read_file")


class OnToolCallHardening(unittest.TestCase):
    """Fallback _on_tool_call parses legacy messages, skips pre-calls, and flags errors."""

    def setUp(self):
        server._reset_tool_queue()
        self._live_tok = server._current_live_tools.set({"seen": False, "count": 0})

    def tearDown(self):
        server._current_live_tools.reset(self._live_tok)
        server._tool_queue().clear()

    def test_ignores_pre_call_notice_without_output(self):
        server._on_tool_call(message="Calling function: list_directory", tool_name=None, tool_output=None)
        self.assertEqual(server._tool_queue(), [])

    def test_extracts_name_and_output_from_returned_message(self):
        server._on_tool_call(
            message="Function list_directory returned: f README.md",
            tool_name=None,
            tool_output=None,
        )
        q = server._tool_queue()
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0]["name"], "list_directory")
        self.assertEqual(q[0]["output"], "f README.md")
        self.assertTrue(q[0]["ok"])

    def test_marks_declined_and_error_outputs_not_ok(self):
        for err_text in (
            "The user declined this tool call.",
            "No such file: /tmp/missing.txt",
            "Not a directory: /tmp/notadir",
            "No workspace folder is open. Ask the user to open a folder in the Workspace pane or provide an absolute path.",
            "Fetch failed: URLError: refused",
            "Web search failed: TimeoutError: timed out",
            "File too large (999999 bytes); read a smaller file.",
        ):
            server._tool_queue().clear()
            server._on_tool_call(
                message=f"Function read_file returned: {err_text}",
                tool_name=None,
                tool_output=None,
            )
            q = server._tool_queue()
            self.assertEqual(len(q), 1)
            self.assertFalse(q[0]["ok"], f"expected ok=False for {err_text!r}")


class LiveStreamEmitterIntegration(unittest.TestCase):
    """agent.stream_emitter streams reasoning & tool events live without duplicating _on_tool_call."""

    @classmethod
    def setUpClass(cls):
        cls.server = server.EngineServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        server._agents.clear()
        server._tool_queue().clear()
        self.chat_id = f"live-{self._testMethodName}"

    def _chat(self, prompt="list files"):
        body = json.dumps({"prompt": prompt, "chat_id": self.chat_id, "session": self.chat_id}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        frames, kind = [], None
        with urllib.request.urlopen(req, timeout=30) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: ") and kind:
                    frames.append((kind, json.loads(line[6:] or "{}")))
                    kind = None
        return frames

    def test_live_stream_emitter_emits_reasoning_and_tools_once(self):
        class FakeEmitter:
            def __init__(self):
                self.callbacks = []

            def add_callback(self, cb):
                self.callbacks.append(cb)

            def remove_callback(self, cb):
                if cb in self.callbacks:
                    self.callbacks.remove(cb)

            def fire(self, ev):
                for cb in list(self.callbacks):
                    cb(ev)

        def _ev(name, **kwargs):
            return types.SimpleNamespace(type=types.SimpleNamespace(name=name), **kwargs)

        emitter = FakeEmitter()

        class LiveStubAgent:
            def __init__(self):
                self.stream_emitter = emitter
                self.chat_history = []

            def _append_to_chat_history(self, m):
                self.chat_history.append(m)

            def start(self, prompt, stream=True, **kwargs):
                # Emit reasoning deltas
                emitter.fire(_ev("DELTA_TEXT", content="Step 1. ", is_reasoning=True))
                emitter.fire(_ev("DELTA_TEXT", content="Step 2.", is_reasoning=True))
                # Emit two drafting deltas for the same call (must emit tool_drafting once)
                emitter.fire(_ev("DELTA_TOOL_CALL", tool_call={"index": 0, "id": "call_1", "name": "list_directory", "arguments": ""}))
                emitter.fire(_ev("DELTA_TOOL_CALL", tool_call={"index": 0, "id": "call_1", "name": "list_directory", "arguments": "{\"path\":\".\"}"}))
                # Simulate pre-call display_tool_call + live TOOL_CALL_START + TOOL_CALL_RESULT + post-call display_tool_call
                server._on_tool_call(message="Calling function: list_directory", tool_name=None, tool_output=None)
                emitter.fire(_ev("TOOL_CALL_START", tool_call={"id": "call_1", "name": "list_directory", "arguments": {"path": "."}}))
                emitter.fire(_ev(
                    "TOOL_CALL_RESULT",
                    tool_call={"id": "call_1", "name": "list_directory", "arguments": {"path": "."}, "result": "/proj:\nf README.md"},
                    metadata={"duration_ms": 40.0},
                ))
                server._on_tool_call(message="Function list_directory returned: /proj:\nf README.md", tool_name=None, tool_output=None)
                yield "Found:\n"
                yield "- README.md"

        server._agents[self.chat_id] = LiveStubAgent()
        frames = self._chat("what files exist?")

        # Callback must be detached after the turn
        self.assertEqual(emitter.callbacks, [], "stream_emitter callback leaked after turn")

        reasoning_frames = [d["text"] for k, d in frames if k == "reasoning"]
        drafting_frames = [d for k, d in frames if k == "tool_drafting"]
        call_frames = [d for k, d in frames if k == "tool_call"]
        result_frames = [d for k, d in frames if k == "tool_result"]

        self.assertEqual("".join(reasoning_frames), "Step 1. Step 2.")
        self.assertEqual(len(drafting_frames), 1)
        self.assertEqual(drafting_frames[0]["name"], "list_directory")
        self.assertEqual(len(call_frames), 1, f"duplicate tool_call frames: {call_frames}")
        self.assertEqual(call_frames[0]["call_id"], "call_1")
        self.assertEqual(call_frames[0]["args"], {"path": "."})
        self.assertEqual(len(result_frames), 1, f"duplicate tool_result frames: {result_frames}")
        self.assertEqual(result_frames[0]["call_id"], "call_1")
        self.assertTrue(result_frames[0]["ok"])
        self.assertEqual(result_frames[0]["seconds"], 0.04)

        # Verify persisted chat carries multiline content, reasoning, tools, and usage
        stored = server.load_chat(self.chat_id)
        assistant = stored["messages"][-1]
        self.assertEqual(assistant["content"], "Found:\n- README.md")
        self.assertEqual(assistant["reasoning"], "Step 1. Step 2.")
        self.assertEqual(len(assistant["tools"]), 1)
        self.assertEqual(assistant["tools"][0]["call_id"], "call_1")
        self.assertEqual(assistant["tools"][0]["name"], "list_directory")
        self.assertIn("chars", assistant["usage"])
        self.assertIn("seconds", assistant["usage"])
        self.assertIn("ttft", assistant["usage"])


class WorkspaceBuiltinToolsAndPrompt(unittest.TestCase):
    """list_directory / read_file resolve relative paths against the open workspace."""

    @classmethod
    def setUpClass(cls):
        cls.server = server.EngineServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self._orig_settings = server.load_settings
        server.load_settings = lambda: dict(self._orig_settings(), approval_mode="never")
        self._ws_dir = pathlib.Path(tempfile.mkdtemp(prefix="praison-ws-tools-")).resolve()
        (self._ws_dir / "README.md").write_text("hello workspace\nline 2", encoding="utf-8")
        (self._ws_dir / "sub").mkdir()
        (self._ws_dir / "bin.dat").write_bytes(b"\x89PNG\x00\x01\x02")
        server.save_workspace("")
        server._agents.clear()
        server._tool_queue().clear()

    def tearDown(self):
        server.save_workspace("")
        server.load_settings = self._orig_settings
        shutil.rmtree(self._ws_dir, ignore_errors=True)

    def _builtin(self, name):
        for fn in server._builtin_tools():
            if fn.__name__ == name:
                return fn
        self.fail(f"missing builtin tool: {name}")

    def test_list_directory_dot_requires_open_workspace(self):
        out = self._builtin("list_directory")(".")
        self.assertIn("No workspace folder is open", out)

    def test_list_directory_dot_lists_open_workspace_root(self):
        server.save_workspace(str(self._ws_dir))
        out = self._builtin("list_directory")(".")
        self.assertTrue(out.startswith(f"{self._ws_dir}:\n"), f"missing header: {out!r}")
        self.assertIn("d sub", out)
        self.assertIn("f README.md", out)

    def test_read_file_relative_uses_open_workspace_and_guards_binary(self):
        self.assertIn("No workspace folder is open", self._builtin("read_file")("README.md"))
        server.save_workspace(str(self._ws_dir))
        self.assertEqual(self._builtin("read_file")("README.md"), "hello workspace\nline 2")
        self.assertIn("Binary file:", self._builtin("read_file")("bin.dat"))

    def test_chat_injects_workspace_into_turn_prompt_only(self):
        server.save_workspace(str(self._ws_dir))
        agent = StubAgent(chunks=["ok"])
        cid = "ws-prompt-test"
        server._agents[cid] = agent
        body = json.dumps({"prompt": "summarize readme", "chat_id": cid, "session": cid}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
        self.assertIn(f"[Open workspace folder: {self._ws_dir}]", agent.seen_prompt)
        self.assertIn("summarize readme", agent.seen_prompt)
        # Persisted user prompt must stay clean
        stored = server.load_chat(cid)
        self.assertEqual(stored["messages"][0]["content"], "summarize readme")


class PersistenceAndEngineLog(unittest.TestCase):
    """_persist round-trips rich metadata, list_chats handles bad updated, and log() writes engine.log."""

    def test_persist_and_load_chat_round_trip_rich_fields(self):
        cid = "persist-rich-test"
        tools = [{
            "call_id": "c1",
            "name": "read_file",
            "args": {"path": "a.txt"},
            "ok": True,
            "output": "line1\nline2",
            "seconds": 0.12,
        }]
        usage = {"chars": 15, "seconds": 0.45, "ttft": 0.1}
        idx = server._persist(
            cid,
            "show a.txt",
            ["Line A\n", "Line B\n", "Line C"],
            reasoning="Let me read a.txt first.",
            tools=tools,
            usage=usage,
        )
        self.assertEqual(idx, 0)
        chat = server.load_chat(cid)
        msg = chat["messages"][1]
        self.assertEqual(msg["content"], "Line A\nLine B\nLine C")
        self.assertEqual(msg["reasoning"], "Let me read a.txt first.")
        self.assertEqual(msg["tools"], tools)
        self.assertEqual(msg["usage"], usage)
        self.addCleanup(lambda: (server.CHATS_DIR / f"{cid}.json").unlink(missing_ok=True))

    def test_persist_truncates_oversized_tool_output_and_blocks_workspace_escape(self):
        cid = "persist-cap-test"
        self.addCleanup(lambda: (server.CHATS_DIR / f"{cid}.json").unlink(missing_ok=True))
        huge = "X" * 35_000 + "TAIL-MARKER"
        server._persist(
            cid,
            "read huge",
            ["done"],
            tools=[{"call_id": "c1", "name": "read_file", "args": {"path": "big.log"}, "ok": True, "output": huge, "seconds": 0.1}],
        )
        saved_out = server.load_chat(cid)["messages"][1]["tools"][0]["output"]
        self.assertTrue(saved_out.startswith("... [truncated]\n"))
        self.assertTrue(saved_out.endswith("TAIL-MARKER"))
        self.assertLessEqual(len(saved_out), server._MAX_PERSISTED_TOOL_OUTPUT + 32)

        ws = pathlib.Path(tempfile.mkdtemp(prefix="praison-ws-escape-"))
        self.addCleanup(lambda: shutil.rmtree(ws, ignore_errors=True))
        server.save_workspace(str(ws))
        self.addCleanup(lambda: server.save_workspace(""))
        tools = {fn.__name__: fn for fn in server._builtin_tools()}
        esc_read = tools["read_file"]("../outside.txt")
        esc_list = tools["list_directory"]("..")
        self.assertIn("Path escapes open workspace folder", esc_read)
        self.assertIn("Path escapes open workspace folder", esc_list)
        self.assertTrue(server._tool_output_is_error(esc_read))
        self.assertTrue(server._tool_output_is_error(esc_list))

    def test_list_chats_tolerates_non_numeric_updated(self):
        bad_path = server.CHATS_DIR / "bad-updated.json"
        server.CHATS_DIR.mkdir(parents=True, exist_ok=True)
        bad_path.write_text(
            json.dumps({"id": "bad-updated", "title": "Odd", "updated": None, "messages": []}),
            encoding="utf-8",
        )
        self.addCleanup(lambda: bad_path.unlink(missing_ok=True))
        chats = server.list_chats()
        ids = [c["id"] for c in chats]
        self.assertIn("bad-updated", ids)

    def test_engine_log_receives_log_output(self):
        marker = "engine-log-regression-marker-9281"
        server.log(marker)
        log_file = pathlib.Path(server.DATA_DIR) / "engine.log"
        self.assertTrue(log_file.is_file(), "DATA_DIR/engine.log was not created")
        self.assertIn(marker, log_file.read_text(encoding="utf-8"))

    def test_capture_is_scoped_to_request_thread(self):
        srv = server.EngineServer(("127.0.0.1", 0), server.Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True)
        t.start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))

        other_done = threading.Event()
        entered = threading.Event()

        class EmptyAgent:
            chat_history = []

            def _append_to_chat_history(self, m):
                self.chat_history.append(m)

            def start(self, prompt, stream=True, **kwargs):
                entered.set()
                other_done.wait(timeout=5)
                if False:
                    yield ""

        cid = "capture-thread-scope"
        server._agents[cid] = EmptyAgent()
        self.addCleanup(lambda: server._agents.pop(cid, None))

        def noisy_other_thread():
            entered.wait(timeout=5)
            logging.getLogger("other.thread").error("UNRELATED-THREAD-401-API-KEY")
            other_done.set()

        bg = threading.Thread(target=noisy_other_thread, daemon=True)
        bg.start()

        body = json.dumps({"prompt": "hi", "chat_id": cid, "session": cid}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/chat", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        frames, kind = [], None
        with urllib.request.urlopen(req, timeout=30) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: ") and kind:
                    frames.append((kind, json.loads(line[6:] or "{}")))
                    kind = None
        bg.join(timeout=5)
        errors = [d for k, d in frames if k == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].get("kind"), "empty", f"leaked other-thread error: {errors}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
