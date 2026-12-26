"""Remote MCP connectors: catalog, OAuth trigger/status, health, and their tools in chat.

The engine reuses praisonai_mcp's catalog and probe and praisonaiagents'
MCPOAuthProvider. These tests stand those in with fakes so no network, browser
or token store is touched, and drive the real Handler over a socket.

Run: python -m pytest engine/test_mcp_connectors.py
"""
import asyncio
import importlib.util
import inspect
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from unittest import mock

_HOME = tempfile.mkdtemp(prefix="praison-connectors-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = "ai.praison.desktop.test." + str(os.getpid())

_spec = importlib.util.spec_from_file_location(
    "engine_server_connectors", pathlib.Path(__file__).with_name("server.py"))
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

TOKEN = "gho_CANARY-token-must-not-leak"


@dataclass(frozen=True)
class _Entry:
    id: str
    label: str
    url: str
    oauth: bool = True
    docs_url: str = ""


@dataclass
class _Result:
    ok: bool
    tools: int = 0
    server: str = ""
    error: str = ""
    names: list = field(default_factory=list)


@dataclass
class _Spec:
    name: str = ""
    url: str = None
    headers: dict = None


def _fake_mcp_modules(probe_calls, probe_result):
    entries = {"github": _Entry("github", "GitHub", "https://api.example/mcp/"),
               "deepwiki": _Entry("deepwiki", "DeepWiki", "https://wiki.example/mcp", False)}
    cat = types.ModuleType("praisonai_mcp.connect.connectors_catalog")
    cat.list_connectors = lambda: list(entries.values())
    cat.get_connector = lambda n: entries.get((n or "").strip().lower())
    probe = types.ModuleType("praisonai_mcp.connect.probe")

    def verify(spec, timeout=30.0, headers=None):
        probe_calls.append((spec, headers))
        return probe_result
    probe.verify = verify
    catalog = types.ModuleType("praisonai_mcp.connect.catalog")
    catalog.ServerSpec = _Spec
    return {"praisonai_mcp": types.ModuleType("praisonai_mcp"),
            "praisonai_mcp.connect": types.ModuleType("praisonai_mcp.connect"),
            "praisonai_mcp.connect.connectors_catalog": cat,
            "praisonai_mcp.connect.probe": probe,
            "praisonai_mcp.connect.catalog": catalog}


class _FakeProvider:
    stored = {}

    def __init__(self, row, open_browser=False):
        self.row, self.open_browser = row, open_browser

    def get_valid_token(self):
        return self.stored.get(self.row["name"])

    def ensure_authenticated(self, timeout=10.0, callback_timeout=None):
        assert self.open_browser, "interactive auth must open the browser"
        self.stored[self.row["name"]] = TOKEN
        return TOKEN


class _EngineCase(unittest.TestCase):
    def setUp(self):
        if server.MCP_PATH.exists():
            server.MCP_PATH.unlink()
        server._CONNECTOR_STATE.clear()
        _FakeProvider.stored = {}
        self.probe_calls = []
        self.probe_result = _Result(True, tools=7, server="gh")
        patches = [
            mock.patch.dict(sys.modules, _fake_mcp_modules(
                self.probe_calls, self.probe_result)),
            mock.patch.object(server, "_oauth_provider", _FakeProvider),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.httpd = server.EngineServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def call(self, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method="POST" if data else "GET",
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode()
                code = resp.status
        except urllib.error.HTTPError as exc:
            raw, code = exc.read().decode(), exc.code
        self.assertNotIn(TOKEN, raw, f"{path} leaked the OAuth token")
        return code, json.loads(raw)


class ConnectorRoutes(_EngineCase):
    def test_catalog_lists_official_connectors(self):
        code, body = self.call("/connectors/catalog")
        self.assertEqual(code, 200)
        self.assertEqual([c["id"] for c in body["connectors"]], ["github", "deepwiki"])
        self.assertEqual(set(body["connectors"][0]),
                         {"id", "label", "url", "oauth", "docs_url"})

    def test_missing_praisonai_mcp_reports_install_hint(self):
        with mock.patch.dict(sys.modules,
                             {"praisonai_mcp.connect.connectors_catalog": None}):
            code, body = self.call("/connectors/catalog")
        self.assertEqual(code, 503)
        self.assertIn("pip install praisonai-mcp", body["error"])

    def test_add_takes_url_from_catalog_only(self):
        code, _ = self.call("/connectors/add", {"id": "nope"})
        self.assertEqual(code, 400)
        code, body = self.call("/connectors/add",
                               {"id": "github", "url": "http://evil.example"})
        self.assertEqual(code, 200)
        stored = [s for s in server.load_mcp() if s["name"] == "github"]
        self.assertEqual(stored[0]["url"], "https://api.example/mcp/")

    def test_stdio_and_remote_entries_cannot_replace_each_other(self):
        code, before = self.call("/mcp", {"action": "add", "name": "github", "command": "npx"})
        self.assertEqual(code, 200)
        code, _ = self.call("/connectors/add", {"id": "github"})
        self.assertEqual(code, 409)
        self.assertEqual(server.load_mcp(), before["servers"])

        code, remote = self.call("/connectors/add", {"id": "deepwiki"})
        self.assertEqual(code, 200)
        code, _ = self.call("/mcp", {"action": "add", "name": "deepwiki", "command": "npx"})
        self.assertEqual(code, 409)
        self.assertEqual(server.load_mcp(), [*before["servers"], remote["server"]])

    def test_readding_remote_connector_preserves_previous_check(self):
        self.call("/connectors/add", {"id": "deepwiki"})
        self.call("/connectors/test", {"name": "deepwiki"})
        _, before = self.call("/connectors/status")
        self.assertEqual(before["connectors"][0]["state"], "connected")
        code, _ = self.call("/connectors/add", {"id": "deepwiki"})
        self.assertEqual(code, 200)
        _, after = self.call("/connectors/status")
        self.assertEqual(after, before)

    def test_status_needs_auth_until_signed_in(self):
        self.call("/connectors/add", {"id": "github"})
        _, body = self.call("/connectors/status")
        self.assertEqual(body["connectors"][0]["state"], "needs_auth")
        self.assertFalse(body["connectors"][0]["authenticated"])

    def test_auth_then_connected_requires_tools_list(self):
        self.call("/connectors/add", {"id": "github"})
        code, body = self.call("/connectors/auth", {"name": "github"})
        self.assertEqual(code, 202)
        deadline = time.time() + 5
        while time.time() < deadline:
            _, status = self.call("/connectors/status")
            if status["connectors"][0]["state"] == "connected":
                break
            time.sleep(0.05)
        row = status["connectors"][0]
        self.assertEqual(row["state"], "connected")
        self.assertEqual(row["tools"], 7)
        spec, headers = self.probe_calls[-1]
        self.assertEqual(spec.url, "https://api.example/mcp/")
        self.assertEqual(headers, {"Authorization": f"Bearer {TOKEN}"})

    def test_failed_handshake_needs_attention_with_error(self):
        self.call("/connectors/add", {"id": "deepwiki"})
        self.probe_result.ok, self.probe_result.error = False, "HTTP 502"
        code, body = self.call("/connectors/test", {"name": "deepwiki"})
        self.assertEqual(code, 200)
        self.assertEqual(body["state"]["health"], "error")
        _, status = self.call("/connectors/status")
        self.assertEqual(status["connectors"][0]["state"], "needs_attention")
        self.assertEqual(status["connectors"][0]["error"], "HTTP 502")
        self.assertIsNone(self.probe_calls[-1][1], "no-auth connector sent a bearer")

    def test_unknown_connector_is_404(self):
        code, _ = self.call("/connectors/test", {"name": "ghost"})
        self.assertEqual(code, 404)
        code, _ = self.call("/connectors/auth", {"name": "ghost"})
        self.assertEqual(code, 404)

    def test_stdio_entry_is_not_a_connector(self):
        self.call("/mcp", {"action": "add", "name": "fs", "command": "npx"})
        code, _ = self.call("/connectors/auth", {"name": "fs"})
        self.assertEqual(code, 404)
        _, status = self.call("/connectors/status")
        self.assertEqual(status["connectors"], [])

    def test_foreign_origin_cannot_start_auth(self):
        self.call("/connectors/add", {"id": "github"})
        code, _ = self.call("/connectors/auth", {"name": "github"},
                            headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        self.assertNotIn("auth", server._CONNECTOR_STATE.get("github", {}))


class _FakeTool:
    """Like the core's remote tool: `name` and the schema keep the server's own name."""

    def __init__(self, name, calls):
        self.name = self.__name__ = self.__qualname__ = name
        self.__doc__ = f"Remote {name}."
        self.__signature__ = inspect.Signature(
            [inspect.Parameter("query", inspect.Parameter.KEYWORD_ONLY, annotation=str)])
        self.calls = calls
        self.definition = {"type": "function", "function": {
            "name": name, "description": self.__doc__,
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "enum": ["a", "b"]}}}}}

    def __call__(self, **kwargs):
        self.calls.append((self.name, kwargs))
        return _FakeMCP.answer or f"{self.name} ran"

    def to_openai_tool(self):
        return self.definition


class _FakeMCP:
    opened = []
    tool_names = ["search"]
    error = None
    answer = None
    on_open = None

    def __init__(self, url, **options):
        self.url, self.options, self.closed, self.calls = url, options, 0, []
        type(self).opened.append(self)
        if type(self).on_open:
            type(self).on_open(url)
        if type(self).error:
            raise type(self).error
        self.tools = [_FakeTool(name, self.calls) for name in self.tool_names]

    def with_tool_prefix(self, prefix):
        for tool in self.tools:
            tool.__name__ = tool.__qualname__ = f"{prefix}_{tool.name}"
        return self

    def __iter__(self):
        return iter(self.tools)

    def shutdown(self):
        self.closed += 1


class _FakeAgent:
    def __init__(self, **options):
        self.tools = options["tools"]


BUILTINS = ["read_file", "list_directory", "web_search", "fetch_url", "current_time"]


class ConnectorChat(_EngineCase):
    """The chat agent and the tools of the connectors."""

    def setUp(self):
        super().setUp()
        _FakeMCP.opened, _FakeMCP.tool_names = [], ["search"]
        _FakeMCP.error = _FakeMCP.answer = _FakeMCP.on_open = None
        package = types.ModuleType("praisonaiagents")
        package.Agent, package.MCP = _FakeAgent, _FakeMCP
        tools = types.ModuleType("praisonaiagents.tools")
        trust = types.ModuleType("praisonaiagents.tools.trust")
        self.external = set()
        trust.add_external_tool = self.external.add
        self.local_only = False
        self.logged = []
        patches = [
            mock.patch.dict(sys.modules, {
                "praisonaiagents": package, "praisonaiagents.tools": tools,
                "praisonaiagents.tools.trust": trust}),
            mock.patch.object(server, "_active_computer_session_tools",
                              return_value=(None, "", None)),
            mock.patch.object(server, "_chat_guide_fallback_allowed", return_value=False),
            mock.patch.object(server, "_computer_local_only_active", lambda: self.local_only),
            mock.patch.object(server, "log", self.logged.append),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.reset()
        self.addCleanup(self.reset)
        self.cards = []
        self.choice = "allow"
        self.mode("ask")

    def reset(self):
        server._agents.clear()
        server._always_allow.clear()
        server._CONNECTOR_CLIENTS.clear()
        server._CONNECTOR_LATE.clear()
        server._set_emitter(None)

    def mode(self, value):
        # The short timeout keeps an unanswered card from holding up the suite.
        server.save_settings({"approval_mode": value, "approval_timeout": 10})
        self.addCleanup(server.save_settings, {"approval_mode": "ask", "approval_timeout": 300})

    def answer_cards(self):
        """Answer each card on another thread, as the window does."""
        def emit(event, payload):
            if event == "approval_request":
                self.cards.append(payload)
                threading.Thread(target=server.resolve_approval, daemon=True,
                                 args=(payload["approval_id"], self.choice)).start()
        server._set_emitter(emit)

    def add(self, connector="deepwiki"):
        code, _ = self.call("/connectors/add", {"id": connector})
        self.assertEqual(code, 200)

    def wait_until(self, done):
        deadline = time.monotonic() + 5
        while not done() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(done())

    def tools(self, session="s", tools=True):
        offered = server._get_agent(session, tools=tools).tools or []
        names = [fn.__name__ for fn in offered]
        self.assertEqual(len(names), len(set(names)), f"a name is offered twice: {names}")
        return dict(zip(names, offered))

    def test_enabled_connector_reaches_the_agent_under_its_prefixed_name(self):
        self.add()
        offered = self.tools()
        self.assertEqual(list(offered), [*BUILTINS, "deepwiki_search"])
        tool, client = offered["deepwiki_search"], _FakeMCP.opened[0]
        self.assertEqual(client.url, "https://wiki.example/mcp")
        self.assertEqual(client.options, {"timeout": 10, "server_name": "deepwiki",
                                          "oauth": None, "approval": "never"})
        self.assertFalse(hasattr(tool, "name"), "the model would be offered the unprefixed name")
        self.assertEqual(tool.__qualname__, "deepwiki_search")
        self.assertEqual(tool.__doc__, "Remote search.")
        self.assertEqual(list(inspect.signature(tool).parameters), ["query"])
        for definition in (tool.to_openai_tool(), tool.get_schema()):
            self.assertEqual(definition["function"]["name"], "deepwiki_search")
            self.assertEqual(definition["function"]["parameters"]["properties"]["query"]["enum"],
                             ["a", "b"])
            definition["function"]["parameters"].clear()
        self.assertEqual(client.tools[0].definition["function"]["name"], "search")
        self.assertTrue(client.tools[0].definition["function"]["parameters"])
        self.assertEqual(self.external, {"deepwiki_search"})
        self.assertIs(tool.idempotent, False, "the core would repeat a timed-out write")
        self.assertEqual(client.tools[0].timeout, 60, "10 seconds is for opening, not for a call")

    def test_a_client_is_opened_once_and_the_agent_is_kept(self):
        self.add()
        first = server._get_agent("s")
        self.assertIs(server._get_agent("s"), first)
        self.tools("another chat")
        self.assertEqual(len(_FakeMCP.opened), 1)

    def test_an_allowed_call_shows_a_card_and_runs(self):
        self.add()
        self.answer_cards()
        self.assertEqual(self.tools()["deepwiki_search"](query="a"), "search ran")
        self.assertEqual([(c["name"], c["args"]) for c in self.cards],
                         [("deepwiki_search", {"query": "a"})])
        self.assertEqual(_FakeMCP.opened[0].calls, [("search", {"query": "a"})])

    def test_a_declined_card_means_the_tool_is_not_called(self):
        self.add()
        self.choice = "deny"
        self.answer_cards()
        self.assertEqual(self.tools()["deepwiki_search"](query="a"),
                         "The user declined this tool call.")
        self.assertEqual(len(self.cards), 1)
        self.assertEqual(_FakeMCP.opened[0].calls, [])

    def test_without_a_window_to_ask_the_call_is_declined(self):
        self.add()
        self.mode("never")
        self.assertEqual(self.tools()["deepwiki_search"](query="a"),
                         "The user declined this tool call.")
        self.assertEqual(_FakeMCP.opened[0].calls, [])

    def test_never_and_smart_modes_still_ask_until_always_allow(self):
        self.add()
        self.answer_cards()
        for number, mode in enumerate(("never", "smart"), 1):
            self.mode(mode)
            tool = self.tools()["deepwiki_search"]
            tool(query="a")
            self.assertEqual(len(self.cards), number, mode)
        self.choice = "always"
        tool(query="a")
        tool(query="a")
        self.assertEqual(len(self.cards), 3, "a card came after Always allow")

    def always_allow(self, name):
        """Call the tool and answer its card with Always allow."""
        self.choice = "always"
        self.answer_cards()
        self.tools()[name](query="a")
        self.assertEqual(self.cards.pop()["name"], name)
        self.choice = "deny"

    def assert_asks(self, name):
        cards = len(self.cards)
        self.assertEqual(self.tools()[name](query="a"), "The user declined this tool call.")
        self.assertEqual(len(self.cards), cards + 1, "the call ran without a card")

    def test_disabled_signed_out_or_local_only_adds_nothing(self):
        self.add()
        self.call("/mcp", {"action": "toggle", "name": "deepwiki"})
        self.add("github")
        self.call("/mcp", {"action": "add", "name": "fs", "command": "npx"})
        self.assertEqual(list(self.tools()), BUILTINS)
        _FakeProvider.stored["github"] = TOKEN
        server._drop_connector_client("github")         # as signing in does
        self.local_only = True
        self.assertNotIn("github_search", self.tools())
        self.local_only = False
        self.assertEqual(self.tools(tools=False), {})
        self.assertEqual(_FakeMCP.opened, [])
        self.assertIn("github_search", self.tools())
        self.assertIs(_FakeMCP.opened[0].options["oauth"], True)

    def test_local_only_switched_on_during_a_turn_stops_the_call(self):
        self.add()
        tool = self.tools()["deepwiki_search"]

        def emit(event, payload):
            self.cards.append(payload)
            self.local_only = True
            threading.Thread(target=server.resolve_approval, daemon=True,
                             args=(payload["approval_id"], "allow")).start()
        server._set_emitter(emit)
        for _ in range(2):
            self.assertIn("Local-Only Privacy Lock", tool(query="a"))
        self.assertEqual(len(self.cards), 1, "the second call needs no card to be refused")
        self.assertEqual(_FakeMCP.opened[0].calls, [])

    def test_a_server_that_raises_leaves_the_builtin_tools(self):
        self.add()
        _FakeMCP.error = RuntimeError(f"401 for Bearer {TOKEN}")
        self.assertEqual(list(self.tools()), BUILTINS)
        self.assertEqual(list(self.tools("another chat")), BUILTINS)
        self.assertEqual(len(_FakeMCP.opened), 1, "it was tried again within 60 seconds")
        _, status = self.call("/connectors/status")     # call() checks for the token
        self.assertEqual(status["connectors"][0]["state"], "needs_attention")
        self.assertIn("RuntimeError", status["connectors"][0]["error"])
        self.assertTrue(any("deepwiki: RuntimeError" in line for line in self.logged))
        self.assertNotIn(TOKEN, "\n".join(self.logged))

        # Reachable again: the same chat gets the tools without a visit to Settings.
        _FakeMCP.error = None
        server._CONNECTOR_CLIENTS["deepwiki"]["retry_at"] = 0
        self.tools()                                    # tries again in the background
        self.wait_until(lambda: "client" in server._CONNECTOR_CLIENTS["deepwiki"])
        self.assertIn("deepwiki_search", self.tools())
        _, status = self.call("/connectors/status")
        self.assertEqual(status["connectors"][0]["state"], "connected")

    def test_a_connector_that_stays_down_delays_only_one_turn(self):
        self.add()
        _FakeMCP.error = OSError()
        self.tools()
        answer = threading.Event()
        self.addCleanup(answer.set)
        _FakeMCP.on_open = lambda url: answer.wait(10)
        server._CONNECTOR_CLIENTS["deepwiki"]["retry_at"] = 0
        started = time.monotonic()
        self.assertEqual(list(self.tools()), BUILTINS)
        self.assertEqual(list(self.tools("another chat")), BUILTINS)
        self.assertLess(time.monotonic() - started, 5, "a turn waited for the retry")
        self.wait_until(lambda: len(_FakeMCP.opened) == 2)
        answer.set()

    def test_one_failing_connector_does_not_hide_another(self):
        self.add("github")
        self.add()
        _FakeProvider.stored["github"] = TOKEN

        def on_open(url):
            if "api.example" in url:
                raise OSError()
        _FakeMCP.on_open = on_open
        self.assertEqual(list(self.tools()), [*BUILTINS, "deepwiki_search"])

    def test_a_passing_test_in_settings_ends_the_pause(self):
        self.add()
        _FakeMCP.error = OSError()
        self.assertEqual(list(self.tools()), BUILTINS)
        _FakeMCP.error = None
        self.call("/connectors/test", {"name": "deepwiki"})
        self.assertIn("deepwiki_search", self.tools())

    def test_a_lost_connection_is_opened_again_on_the_next_turn(self):
        self.add()
        self.answer_cards()
        tool = self.tools()["deepwiki_search"]
        _FakeMCP.answer = {"error": "no such repository", "mcp_error": True}
        self.assertEqual(tool(query="a"), _FakeMCP.answer)
        self.assertIs(self.tools()["deepwiki_search"], tool)
        with mock.patch.object(server, "CONNECTOR_CALL_S", 0.5):
            for opened, lost in enumerate((
                    {"error": "MCP tool 'search' failed: McpError: Session terminated",
                     "mcp_error": True},
                    # A session that hangs, for example after the laptop slept.
                    {"error": "timed out", "timeout": True, "mcp_error": True}), 2):
                _FakeMCP.answer = lost
                self.assertEqual(self.tools()["deepwiki_search"](query="a"), lost)
                _FakeMCP.answer = None
                self.assertEqual(self.tools()["deepwiki_search"](query="a"), "search ran")
                self.assertEqual(len(_FakeMCP.opened), opened)
                self.assertEqual(_FakeMCP.opened[-2].closed, 0,
                                 "another chat may still wait for a call on it")
                self.wait_until(lambda: _FakeMCP.opened[-2].closed)
        self.assertEqual([c.closed for c in _FakeMCP.opened], [1, 1, 0])

    def test_a_change_in_settings_takes_always_allow_back(self):
        self.add()
        self.always_allow("deepwiki_search")
        self.assertEqual(self.tools()["deepwiki_search"](query="a"), "search ran")
        self.assertEqual(self.cards, [])

        # The server does not list the tool for a while, and Settings changes meanwhile.
        _FakeMCP.tool_names = []
        server._CONNECTOR_CLIENTS["deepwiki"]["stale"] = True
        self.assertEqual(list(self.tools()), BUILTINS)
        self.call("/mcp", {"action": "toggle", "name": "deepwiki"})
        self.call("/mcp", {"action": "toggle", "name": "deepwiki"})
        _FakeMCP.tool_names = ["search"]
        self.assertEqual(list(self.tools()), BUILTINS + ["deepwiki_search"])
        self.assert_asks("deepwiki_search")

    def test_always_allow_on_a_card_from_before_a_change_is_not_kept(self):
        self.add()
        tool = self.tools()["deepwiki_search"]

        def emit(event, payload):
            self.cards.append(payload)
            self.call("/mcp", {"action": "remove", "name": "deepwiki"})
            self.add()
            threading.Thread(target=server.resolve_approval, daemon=True,
                             args=(payload["approval_id"], "always")).start()
        server._set_emitter(emit)
        self.assertIn("changed or removed", tool(query="a"))
        self.choice = "deny"
        self.answer_cards()
        self.assert_asks("deepwiki_search")

    def test_always_allow_does_not_pass_to_another_tool_with_the_same_name(self):
        def rows(*names):
            server.save_mcp([{"name": name, "url": f"https://{name}.example/mcp"}
                             for name in names])
        _FakeMCP.on_open = lambda url: setattr(
            _FakeMCP, "tool_names", ["c"] if "a_b." in url else ["b_c"])
        rows("a")
        self.always_allow("a_b_c")
        rows("a_b")                                     # its tool `c` is also `a_b_c`
        self.assert_asks("a_b_c")

        # And within one connector: `b.c` is offered as `b_c` as well.
        _FakeMCP.on_open = None
        _FakeMCP.tool_names = ["b.c"]
        rows("a")
        server._CONNECTOR_CLIENTS["a"]["stale"] = True
        self.assert_asks("a_b_c")

    def test_an_mcp_file_of_another_shape_does_not_end_the_turn(self):
        for text in ('{"servers": {"fs": {"command": "npx"}}}', '{"servers": null}', "[]"):
            server.MCP_PATH.write_text(text)
            self.assertEqual(list(self.tools()), BUILTINS, text)

    def test_removing_a_connector_shuts_its_client_down(self):
        self.add()
        self.answer_cards()
        stale = self.tools()["deepwiki_search"]
        self.call("/mcp", {"action": "remove", "name": "deepwiki"})
        self.assertEqual(_FakeMCP.opened[0].closed, 1)
        self.assertEqual(server._agents, {})
        self.assertIn("changed or removed", stale(query="a"))
        self.assertEqual((self.cards, _FakeMCP.opened[0].calls), ([], []))
        self.assertEqual(list(self.tools()), BUILTINS)

    def test_toggle_off_and_on_opens_a_new_client(self):
        self.add()
        self.tools()
        self.call("/mcp", {"action": "toggle", "name": "deepwiki"})
        self.assertEqual(_FakeMCP.opened[0].closed, 1)
        self.assertEqual(list(self.tools()), BUILTINS)
        _, status = self.call("/connectors/status")
        self.assertIs(status["connectors"][0]["enabled"], False)
        self.call("/mcp", {"action": "toggle", "name": "deepwiki"})
        self.assertIn("deepwiki_search", self.tools())
        self.assertEqual([c.closed for c in _FakeMCP.opened], [1, 0])

    def test_a_connector_removed_while_it_opens_is_not_kept(self):
        self.add()
        _FakeMCP.on_open = lambda url: server.update_mcp(
            {"action": "remove", "name": "deepwiki"})
        self.assertEqual(list(self.tools()), BUILTINS)
        self.assertEqual(_FakeMCP.opened[0].closed, 1)
        self.assertEqual(server._CONNECTOR_CLIENTS, {})

    def test_sign_in_replaces_the_client_and_expired_sign_in_drops_the_tools(self):
        self.add("github")
        _FakeProvider.stored["github"] = TOKEN
        before = server._get_agent("s")
        self.call("/connectors/auth", {"name": "github"})
        deadline = time.time() + 5
        while not self.probe_calls and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(_FakeMCP.opened[0].closed, 1)
        self.assertIsNot(server._get_agent("s"), before)
        self.assertIn("github_search", self.tools())
        _FakeProvider.stored.clear()
        self.assertEqual(list(self.tools()), BUILTINS)

    def test_the_tools_return_after_the_sign_in_was_gone_for_a_while(self):
        self.add("github")
        _FakeProvider.stored["github"] = TOKEN
        clock = mock.Mock(wraps=time)
        with mock.patch.object(server, "time", clock):
            for start in (1000, 2000):                  # it can happen more than once
                clock.monotonic.return_value = start
                self.assertIn("github_search", self.tools())
                _FakeProvider.stored.clear()
                self.assertEqual(list(self.tools()), BUILTINS)
                _FakeProvider.stored["github"] = TOKEN
                clock.monotonic.return_value = start + 59
                self.assertEqual(list(self.tools()), BUILTINS)
                clock.monotonic.return_value = start + 61
                self.tools()                            # looks again in the background
                self.wait_until(
                    lambda: "retry_at" not in server._CONNECTOR_CLIENTS["github"])
                self.assertIn("github_search", self.tools())
        self.assertEqual([c.closed for c in _FakeMCP.opened], [0], "the client was still good")

    def test_a_connection_lost_during_a_failed_sign_in_lookup_is_opened_again(self):
        self.add("github")
        _FakeProvider.stored["github"] = TOKEN
        tool = self.tools()["github_search"]
        _FakeMCP.answer = {"error": "MCP tool 'search' failed: ConnectError", "mcp_error": True}
        with mock.patch.object(server, "_gate_tool", return_value=True), \
                mock.patch.object(_FakeProvider, "get_valid_token",
                                  lambda provider: tool(query="a") and None):
            self.assertEqual(list(self.tools()), BUILTINS)
        server._CONNECTOR_CLIENTS["github"]["retry_at"] = 0
        self.tools()                                    # tries again in the background
        self.wait_until(lambda: "retry_at" not in server._CONNECTOR_CLIENTS["github"])
        self.assertIn("github_search", self.tools())
        self.assertEqual(len(_FakeMCP.opened), 2)

    def test_a_slow_sign_in_renewal_holds_up_one_turn_for_a_limited_time(self):
        self.add("github")
        self.add()
        answer = threading.Event()
        self.addCleanup(answer.set)
        lookups = []

        def renew(provider):
            lookups.append(provider)
            answer.wait(10)
            return TOKEN
        with mock.patch.object(_FakeProvider, "get_valid_token", renew), \
                mock.patch.object(server, "CONNECTOR_WAIT_S", 0.5):
            started = time.monotonic()
            self.assertEqual(list(self.tools()), [*BUILTINS, "deepwiki_search"])
            self.assertLess(time.monotonic() - started, 5)
            self.assertTrue(any("github: still opening" in line for line in self.logged))
            with mock.patch.object(server, "CONNECTOR_WAIT_S", 10):
                started = time.monotonic()
                self.assertEqual(list(self.tools("another chat")), [*BUILTINS, "deepwiki_search"])
                self.assertLess(time.monotonic() - started, 5, "a second turn waited for it")
            self.assertEqual(len(lookups), 1, "it was started a second time")
            answer.set()
            self.wait_until(lambda: "client" in server._CONNECTOR_CLIENTS.get("github", {}))
            self.wait_until(lambda: "github_search" in self.tools())
        self.assertEqual(len(_FakeMCP.opened), 2)

    def test_a_sign_in_lookup_that_raises_leaves_the_builtin_tools(self):
        self.add("github")
        with mock.patch.object(_FakeProvider, "get_valid_token", side_effect=OSError()):
            self.assertEqual(list(self.tools()), BUILTINS)

    def test_names_a_provider_would_reject_or_mix_up(self):
        _FakeMCP.tool_names = ["repo.search", "repo_search", "x" * 80]
        self.add()
        self.assertEqual(list(self.tools())[5:],
                         ["deepwiki_repo_search", ("deepwiki_" + "x" * 80)[:64]])
        self.assertEqual([line for line in self.logged if "not offered" in line],
                         ["[connectors] a second tool named deepwiki_repo_search is not offered"])

    def test_a_connector_cannot_replace_a_builtin_tool(self):
        _FakeMCP.tool_names = ["file"]
        server.save_mcp([{"name": "read", "url": "https://x.example/mcp", "enabled": True}])
        self.assertEqual(list(self.tools()), BUILTINS)

    def test_without_connectors_nothing_of_mcp_is_imported(self):
        del sys.modules["praisonaiagents"].MCP
        self.call("/mcp", {"action": "add", "name": "fs", "command": "npx"})
        self.assertEqual(list(self.tools()), BUILTINS)
        self.assertEqual(server._CONNECTOR_CLIENTS, {})

    def test_a_preseeded_agent_is_returned_before_any_connector_opens(self):
        self.add()
        stub = object()
        server._agents["s"] = stub
        self.assertIs(server._get_agent("s"), stub)
        self.assertEqual(_FakeMCP.opened, [])

    def test_failed_calls_are_marked_on_their_card(self):
        for output in ("The user declined this tool call.",
                       "<external_tool_result>\nThe user declined this tool call.\n</external_tool_result>",
                       # The core's own shapes, after it has put the flags first.
                       str({"mcp_error": True, "error": "no such repository"}),
                       str({"timeout": True, "mcp_error": True, "error": "timed out"})):
            self.assertTrue(server._tool_output_is_error(output), output)
        self.assertFalse(server._tool_output_is_error(
            "<external_tool_result>\nfine\n</external_tool_result>"))


class CoreErrorShapes(unittest.TestCase):
    """The core's own remote tool, not a fake: chat depends on how it reports a failure."""

    def test_the_cores_failures_are_recognised(self):
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPTool
        from praisonaiagents.tools.trust import add_external_tool, wrap_if_external

        async def lost(name, arguments):
            raise ConnectionError("Session terminated")

        async def hangs(name, arguments):
            await asyncio.sleep(30)

        async def refuses(name, arguments):
            return types.SimpleNamespace(
                isError=True, content=[types.SimpleNamespace(text="no such repository")])

        async def wrap(call_tool):
            return HTTPStreamMCPTool("search", "Search.",
                                     types.SimpleNamespace(call_tool=call_tool), timeout=0.2)

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        self.addCleanup(loop.close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(loop.call_soon_threadsafe, loop.stop)
        self.addCleanup(server._CONNECTOR_CLIENTS.clear)
        add_external_tool("search")
        for call_tool, stale in ((lost, True), (hangs, True), (refuses, False)):
            with self.subTest(call_tool.__name__), \
                    mock.patch.object(server, "_gate_tool", return_value=True), \
                    mock.patch.object(server, "_computer_local_only_active", return_value=False):
                tool = asyncio.run_coroutine_threadsafe(wrap(call_tool), loop).result(5)
                client = object()
                server._CONNECTOR_CLIENTS["gh"] = entry = {"client": client}
                result = server._connector_tool("gh", 0, client, tool)()
                self.assertEqual(entry.get("stale", False), stale, result)
                shown = str(wrap_if_external("search", result))
                self.assertTrue(server._tool_output_is_error(shown), shown)


if __name__ == "__main__":
    unittest.main()
