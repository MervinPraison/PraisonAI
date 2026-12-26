"""Unit tests for ACP server."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from praisonaiagents.approval import ApprovalRequest

from praisonai.acp.config import ACPConfig
from praisonai.acp.server import ACPServer, _current_turn, _EditorApproval, _Turn
from praisonai.acp.session import ACPSession, SessionStore


class TestACPServer:
    """Tests for ACPServer class."""
    
    def test_server_init(self):
        """Test server initialization."""
        config = ACPConfig(workspace="/tmp/test", debug=True)
        server = ACPServer(config=config)
        
        assert server.config == config
        assert server._sessions == {}
        assert server._turns == {}
    
    def test_server_init_default_config(self):
        """Test server initialization with default config."""
        server = ACPServer()
        
        assert server.config is not None
        assert server.config.workspace == Path.cwd()
    
    def test_initialize(self):
        """Test initialize handler."""
        server = ACPServer()
        
        result = asyncio.run(server.initialize(
            protocol_version=1,
            client_capabilities={"fs": {"readTextFile": True}},
            client_info={"name": "test-client", "version": "1.0"},
        ))
        
        assert result["protocolVersion"] == 1
        assert "agentCapabilities" in result
        assert result["agentCapabilities"]["loadSession"] is True
        assert set(result["agentCapabilities"]["sessionCapabilities"]) == {
            "fork", "list", "resume"
        }
        assert result["agentInfo"]["name"] == "praisonai"
    
    def test_new_session(self):
        """Test new_session handler."""
        server = ACPServer()
        
        result = asyncio.run(server.new_session(
            cwd="/tmp/test_workspace",
            mcp_servers=[],
        ))
        
        assert "sessionId" in result
        assert result["sessionId"].startswith("sess_")
        assert result["sessionId"] in server._sessions
    
    def test_mcp_servers_from_the_editor_are_ignored_with_a_warning(self, caplog):
        """A session opens; the servers' settings are neither logged nor saved."""
        server = ACPServer()
        servers = [{"name": "test", "command": "x", "args": [], "env": [
            {"name": "TOKEN", "value": "secret-value"},
        ]}]

        with caplog.at_level("WARNING", logger="praisonai.acp"):
            created = asyncio.run(server.new_session("/tmp/test", servers))
            session_id = created["sessionId"]
            loaded = asyncio.run(server.load_session("/tmp/test", servers, session_id))
            forked = asyncio.run(server.fork_session("/tmp/test", session_id, servers))

        assert loaded == {}
        assert caplog.text.count("Ignoring 1 MCP server(s)") == 3
        assert "secret-value" not in caplog.text
        assert server._sessions[session_id].mcp_servers == []
        assert server._sessions[forked["sessionId"]].mcp_servers == []

    @pytest.mark.parametrize("approval_mode, shown", [
        ("manual", "manual"), ("scoped", "manual"), ("auto", "auto"),
    ])
    def test_new_session_reports_the_mode_in_effect(self, approval_mode, shown):
        server = ACPServer(config=ACPConfig(approval_mode=approval_mode))

        modes = asyncio.run(server.new_session("/tmp/test"))["modes"]

        assert modes["currentModeId"] == shown
        assert [mode["id"] for mode in modes["availableModes"]] == [shown]

    def test_read_only_agent_exposes_only_non_mutating_tools(self, monkeypatch):
        server = ACPServer(config=ACPConfig(read_only=True))
        tools = self._fake_tools()
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: tools)

        agent = server._get_agent()
        names = {tool.__name__ for tool in agent.tools}

        assert {"read_file", "list_files", "grep"} <= names
        assert not names & {
            "write_file", "edit_file", "acp_create_file",
            "execute_command", "internet_search",
        }

    def test_permission_flags_control_write_shell_and_network_tools(self, monkeypatch):
        config = ACPConfig(
            read_only=False,
            allow_write=True,
            allow_shell=True,
            allow_network=True,
            approval_mode="auto",
        )
        server = ACPServer(config=config)
        tools = self._fake_tools()
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: tools)

        agent = server._get_agent()
        names = {tool.__name__ for tool in agent.tools}

        assert {
            "write_file", "edit_file", "acp_create_file",
            "execute_command", "internet_search",
        } <= names

    def test_instructions_cover_full_answers_real_code_tests_and_evidence(self, monkeypatch):
        server = ACPServer(config=ACPConfig(read_only=True))
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])

        instructions = server._get_agent().instructions

        assert "Answer every part of the request" in instructions
        assert "import and call the project's real code" in instructions
        assert "never invent an event" in instructions
        assert "label anything unproven as an assumption" in instructions

    def test_read_only_instructions_disclose_disabled_tools(self, monkeypatch):
        server = ACPServer(config=ACPConfig(read_only=True))
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])

        instructions = server._get_agent().instructions

        assert "File writes are disabled" in instructions
        assert "not saved" in instructions
        assert "Shell commands are disabled" in instructions
        assert "tests were not run" in instructions

    def test_writable_instructions_omit_disabled_notices(self, monkeypatch):
        config = ACPConfig(
            read_only=False,
            allow_write=True,
            allow_shell=True,
            approval_mode="auto",
        )
        server = ACPServer(config=config)
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])

        instructions = server._get_agent().instructions

        assert "import and call the project's real code" in instructions
        assert "File writes are disabled" not in instructions
        assert "Shell commands are disabled" not in instructions

    @pytest.mark.parametrize("read_only, allow_write, allow_shell", [
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (False, False, True),
    ])
    def test_disabled_notices_match_exposed_tools(
        self, monkeypatch, read_only, allow_write, allow_shell,
    ):
        server = ACPServer(config=ACPConfig(
            read_only=read_only, allow_write=allow_write, allow_shell=allow_shell,
        ))
        tools = self._fake_tools()
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: tools)

        agent = server._get_agent()
        names = {tool.__name__ for tool in agent.tools}

        assert ("File writes are disabled" in agent.instructions) == ("write_file" not in names)
        assert ("Shell commands are disabled" in agent.instructions) == ("execute_command" not in names)

    @staticmethod
    def _fake_tools():
        def make(name):
            def tool():
                return name

            tool.__name__ = name
            return tool

        return [
            make(name) for name in (
                "read_file", "list_files", "grep", "write_file", "edit_file",
                "acp_create_file", "execute_command", "acp_execute_command",
                "internet_search", "web_crawl",
            )
        ]
    
    def test_serve_passes_allow_network_to_config(self, monkeypatch):
        """`--allow-network` must reach ACPConfig so network tools are gated on it."""
        from praisonai.acp import server as acp_server

        captured = {}

        async def fake_run_server(config):
            captured["config"] = config

        # serve() now routes through the shared AsyncBridge via run_cli_coro
        # instead of a bare asyncio.run. Patch that leaf to capture the config
        # without spinning up a real server loop.
        monkeypatch.setattr(acp_server, "_run_server", fake_run_server)
        monkeypatch.setattr(acp_server, "run_cli_coro", lambda coro: asyncio.run(coro))

        acp_server.serve(allow_network=True)

        assert captured["config"].allow_network is True

    @pytest.mark.parametrize("given, limit", [({}, 10), ({"max_tool_calls": 3}, 3)])
    def test_max_tool_calls_limits_the_default_agent(self, monkeypatch, given, limit):
        """From ``serve()`` through ACPConfig to the agent; without it the default stays."""
        from praisonai.acp import server as acp_server

        monkeypatch.setattr("praisonaiagents.config.loader._defaults_has_values", False)
        configs = []

        async def fake_run_server(config):
            configs.append(config)

        monkeypatch.setattr(acp_server, "_run_server", fake_run_server)
        monkeypatch.setattr(acp_server, "run_cli_coro", lambda coro: asyncio.run(coro))
        acp_server.serve(**given)

        for config in (ACPConfig(**given), *configs):
            server = ACPServer(config=config)
            monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])
            assert server._get_agent().execution.max_tool_calls_per_turn == limit
        assert len(configs) == 1

    def test_max_tool_calls_keeps_the_configured_execution_defaults(self, monkeypatch):
        defaults = {"execution": {"enabled": True, "max_budget": 1.5, "max_tool_calls_per_turn": 7}}
        monkeypatch.setattr("praisonaiagents.config.loader._defaults_has_values", True)
        monkeypatch.setattr("praisonaiagents.config.loader.get_default", lambda key, *a, **k: defaults.get(key))
        server = ACPServer(config=ACPConfig(max_tool_calls=3))
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])

        execution = server._get_agent().execution

        assert (execution.max_tool_calls_per_turn, execution.max_budget) == (3, 1.5)

    def test_max_tool_calls_leaves_a_given_agent_alone(self):
        agent = _Agent()

        assert ACPServer(config=ACPConfig(max_tool_calls=3), agent=agent)._get_agent() is agent
        assert not hasattr(agent, "execution")

    def test_set_session_mode(self):
        """Test set_session_mode handler."""
        server = ACPServer()
        
        # Create a session first
        new_result = asyncio.run(server.new_session(
            cwd="/tmp/test",
            mcp_servers=[],
        ))
        session_id = new_result["sessionId"]
        
        # Set mode
        result = asyncio.run(server.set_session_mode(
            mode_id="auto",
            session_id=session_id,
        ))
        
        assert result == {}
        assert server._sessions[session_id].mode == "auto"
    
    def test_authenticate(self):
        """Test authenticate handler."""
        server = ACPServer()
        
        result = asyncio.run(server.authenticate(method_id="test"))
        
        assert result == {}
    
    def test_list_sessions(self):
        """Test list_sessions handler."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            from praisonai.acp.session import SessionStore
            server = ACPServer()
            # Use isolated session store
            server._session_store = SessionStore(storage_dir=Path(tmpdir))
            
            # Create some sessions
            asyncio.run(server.new_session(cwd="/tmp/test1", mcp_servers=[]))
            asyncio.run(server.new_session(cwd="/tmp/test2", mcp_servers=[]))
            
            result = asyncio.run(server.list_sessions())
            
            assert "sessions" in result
            assert len(result["sessions"]) == 2
    
    def test_fork_session(self):
        """Test fork_session handler."""
        server = ACPServer()
        
        # Create original session
        original = asyncio.run(server.new_session(
            cwd="/tmp/test",
            mcp_servers=[],
        ))
        original_id = original["sessionId"]
        
        # Add a message to original
        server._sessions[original_id].add_message("user", "Hello")
        
        # Fork it
        forked = asyncio.run(server.fork_session(
            cwd="/tmp/test2",
            session_id=original_id,
        ))
        
        assert forked["sessionId"] != original_id
        assert forked["sessionId"] in server._sessions
        
        # Forked session should have the message
        forked_session = server._sessions[forked["sessionId"]]
        assert len(forked_session.messages) == 1
    
    def test_extract_prompt_text(self):
        """Test prompt text extraction."""
        server = ACPServer()
        
        prompt = [
            {"type": "text", "text": "Hello world"},
            {"type": "text", "text": "How are you?"},
        ]
        
        result = server._extract_prompt_text(prompt)
        
        assert "Hello world" in result
        assert "How are you?" in result
    
    def test_extract_prompt_text_with_resource(self):
        """Test prompt text extraction with resource."""
        server = ACPServer()
        
        prompt = [
            {"type": "text", "text": "Check this file:"},
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///tmp/test.py",
                    "text": "print('hello')",
                }
            },
        ]
        
        result = server._extract_prompt_text(prompt)
        
        assert "Check this file:" in result
        assert "print('hello')" in result
        assert "file:///tmp/test.py" in result
    
    def test_extract_prompt_text_with_resource_link(self):
        """A file mentioned in the editor arrives as a link."""
        result = ACPServer()._extract_prompt_text([
            {"type": "text", "text": "Explain"},
            {"type": "resource_link", "name": "a.py", "uri": "file:///w/a.py"},
        ])

        assert result == "Explain\n[File: file:///w/a.py]"

    def test_extract_prompt_text_from_sdk_models(self):
        """The ACP SDK passes models, not dicts."""
        schema = pytest.importorskip("acp.schema")

        result = ACPServer()._extract_prompt_text([
            schema.TextContentBlock(type="text", text="Explain"),
            schema.EmbeddedResourceContentBlock(
                type="resource",
                resource=schema.TextResourceContents(uri="file:///w/a.py", text="x = 1"),
            ),
        ])

        assert result == "Explain\n[File: file:///w/a.py]\nx = 1"

    def test_get_available_modes(self):
        """Test available modes."""
        server = ACPServer()
        
        modes = server._get_available_modes()
        
        assert modes is not None
        assert len(modes) >= 2
        
        mode_ids = [m["id"] for m in modes]
        assert "manual" in mode_ids
        assert "auto" in mode_ids


class TestACPServerPrompt:
    """Tests for ACPServer prompt handling."""
    
    def test_cancel_ends_the_running_prompt(self):
        """The turn stops with "cancelled" and sends no reply."""
        client = _Client()

        async def run():
            started = asyncio.Event()

            class Slow:
                async def achat(self, message):
                    started.set()
                    await asyncio.Event().wait()

            server = ACPServer(agent=Slow())
            server.on_connect(client)
            session_id = (await server.new_session("/tmp/test"))["sessionId"]
            prompt = asyncio.ensure_future(
                server.prompt([{"type": "text", "text": "hi"}], session_id))
            await started.wait()
            await server.cancel(session_id)
            return await asyncio.wait_for(prompt, 5), server._turns

        assert asyncio.run(run()) == ({"stopReason": "cancelled"}, {})
        assert [kind for kind, _ in client.updates] == ["agent_thought_chunk"]

    def test_cancel_after_the_prompt_does_not_stop_the_next_one(self):
        async def run():
            server = ACPServer(agent=_Agent())
            server.on_connect(_Client())
            session_id = (await server.new_session("/tmp/test"))["sessionId"]
            await server.cancel(session_id)
            return await server.prompt([{"type": "text", "text": "hi"}], session_id)

        assert asyncio.run(run()) == {"stopReason": "end_turn"}
    
    def test_prompt_nonexistent_session(self):
        """Test prompt with non-existent session."""
        server = ACPServer()
        
        result = asyncio.run(server.prompt(
            prompt=[{"type": "text", "text": "Hello"}],
            session_id="nonexistent",
        ))
        
        assert result["stopReason"] == "refusal"


class _Agent:
    async def achat(self, message):
        return f"echo: {message}"


class _Client:
    """Stands in for the SDK connection."""

    def __init__(self, answer=None, error=None):
        self.answer, self.error = answer, error
        self.updates, self.asked = [], []

    async def session_update(self, session_id, update):
        if self.error:
            raise self.error
        self.updates.append((update["sessionUpdate"], update["content"]["text"]))

    async def request_permission(self, session_id, tool_call, options):
        self.asked.append((session_id, tool_call["title"]))
        if self.error:
            raise self.error
        return SimpleNamespace(outcome=self.answer)


def _prompt(client, agent=None, registry=None):
    async def run():
        server = ACPServer(agent=agent or _Agent())
        server.on_connect(client)
        if registry:
            registry.set_backend(_EditorApproval(server, asyncio.get_running_loop()))
        session_id = (await server.new_session("/tmp/test"))["sessionId"]
        return await server.prompt([{"type": "text", "text": "hi"}], session_id)

    return asyncio.run(run())


def test_reply_is_sent_to_the_client():
    client = _Client()

    assert _prompt(client) == {"stopReason": "end_turn"}
    assert client.updates[-1] == ("agent_message_chunk", "echo: hi")


def test_reply_that_cannot_be_sent_is_logged(caplog):
    with caplog.at_level("ERROR", logger="praisonai.acp"):
        _prompt(_Client(error=RuntimeError("pipe closed")))

    assert "Could not send agent_message_chunk to the client: pipe closed" in caplog.text


ALLOW = SimpleNamespace(outcome="selected", option_id="allow")


@pytest.mark.parametrize("answer, error, approved", [
    (ALLOW, None, True),
    (SimpleNamespace(outcome="selected", option_id="reject"), None, False),
    (SimpleNamespace(outcome="cancelled"), None, False),
    (None, RuntimeError("Method not found"), False),
])
def test_only_an_explicit_allow_approves(answer, error, approved):
    client = _Client(answer, error)

    async def ask():
        server = ACPServer()
        server.on_connect(client)
        backend = _EditorApproval(server, asyncio.get_running_loop())
        no_session = await backend.request_approval(ApprovalRequest("write_file", {}, "high"))
        _current_turn.set(_Turn("sess_1"))
        return no_session, await backend.request_approval(
            ApprovalRequest("write_file", {"filepath": "a"}, "high", agent_name="A"))

    no_session, decision = asyncio.run(ask())

    assert no_session.approved is False
    assert decision.approved is approved
    assert client.asked == [("sess_1", "write_file")]


def test_one_question_per_agent_call():
    """The check inside a tool repeats the agent's question; another call does not."""
    client = _Client(ALLOW)

    async def ask():
        server = ACPServer()
        server.on_connect(client)
        backend = _EditorApproval(server, asyncio.get_running_loop())
        _current_turn.set(_Turn("sess_1"))
        for agent, arguments in [
            ("A", {"command": "ls"}),
            (None, {"command": "ls", "timeout": 30}),
            (None, {"command": "rm x", "timeout": 30}),
            ("A", {"command": "ls", "timeout": 30}),
        ]:
            await backend.request_approval(
                ApprovalRequest("execute_command", arguments, "critical", agent_name=agent))

    asyncio.run(ask())

    assert len(client.asked) == 3


@pytest.fixture
def registry(monkeypatch):
    from praisonaiagents.approval import registry as module

    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    fresh = module.ApprovalRegistry()
    monkeypatch.setattr("praisonaiagents.approval._registry", fresh)
    return fresh


@pytest.mark.parametrize("shell, command", [("off", "pwd"), ("unsafe", "true && pwd")])
def test_a_command_in_a_folder_of_the_project_is_asked_once(registry, tmp_path, monkeypatch, shell, command):
    """The process runs elsewhere, so the tool fills in the folder before it checks again."""
    from praisonaiagents import Agent
    from praisonai_code.cli.features.interactive_tools import get_interactive_tools

    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (project / "src").mkdir(parents=True)
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("PRAISON_SHELL", shell)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    client, ran = _Client(ALLOW), []

    class Runner:
        async def achat(self, message):
            agent = Agent(name="A", approval=False,
                          tools=get_interactive_tools(groups=["basic"], workspace=str(project)))
            agent._perm_deny = frozenset()  # the shell is allowed, after a question
            ran.append(await agent.execute_tool_async("execute_command", {"command": command, "cwd": "src"}))
            return "done"

    _prompt(client, Runner(), registry)

    assert ran[0]["stdout"].strip() == str((project / "src").resolve())
    assert len(client.asked) == 1


@pytest.mark.parametrize("in_thread", [False, True])
def test_every_agent_call_is_asked(registry, in_thread):
    """An identical later call asks again; the check inside a tool does not."""
    client = _Client(ALLOW)
    call = ("A", "write_file", {"filepath": "a"})

    class Agent:
        async def achat(self, message):
            for _ in range(2):
                if in_thread:
                    decision = await asyncio.to_thread(registry.approve_sync, *call)
                else:
                    decision = await registry.approve_async(*call)
                inner = await registry.approve_async(None, *call[1:])
                assert decision.approved and inner.approved
            return "done"

    assert _prompt(client, Agent(), registry) == {"stopReason": "end_turn"}
    assert client.updates[-1][1] == "done"
    assert len(client.asked) == 2


@pytest.mark.parametrize("rules, questions", [({}, 1), ({"write:*": "allow"}, 0)])
def test_an_allow_rule_of_the_user_answers_the_editors_question(registry, tmp_path, monkeypatch, rules, questions):
    from praisonaiagents import Agent
    from praisonaiagents.permissions.manager import set_user_permissions

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    previous = set_user_permissions(rules)
    try:
        agent = Agent(name="A", instructions="i", approval=False)
    finally:
        set_user_permissions(previous)

    class Turn:
        async def achat(self, message):
            result = await agent._check_tool_approval_async("write_file", {"filepath": "a", "content": "x"})
            return "runs" if isinstance(result, tuple) else "refused"

    client = _Client(ALLOW)
    _prompt(client, Turn(), registry)
    assert client.updates[-1][1] == "runs"
    assert len(client.asked) == questions


def test_a_denied_folder_is_refused_when_the_server_starts_elsewhere(tmp_path, monkeypatch):
    """A relative rule counts from the workspace of the session for every read tool."""
    import contextvars

    from praisonaiagents.permissions.manager import set_user_permissions

    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (project / "legacy").mkdir(parents=True)
    elsewhere.mkdir()
    for name in ("legacy/old.py", "new.py"):
        (project / name).write_text("def helper():\n    pass\n")
    monkeypatch.chdir(elsewhere)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    server = ACPServer(config=ACPConfig(workspace=project))
    previous = set_user_permissions({"read:legacy/*": "deny"})
    try:
        # a new context, because the LSP tools keep one runtime for each
        agent = contextvars.Context().run(server._get_agent)
    finally:
        set_user_permissions(previous)

    old = str(project / "legacy/old.py")
    assert agent._check_permission_manager_deny("read_file", {"filepath": old})
    assert agent._check_permission_manager_deny("lsp_list_symbols", {"file_path": old})
    assert not agent._check_permission_manager_deny("lsp_list_symbols", {"file_path": str(project / "new.py")})
    for tool in ("lsp_find_references", "lsp_find_definition"):
        found = str(agent.execute_tool(tool, {"symbol": "helper"}))
        assert "new.py" in found and "old.py" not in found, found


def test_cancelled_question_ends_the_turn(registry):
    client = _Client(SimpleNamespace(outcome="cancelled"))
    decisions = []

    class Agent:
        async def achat(self, message):
            while True:
                decisions.append(await asyncio.to_thread(
                    registry.approve_sync, "A", "write_file", {"filepath": "a"}))

    assert _prompt(client, Agent(), registry) == {"stopReason": "cancelled"}
    assert len(client.asked) == 1
    assert not any(decision.approved for decision in decisions)


def test_allow_after_cancel_is_denied():
    turn = _Turn("sess_1")

    class Client(_Client):
        async def request_permission(self, **kwargs):
            turn.cancel()
            return await super().request_permission(**kwargs)

    async def ask():
        server = ACPServer()
        server.on_connect(Client(ALLOW))
        _current_turn.set(turn)
        return await _EditorApproval(server, asyncio.get_running_loop()).request_approval(
            ApprovalRequest("write_file", {}, "high", agent_name="A"))

    assert asyncio.run(ask()).approved is False


class _Transcripts:
    """A chat that answers from the agent's own history, with one tool call per turn."""

    def __init__(self, monkeypatch):
        from praisonaiagents import Agent

        self.seen = []

        async def achat(agent, message):
            self.seen.append([m.get("content") for m in agent.chat_history])
            agent.chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": f"file for {message}"},
                {"role": "assistant", "content": f"answer to {message}"},
            ]
            return f"answer to {message}"

        monkeypatch.setattr(Agent, "achat", achat)


def _session_server(tmp_path, monkeypatch):
    server = ACPServer(config=ACPConfig(workspace=tmp_path))
    server._session_store = SessionStore(tmp_path / "sessions")
    server.on_connect(_Client(ALLOW))
    monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])
    return server


def _say(server, session_id, text):
    return server.prompt([{"type": "text", "text": text}], session_id)


def test_sessions_in_one_workspace_do_not_share_their_conversation(tmp_path, monkeypatch):
    chats = _Transcripts(monkeypatch)

    async def run():
        server = _session_server(tmp_path, monkeypatch)
        first = (await server.new_session(str(tmp_path)))["sessionId"]
        second = (await server.new_session(str(tmp_path)))["sessionId"]
        await _say(server, first, "one")
        await _say(server, second, "two")
        await _say(server, first, "three")

    asyncio.run(run())

    assert chats.seen[:2] == [[], []]
    assert chats.seen[2] == ["one", None, "file for one", "answer to one"]


@pytest.mark.parametrize("continue_with", ["load", "fork"])
def test_agent_remembers_a_continued_session_with_its_tool_calls(tmp_path, monkeypatch, continue_with):
    chats = _Transcripts(monkeypatch)

    async def run():
        server = _session_server(tmp_path, monkeypatch)
        session_id = (await server.new_session(str(tmp_path)))["sessionId"]
        await _say(server, session_id, "one")

        server = _session_server(tmp_path, monkeypatch)  # the editor was restarted
        if continue_with == "load":
            await server.load_session(str(tmp_path), [], session_id)
        else:
            session_id = (await server.fork_session(str(tmp_path), session_id))["sessionId"]
        await _say(server, session_id, "two")

    asyncio.run(run())

    assert chats.seen[-1] == ["one", None, "file for one", "answer to one"]


def test_agent_reads_the_texts_of_a_session_saved_without_history(tmp_path, monkeypatch):
    chats = _Transcripts(monkeypatch)
    session = ACPSession.create(tmp_path)
    session.add_message("user", "one")
    session.add_message("assistant", "answer to one")
    data = session.to_dict()
    del data["history"]

    async def run():
        server = _session_server(tmp_path, monkeypatch)
        server._session_store.save(ACPSession.from_dict(data))
        await server.load_session(str(tmp_path), [], session.session_id)
        await _say(server, session.session_id, "two")

    asyncio.run(run())

    assert chats.seen == [["one", "answer to one"]]


# The agent is replaced; the SDK, stdio and the approval registry are real.
_STDIO_SERVER = """
import sys
from praisonai.acp import server
from praisonaiagents.approval import get_approval_registry, request_approval

class Agent:
    async def achat(self, message):
        asked = await get_approval_registry().approve_async("A", "execute_command", {"command": "ls"})
        inner = await request_approval("execute_command", {"command": "ls", "timeout": 30})
        return f"{message} {asked.approved} {inner.approved}"

server.ACPServer._get_agent = lambda self, workspace=None: Agent()
server.serve(approval_mode=sys.argv[1])
"""


@pytest.mark.parametrize("approval_mode, option, reply, questions", [
    ("manual", "allow", "hi True True", 1),
    ("manual", "reject", "hi False False", 2),
    ("auto", None, "hi True True", 0),
    ("manual", "cancel", "Processing your request...", 1),
])
def test_prompt_over_stdio(tmp_path, approval_mode, option, reply, questions):
    """A prompt, an approval and a reply through the installed SDK."""
    pytest.importorskip("acp.schema")
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("PRAISONAI_AUTO_APPROVE", None)
    process = subprocess.Popen(
        [sys.executable, "-c", _STDIO_SERVER, approval_mode],
        cwd=tmp_path, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    asked, texts = [], []

    def send(message):
        process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        process.stdin.flush()

    def call(request_id, method, params):
        send({"id": request_id, "method": method, "params": params})
        for line in process.stdout:
            message = json.loads(line)  # stdout carries the protocol and nothing else
            if message.get("method") == "session/request_permission":
                asked.append(message["params"]["toolCall"]["title"])
                outcome = {"outcome": "selected", "optionId": option}
                if option == "cancel":
                    send({"method": "session/cancel", "params": {
                        "sessionId": message["params"]["sessionId"]}})
                    outcome = {"outcome": "cancelled"}
                send({"id": message["id"], "result": {"outcome": outcome}})
            elif message.get("method") == "session/update":
                texts.append(message["params"]["update"]["content"]["text"])
            elif message.get("id") == request_id:
                return message["result"]
        pytest.fail("the server closed the connection")

    try:
        call("init", "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        session = call("new", "session/new", {"cwd": str(tmp_path), "mcpServers": [
            {"name": "x", "command": "x", "args": [], "env": []},
        ]})
        result = call("prompt", "session/prompt", {
            "sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "hi"}],
        })
    finally:
        process.kill()
        process.communicate()

    assert result["stopReason"] == ("cancelled" if option == "cancel" else "end_turn")
    assert texts[-1] == reply
    assert len(asked) == questions
