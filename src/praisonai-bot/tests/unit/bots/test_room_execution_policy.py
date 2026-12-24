"""``rooms.<name>.execution_policy`` limits every member turn."""

import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ExecutionConfig
from praisonaiagents.model_harness.scripted import ScriptedModel
from praisonaiagents.rooms import RoomConfig
from praisonaiagents.tools import WebSearchTool

from praisonai_bot.bots._config_schema import validate_gateway_config
from praisonai_bot.bots._room import GatewayRoom, build_rooms
from praisonai_bot.integration.team_chat import load_team, make_reply

CALLS = []


def look_up(topic: str) -> str:
    """Look a topic up."""
    CALLS.append(("look_up", topic))
    return f"facts on {topic}"


def take_note(text: str) -> str:
    """Save a note."""
    CALLS.append(("take_note", text))
    return "saved"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    CALLS.clear()


def _member(max_iter=20):
    return Agent(
        name="ada", instructions="x", output="silent", rules=False, tools=[look_up, take_note],
        model=ScriptedModel(), execution=ExecutionConfig(max_iter=max_iter),
    )


def _as_copy(agent):
    """Hand the room this very agent, as its own copy."""
    agent.clone_for_channel = lambda: agent
    return agent


def _room(agent, policy):
    return build_rooms({"standup": {"roster": ["ada"], "execution_policy": policy}}, {"ada": agent})["room:standup"]


def _run(room, script, use_async):
    # A clone keeps the model's name, not the double, so script the copy.
    room.agents["ada"].llm_instance = ScriptedModel(script)
    return asyncio.run(room.achat("go")) if use_async else room.chat("go")


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_outside_the_room_list_is_neither_offered_nor_run(use_async):
    room = _room(_member(), {"tools": ["look_up"]})
    script = [ScriptedModel.tool_call("take_note", {"text": "x"}), "done"]

    assert _run(room, script, use_async) == "**ada**: done"

    model = room.agents["ada"].llm_instance
    assert [r.tool_names for r in model.requests] == [("look_up",)] * 2
    assert CALLS == []
    assert "not in allowed tools" in str(model.requests[1].tool_results)


@pytest.mark.parametrize("use_async", [False, True])
def test_step_cap_stops_a_member_that_keeps_calling_tools(use_async):
    script = [ScriptedModel.tool_call("look_up", {"topic": str(i)}) for i in range(8)] + ["done"]
    _run(_room(_member(), {"max_iterations": 2}), script, use_async)
    assert len(CALLS) == 2


def test_mcp_client_stays_attached_but_unlisted_functions_are_refused():
    client = object()  # stands in for one client that serves many functions
    source = _as_copy(_member())
    source.tools = [look_up, take_note, client]
    agent = _room(source, {"tools": ["mcp_read"]}).agents["ada"]
    assert agent.tools == [client]
    assert agent._check_tool_approval_sync("mcp_write", {})["permission_denied"] is True


def test_source_agent_and_other_rooms_keep_their_own_limits():
    source = _member()
    limited = _room(source, {"max_iterations": 3, "tools": []}).agents["ada"]
    free = _room(source, None).agents["ada"]

    assert (limited._resolve_max_steps(), limited._perm_allow) == (3, frozenset())
    for agent in (source, free):
        assert (agent._resolve_max_steps(), agent._perm_allow) == (20, None)


def test_room_never_raises_a_members_own_budget():
    assert _room(_member(max_iter=2), {"max_iterations": 10}).agents["ada"]._resolve_max_steps() == 2


def test_yaml_policy_reaches_each_browser_chat_copy(monkeypatch, tmp_path):
    config = tmp_path / "team.yaml"
    config.write_text(
        "agents:\n  ada: {instructions: x, model: gpt-4o-mini, tools: []}\n"
        "rooms:\n  standup:\n    roster: [ada]\n"
        "    execution_policy: {max_iterations: 3, tools: [look_up]}\n"
        "channels:\n  telegram: {token: x, routes: {group: 'room:standup'}}\n"
    )
    seen = []

    async def achat(self, prompt, on_turn=None, **_):
        seen.extend(self.agents.values())

    async def post(member, content):
        pass

    monkeypatch.setattr(GatewayRoom, "achat", achat)
    room = load_team(str(config))
    asyncio.run(make_reply(room, post)("hello"))

    assert seen and seen[0] is not room.agents["ada"]
    assert [(a._resolve_max_steps(), a._perm_allow) for a in seen] == [(3, frozenset({"look_up"}))]


def test_tools_the_provider_runs_are_refused():
    source = _member()
    source.tools = [look_up, WebSearchTool()]
    with pytest.raises(ValueError, match="cannot limit.*web_search_preview.*'ada'"):
        _room(source, {"tools": []})
    assert _room(source, {"max_iterations": 2})  # no tool list, nothing to refuse

    native = _as_copy(_member())
    native.web_search = True
    with pytest.raises(ValueError, match="cannot limit.*web_search"):
        GatewayRoom(RoomConfig(name="s", roster=["ada"]), {"ada": native}, execution_policy={"tools": []})


@pytest.mark.parametrize("policy", [
    {"max_iterations": 0}, {"max_iterations": True}, {"max_iterations": "3"}, {"max_iterations": None},
    {"tools": "look_up"}, {"tools": None}, {"tools": [None]}, {"tools": [{"a": 1}]},
    {"approval_mode": "manual"}, ["max_iterations"],
])
def test_bad_policy_is_rejected_when_the_config_loads(policy):
    with pytest.raises(ValueError, match="execution_policy"):
        validate_gateway_config({
            "agents": {"ada": {}},
            "rooms": {"standup": {"roster": ["ada"], "execution_policy": policy}},
            "channels": {"telegram": {"token": "x", "routes": {"group": "room:standup"}}},
        })
    with pytest.raises(ValueError, match="execution_policy"):
        _room(_member(), policy)
