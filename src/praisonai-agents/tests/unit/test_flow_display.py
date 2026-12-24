"""FlowDisplay draws the tools each agent called."""

import pytest

from praisonaiagents import main
from praisonaiagents.flow_display import FlowDisplay
from praisonaiagents.llm._helpers import notify_tool_call


@pytest.fixture
def flow(monkeypatch):
    monkeypatch.setattr(main, "sync_display_callbacks", dict(main.sync_display_callbacks))
    flow = FlowDisplay()
    flow.start()
    return flow


def test_a_tool_call_is_tracked(flow):
    notify_tool_call("lookup", {"query": "x"}, "found it")
    main.display_tool_call("Calling function: search", tool_name="search")
    assert dict(flow.agent_tools) == {"Unknown": ["lookup", "search"]}


def test_a_tool_is_drawn_beside_the_agent_that_ran_it(flow):
    notify_tool_call("lookup", {"query": "x"}, "found it", agent_name="ann")
    main.display_tool_call("Calling function: search", tool_name="search", agent_name="ann")
    assert flow.agents == ["ann"] and flow.agent_tools["ann"] == ["lookup", "search"]


def test_a_tool_named_only_in_the_text_is_tracked(flow):
    main.display_tool_call("Agent A called function 'lookup'")
    assert dict(flow.agent_tools) == {"Unknown": ["lookup"]}


def test_a_message_without_a_tool_is_not_a_tool_call(flow):
    main.display_tool_call("Available Tools: a, b")
    assert not flow.agent_tools
