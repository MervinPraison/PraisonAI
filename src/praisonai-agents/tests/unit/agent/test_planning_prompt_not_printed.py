"""The plan request of a LiteLLM agent is not printed unless the agent is verbose."""

from unittest.mock import MagicMock

from praisonaiagents import Agent


def test_the_plan_request_is_quiet():
    agent = Agent(instructions="x", llm="groq/llama", planning=True)
    planner = MagicMock()
    agent._ask_planner_model(planner, {"prompt": "plan this"})
    sent = planner._get_llm.return_value.get_response.call_args.kwargs
    assert (sent["verbose"], sent["stream"], sent["prompt"]) == (agent.verbose, False, "plan this")
