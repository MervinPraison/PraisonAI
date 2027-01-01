"""Runs the cases this package shares with the JavaScript package.

The cases and what their fields mean: src/praisonai-ts/tests/shared-cases/README.md.
"""
import asyncio
import json
import logging
import os
import re
import warnings
from pathlib import Path

import pytest

from .model_server import ModelServer

FOLDER = Path(__file__).resolve().parents[3] / "praisonai-ts" / "tests" / "shared-cases" / "cases"
CASES = [case for file in sorted(FOLDER.glob("*.json")) for case in json.loads(file.read_text(encoding="utf-8"))]
KEPT = {"messages", "tools", "model", "stream", "stream_options"}


def tools_of(trace):
    """The tools a case can name. Each writes its call into the trace."""
    def weather(city: str) -> str:
        """The weather in a city."""
        trace.append(f"weather {city}")
        return f"sunny in {city}"

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        trace.append(f"add {a} {b}")
        return a + b

    def person(name: str) -> dict:
        """Look a person up."""
        trace.append(f"person {name}")
        return {"name": name, "age": 30}

    def broken(city: str) -> str:
        """A tool that fails."""
        trace.append(f"broken {city}")
        raise ValueError("no such city")

    def nothing(city: str) -> None:
        """A tool without an answer."""
        trace.append(f"nothing {city}")

    return {tool.__name__: tool for tool in (weather, add, person, broken, nothing)}


def model_of(schema):
    from pydantic import create_model
    kinds = {"string": str, "integer": int, "number": float, "boolean": bool}
    return create_model("Answer", **{name: (kinds[part["type"]], ...) for name, part in schema["properties"].items()})


def make_agent(config, server, trace, name="Agent"):
    from praisonaiagents import Agent, ExecutionConfig, GuardrailConfig, ReflectionConfig
    from praisonaiagents.agent.retry_utils import RetryBackoffConfig
    from praisonaiagents.config.feature_configs import LLMConfig, ToolConfig
    config = dict(config)
    known = tools_of(trace)
    options = {
        "name": config.pop("name", name),
        "model": config.pop("model", "gpt-4o-mini"),
        "tools": [known[tool] for tool in config.pop("tools", [])],
    }
    limits = {"maxIterations": "max_iter", "maxToolCallsPerTurn": "max_tool_calls_per_turn", "maxBudget": "max_budget"}
    execution = {limits[key]: config.pop(key) for key in list(config) if key in limits}
    if execution:
        options["execution"] = ExecutionConfig(**execution)
    if "fallbackModels" in config:
        options["model"] = LLMConfig(options["model"], fallback_models=config.pop("fallbackModels"))
    if "retries" in config:
        options["retry"] = RetryBackoffConfig(base_delay=0.001, max_delay=0.001, max_retries=config.pop("retries"))
    if "mustSay" in config:
        word = config.pop("mustSay")
        options["guardrails"] = GuardrailConfig(
            validator=lambda output: (True, output) if word in output.raw else (False, f"say {word}"),
            max_retries=config.pop("maxGuardrailRetries", 3),
        )
    if "reflection" in config:
        options["reflection"] = ReflectionConfig(max_iterations=config.pop("reflection")["maxIterations"])
    if "parallelTools" in config:
        options["tool_config"] = ToolConfig(parallel=config.pop("parallelTools"))
    if "handoffs" in config:
        options["handoffs"] = [make_agent(other, server, trace) for other in config.pop("handoffs")]
    schema = config.pop("outputSchema", None)
    agent = Agent(**options, **config)
    agent.shared_case_schema = schema and model_of(schema)
    return agent


def ask(agent, question):
    question = {"prompt": question} if isinstance(question, str) else dict(question)
    names = {"toolChoice": "tool_choice"}
    options = {names.get(key, key): value for key, value in question.items() if key != "prompt"}
    if agent.shared_case_schema:
        options["output_pydantic"] = agent.shared_case_schema
    try:
        answer = agent.chat(question["prompt"], **options)
    except Exception as error:
        return {"failed": str(error)}
    if answer is None:  # chat() keeps the exception and answers None
        return {"failed": str(agent._last_error)}
    return answer.model_dump() if hasattr(answer, "model_dump") else answer


def run_team(case, server, trace):
    from praisonaiagents import AgentTeam, Task
    team = case["team"]
    agents = [make_agent(config, server, trace) for config in team["agents"]]
    tasks = [
        Task(name=f"task_{n}", description=text, expected_output="Text", agent=agents[n % len(agents)],
             async_execution=team["process"] == "parallel")
        for n, text in enumerate(case["ask"])
    ]
    if team["process"] == "parallel":  # start() runs such tasks one after the other
        asyncio.run(AgentTeam(agents=agents, tasks=tasks).astart())
    else:
        AgentTeam(agents=agents, tasks=tasks, process=team["process"]).start()
    return [task.result.raw if task.result else None for task in tasks]


def words(message):
    """A message as one line for each thing it says."""
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(part.get("text") or f"[{part['type']}]" for part in content)
    lines = [f"{message['role']}: {content}"] if content else []
    for call in message.get("tool_calls") or []:
        lines.append(f"calls {call['function']['name']} {compact(call['function']['arguments'])}")
    return lines or [f"{message['role']}:"]


def compact(text):
    """JSON without optional spaces; other text as it is. A string result is JSON in Python, so it loses its quotes."""
    try:
        value = json.loads(text)
    except ValueError:
        return text
    return value if isinstance(value, str) else json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def shown(body):
    conversation, waiting = [], []
    for message in body["messages"]:
        if message["role"] == "system":
            continue
        if message["role"] == "tool":
            assert message["tool_call_id"] == waiting.pop(0), "answers stand in the order of the calls"
            message = {**message, "content": compact(message["content"])}
        conversation += words(message)
        waiting += [call["id"] for call in message.get("tool_calls") or []]
    assert not waiting, "every call has its answer"
    out = {"messages": conversation}
    if body["model"] != "gpt-4o-mini":
        out["model"] = body["model"]
    if body.get("tools"):
        out["tools"] = [tool["function"]["name"] for tool in body["tools"]]
    settings = {key: value for key, value in body.items() if key not in KEPT and value is not None}
    if "response_format" in settings:
        settings["response_format"] = settings["response_format"]["type"]
    return {**out, **settings}


def run_case(case):
    trace = []
    server = ModelServer(case["server"], lambda body: trace.append("request"))
    os.environ["OPENAI_BASE_URL"] = server.url
    try:
        if "team" in case:
            seen = {"results": run_team(case, server, trace)}
        else:
            agent = make_agent(case.get("agent", {}), server, trace)
            seen = {"results": [], "stopReasons": []}
            for question in case["ask"]:
                seen["results"].append(ask(agent, question))
                seen["stopReasons"].append(agent.last_stop_reason)
        if case.get("team", {}).get("process") == "parallel":  # they may arrive in any order
            server.bodies.sort(key=lambda body: [text in str(body["messages"]) for text in case["ask"]].index(True))
        system = [m["content"] for body in server.bodies for m in body["messages"][:1] if m["role"] == "system"]
        return {**seen, "requests": [shown(body) for body in server.bodies], "order": trace}, system
    finally:
        server.close()


def fits(expected, seen):
    """``seen``, with ``expected`` in place of every text that fits it: "…" there stands for any text."""
    if isinstance(expected, str) and isinstance(seen, str) and "…" in expected:
        return expected if re.fullmatch(".*".join(map(re.escape, expected.split("…"))), seen, re.S) else seen
    if isinstance(expected, list) and isinstance(seen, list) and len(expected) == len(seen):
        return [fits(*pair) for pair in zip(expected, seen)]
    if isinstance(expected, dict) and isinstance(seen, dict):
        return {key: fits(expected.get(key), value) for key, value in seen.items()}
    return seen


@pytest.fixture(autouse=True)
def quiet(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "shared-case")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("PRAISONAI_TELEMETRY", "false")
    monkeypatch.delenv("PRAISONAI_HISTORY_IMAGES", raising=False)
    # Before it takes a fallback model, Python waits some seconds whatever `retry` says.
    monkeypatch.setattr("praisonaiagents.agent.chat_mixin._sleep_unless_cancelled", lambda *args, **kwargs: None)
    logging.disable(logging.CRITICAL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logging.disable(logging.NOTSET)


@pytest.mark.offline
@pytest.mark.skipif(not CASES, reason="the JavaScript package is not checked out beside this one")
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_shared_case(case):
    expected = {**case["expect"], **case.get("differs", {}).get("python", {}).get("expect", {})}
    seen, system = run_case(case)
    for text in expected.pop("system", []):
        assert any(text in prompt for prompt in system), f"no system prompt says: {text}"
    assert fits(expected, {key: seen.get(key) for key in expected}) == expected
