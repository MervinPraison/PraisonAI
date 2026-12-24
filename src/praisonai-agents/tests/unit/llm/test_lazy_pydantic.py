"""A plain text task with PRAISONAI_NATIVE=1 never loads pydantic; everything built on it still works."""

import os
import pickle
import subprocess
import sys
import textwrap
import typing
from unittest import mock

import pytest

from praisonaiagents.llm import _fast_client, openai_client

_TESTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PACKAGE_ROOT = _fast_client.__file__.rsplit(os.sep, 3)[0]


def _run(tmp_path, script, native="1"):
    """Run ``script`` in a fresh process, with ``serve(*replies)`` as its LLM; return its last output line."""
    prelude = f"""
import asyncio, json, os, sys
sys.path[:0] = [{_TESTS!r}, {_PACKAGE_ROOT!r}]
from unit.llm._fake_llm_transport import ScriptedServer, completion
from praisonaiagents import Agent
def serve(*replies):
    server = ScriptedServer([(200, {{}}, reply) for reply in replies])
    os.environ["OPENAI_BASE_URL"] = server.url
    return server
def tool_call(name, arguments):
    return completion(None, [{{"id": "call_1", "type": "function",
                              "function": {{"name": name, "arguments": json.dumps(arguments)}}}}])
def agent(**kwargs):
    return Agent(instructions="x", llm="gpt-4o-mini", output="silent", **kwargs)
"""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("OPENAI_") and k.upper() not in _fast_client._SDK_ONLY_ENV}
    env.update(PRAISONAI_NATIVE=native, OPENAI_API_KEY="sk-local-fake", PRAISONAI_HOME=str(tmp_path),
               PRAISONAI_TELEMETRY_DISABLED="true", LITELLM_LOCAL_MODEL_COST_MAP="True")
    done = subprocess.run([sys.executable, "-c", prelude + textwrap.dedent(script)], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("run", ["agent().start('ping')", "agent().chat('ping')",
                                 "asyncio.run(agent().astart('ping'))"])
def test_plain_text_task_never_imports_pydantic(tmp_path, run):
    assert _run(tmp_path, f"""
        serve(completion("pong"))
        print({run}, "pydantic" in sys.modules)
    """) == "pong False"


@pytest.mark.parametrize("native", ["0", "1"])
def test_structured_output_still_returns_the_model(tmp_path, native):
    assert _run(tmp_path, """
        server = serve(completion('{"city": "Paris"}'))
        from pydantic import BaseModel
        class Place(BaseModel):
            city: str
        print(repr(agent().start("where?", output_pydantic=Place)), "city" in json.dumps(server.requests[0][2]))
    """, native) == "Place(city='Paris') True"


@pytest.mark.parametrize("native", ["0", "1"])
def test_tool_results_that_are_models_are_still_serialized(tmp_path, native):
    """The tool itself is the first to import pydantic."""
    assert _run(tmp_path, """
        server = serve(tool_call("weather", {"city": "Paris"}), completion("done"))
        def weather(city: str):
            '''Get the weather for a city.'''
            from pydantic import BaseModel
            class Weather(BaseModel):
                city: str
                celsius: int
            return Weather(city=city, celsius=21)
        answer = agent(tools=[weather]).start("weather?")
        result = [m for m in server.requests[1][2]["messages"] if m["role"] == "tool"][0]["content"]
        print(answer, json.loads(result) == {"city": "Paris", "celsius": 21})
    """, native) == "done True"


@pytest.mark.parametrize("native", ["0", "1"])
def test_hooks_still_fire(tmp_path, native):
    assert _run(tmp_path, """
        serve(completion("pong"))
        from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
        registry, seen = HookRegistry(), []
        for event in (HookEvent.BEFORE_AGENT, HookEvent.BEFORE_LLM, HookEvent.AFTER_LLM):
            @registry.on(event)
            def record(data):
                seen.append(type(data).__name__)
                return HookResult.allow()
        print(agent(hooks=registry).start("ping"), sorted(seen))
    """, native) == "pong ['AfterLLMInput', 'BeforeAgentInput', 'BeforeLLMInput']"


# -- the names that moved off the import path keep working ----------------------

def test_lazy_names_are_the_real_classes():
    import pydantic
    from praisonaiagents import main
    from praisonaiagents.agent._lazy_display import _get_display_functions
    from praisonaiagents.main import BaseModel, ConfigDict, ReflectionOutput, TaskOutput
    from praisonaiagents.output import models

    assert TaskOutput is models.TaskOutput
    assert ReflectionOutput is main.ReflectionOutput
    assert (BaseModel, ConfigDict) == (pydantic.BaseModel, pydantic.ConfigDict)
    assert (openai_client.BaseModel, openai_client.ConfigDict) == (BaseModel, ConfigDict)
    assert _get_display_functions()["ReflectionOutput"] is ReflectionOutput
    for module in (main, openai_client):
        with pytest.raises(AttributeError):
            module.no_such_name
    with pytest.raises(KeyError):
        _get_display_functions()["no_such_name"]


def test_lazy_models_can_be_pickled_subclassed_and_patched():
    from praisonaiagents import main
    output = main.TaskOutput(description="d", raw="r", agent="a")
    reflection = main.ReflectionOutput(reflection="fine", satisfactory="yes")
    assert pickle.loads(pickle.dumps(output)) == output
    assert pickle.loads(pickle.dumps(reflection)) == reflection
    # A pickle written before the class moved names praisonaiagents.main.
    assert pickle.loads(b"cpraisonaiagents.main\nReflectionOutput\n.") is main.ReflectionOutput

    class Mine(main.TaskOutput):
        extra: int = 1
    assert isinstance(Mine(description="d", raw="r", agent="a"), main.TaskOutput)

    original = main.TaskOutput
    with mock.patch("praisonaiagents.main.TaskOutput", "fake"):
        assert main.TaskOutput == "fake"
    assert main.TaskOutput is original


@pytest.mark.parametrize("module, name", [("main", "TaskOutput"), ("main", "ReflectionOutput"), ("main", "BaseModel"),
                                          ("llm.openai_client", "BaseModel")])
def test_lazy_names_resolve_while_another_thread_holds_the_lazy_import_lock(tmp_path, module, name):
    """agents/agents.py imports main.TaskOutput while it is itself being imported. A thread in
    ``praisonaiagents.AgentTeam`` holds the shared lock and waits for that import: no deadlock."""
    assert _run(tmp_path, f"""
        import importlib, threading
        from praisonaiagents._lazy import _cache_lock
        module = importlib.import_module("praisonaiagents.{module}")
        found = []
        thread = threading.Thread(target=lambda: found.append(getattr(module, {name!r})), daemon=True)
        with _cache_lock:
            thread.start()
            thread.join(30)
            alive = thread.is_alive()
        print("deadlock" if alive else "resolved" if [c.__name__ for c in found] == [{name!r}] else "failed")
    """) == "resolved"


def test_type_checkers_still_see_the_real_names():
    """The package is py.typed: a module ``__getattr__`` visible to mypy/pyright turns every typo into ``Any``."""
    import ast
    from praisonaiagents import main
    for module, names in ((main, {"TaskOutput", "ReflectionOutput", "BaseModel", "ConfigDict"}),
                          (openai_client, {"BaseModel", "ConfigDict"})):
        with open(module.__file__, encoding="utf-8") as source:
            body = ast.parse(source.read()).body
        seen = set()
        for node in body:
            typing_only = isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING"
            for statement in node.body if typing_only else [node]:
                if isinstance(statement, (ast.Import, ast.ImportFrom)):
                    seen |= {alias.asname or alias.name for alias in statement.names}
                elif isinstance(statement, ast.Assign):
                    seen |= {target.id for target in statement.targets if isinstance(target, ast.Name)}
        assert names <= seen and "__getattr__" not in seen


def test_client_type_hints_still_resolve_to_basemodel():
    from pydantic import BaseModel
    client = openai_client.OpenAIClient
    assert typing.get_type_hints(client.build_messages)["output_pydantic"] == typing.Optional[BaseModel]
    for method in (client.parse_structured_output, client.aparse_structured_output):
        assert typing.get_type_hints(method)["response_format"] is BaseModel


def test_reflection_schema_sent_to_the_model_is_unchanged():
    """A docstring on the class would travel in the request as ``description``."""
    from praisonaiagents.main import ReflectionOutput
    assert ReflectionOutput.model_json_schema() == {
        "title": "ReflectionOutput", "type": "object", "required": ["reflection", "satisfactory"],
        "properties": {"reflection": {"title": "Reflection", "type": "string"},
                       "satisfactory": {"title": "Satisfactory", "type": "string", "enum": ["yes", "no"]}}}


def test_reflection_imports_preserve_distinct_schema_and_pickle_paths():
    from praisonaiagents import ReflectionOutput, main
    from praisonaiagents.output import models

    assert models.ReflectionOutput.model_json_schema()["description"] == (
        "Output model for self-reflection results."
    )
    assert ReflectionOutput is main.ReflectionOutput
    assert ReflectionOutput is not models.ReflectionOutput
    assert ReflectionOutput.__module__ == "praisonaiagents.main"
    assert models.ReflectionOutput.__module__ == "praisonaiagents.output.models"
    assert pickle.loads(pickle.dumps(ReflectionOutput)) is ReflectionOutput
    assert pickle.loads(pickle.dumps(models.ReflectionOutput)) is models.ReflectionOutput


def test_openai_client_wildcard_keeps_lazy_public_imports(tmp_path):
    assert _run(tmp_path, """
        from praisonaiagents.llm import openai_client
        pydantic_loaded_before = "pydantic" in sys.modules
        exports = {}
        exec("from praisonaiagents.llm.openai_client import *", exports)
        import pydantic
        print(pydantic_loaded_before, exports.get("BaseModel") is pydantic.BaseModel,
              exports.get("ConfigDict") is pydantic.ConfigDict,
              exports["OpenAIClient"] is openai_client.OpenAIClient)
    """) == "False True True True"
