"""PraisonAI Agents adapter (used for PyPI baseline A, source build B, and the wrapper)."""
import os

BASE_URL = None
MODEL = "gpt-4o-mini"
IMPORT = "from praisonaiagents import Agent"
_m = {}


def do_import():
    from praisonaiagents import Agent, Task, AgentTeam
    _m.update(Agent=Agent, Task=Task, AgentTeam=AgentTeam)


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"Sunny, 21 C in {city}"


ASYNC_TOOLS = True  # atask() runs the agent's tools


def _env():
    if BASE_URL:
        os.environ["OPENAI_BASE_URL"] = BASE_URL
    os.environ.setdefault("OPENAI_API_KEY", "sk-bench")


def info():
    """Whether the run took the PRAISONAI_NATIVE fast path, which never imports the openai SDK.

    A proxy: it shows the SDK stayed out of the process, which the fast path guarantees and
    today's path never does. It cannot tell which transport carried each request.
    """
    import sys
    sdk_loaded = "openai" in sys.modules  # read first: the flag lookup below imports SDK modules
    try:  # the SDK's own reading of the flag, where the installed version has one
        from praisonaiagents.llm._fast_client import native_flag_on
    except ImportError:
        def native_flag_on():
            return os.environ.get("PRAISONAI_NATIVE", "").strip().lower() in ("1", "true", "yes", "on")
    if not native_flag_on():
        return {}
    return {"native_active": not sdk_loaded}


def make_agent(instructions, tools=False):
    _env()
    return _m["Agent"](instructions=instructions, model=MODEL, output="silent",
                       tools=[get_weather] if tools else None)


def task(agent, prompt):
    agent.clear_history()  # independent task: no carried-over history
    return agent.start(prompt)


async def atask(agent, prompt):
    agent.clear_history()
    return await agent.achat(prompt)


def new_conversation(agent):
    agent.clear_history()
    return None


def chat(agent, state, prompt):
    agent.start(prompt)
    return state


def multistep(instructions, prompt):
    """One agent, three sequential tasks, each receiving the previous output (AgentTeam)."""
    _env()
    A, T = _m["Agent"], _m["Task"]
    ag = A(name="worker", instructions=instructions, model=MODEL, output="silent")
    ts = [T(description=f"Step {i + 1}: {prompt}", expected_output="text", agent=ag) for i in range(3)]
    return _m["AgentTeam"](agents=[ag], tasks=ts, process="sequential", output="silent").start()


def parallel_steps(instructions, prompt):
    """One agent per entry, all in one parallel() workflow step; returns each branch's output."""
    _env()
    from praisonaiagents import AgentFlow
    from praisonaiagents.workflows import parallel
    ags = [_m["Agent"](name=f"agent{i}", instructions=x, model=MODEL, output="silent")
           for i, x in enumerate(instructions)]
    return AgentFlow(steps=[parallel(ags)]).start(prompt)["variables"]["parallel_outputs"]


def multiagent(instructions, prompt):
    """Three agents in a sequential pipeline (AgentTeam)."""
    _env()
    A, T = _m["Agent"], _m["Task"]
    ags = [A(name=f"agent{i}", instructions=instructions, model=MODEL, output="silent") for i in range(3)]
    ts = [T(description=f"Step {i + 1}: {prompt}", expected_output="text", agent=ags[i]) for i in range(3)]
    return _m["AgentTeam"](agents=ags, tasks=ts, process="sequential", output="silent").start()
