"""Agno adapter: Agent with OpenAIChat; Workflow of Steps for multi-step and multi-agent. Telemetry off."""
BASE_URL = None
MODEL = "gpt-4o-mini"
IMPORT = "import agno.agent, agno.models.openai"
_m = {}


def do_import():
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat
    from agno.workflow import Workflow, Step
    from agno.db.in_memory import InMemoryDb
    _m.update(Agent=Agent, Chat=OpenAIChat, Workflow=Workflow, Step=Step, Db=InMemoryDb)


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"Sunny, 21 C in {city}"


def _model():
    return _m["Chat"](id=MODEL, base_url=BASE_URL, api_key="sk-bench")


def make_agent(instructions, tools=False, name=None, history=False):
    kw = {"db": _m["Db"](), "add_history_to_context": True, "num_history_runs": 10_000} if history else {}
    return _m["Agent"](name=name, model=_model(), instructions=instructions,
                       tools=[get_weather] if tools else None, telemetry=False, **kw)


def task(agent, prompt):
    return agent.run(prompt).content


async def atask(agent, prompt):
    return (await agent.arun(prompt)).content


def new_conversation(agent):
    # history needs a db-backed agent; swap in one built the same way
    _m["chat_agent"] = make_agent(agent.instructions, history=True)
    return None


def chat(agent, state, prompt):
    _m["chat_agent"].run(prompt, session_id="bench")
    return state


def _wf(agents, prompt):
    W, S = _m["Workflow"], _m["Step"]
    steps = [S(name=f"step{i}", agent=agents[i % len(agents)]) for i in range(3)]
    return W(name="bench", steps=steps, telemetry=False).run(prompt).content


def multistep(instructions, prompt):
    return _wf([make_agent(instructions)], prompt)


def multiagent(instructions, prompt):
    return _wf([make_agent(instructions, name=f"agent{i}") for i in range(3)], prompt)
