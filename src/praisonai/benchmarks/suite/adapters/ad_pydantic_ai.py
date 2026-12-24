"""Pydantic AI adapter (OpenAIChatModel against the mock)."""
BASE_URL = None
UNSUPPORTED = {"many_threads": "this adapter shares one async client between agents, and an async client "
               "belongs to a single event loop"}
MODEL = "gpt-4o-mini"
IMPORT = "import pydantic_ai"
_m = {}


def do_import():
    import pydantic_ai
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    _m.update(Agent=pydantic_ai.Agent, Model=OpenAIChatModel, Provider=OpenAIProvider)


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"Sunny, 21 C in {city}"


def _model():
    if "model" not in _m:
        _m["model"] = _m["Model"](MODEL, provider=_m["Provider"](base_url=BASE_URL, api_key="sk-bench"))
    return _m["model"]


def make_agent(instructions, tools=False):
    return _m["Agent"](_model(), instructions=instructions, tools=[get_weather] if tools else [])


def task(agent, prompt):
    return agent.run_sync(prompt).output


async def atask(agent, prompt):
    return (await agent.run(prompt)).output


def new_conversation(agent):
    return []


def chat(agent, state, prompt):
    return agent.run_sync(prompt, message_history=state).all_messages()


def multistep(instructions, prompt):
    ag = make_agent(instructions)
    out = ""
    for i in range(3):
        out = task(ag, f"Step {i + 1}: {prompt}\n\nPrevious: {out}")
    return out


def multiagent(instructions, prompt):
    ags = [make_agent(instructions) for _ in range(3)]
    out = ""
    for i, ag in enumerate(ags):
        out = task(ag, f"Step {i + 1}: {prompt}\n\nPrevious: {out}")
    return out


MODES = {"multistep": "manual", "multiagent": "manual"}
