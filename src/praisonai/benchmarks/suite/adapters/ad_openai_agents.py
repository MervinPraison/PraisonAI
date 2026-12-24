"""OpenAI Agents SDK adapter (Chat Completions model, tracing disabled)."""
BASE_URL = None
MODEL = "gpt-4o-mini"
IMPORT = "import agents"
UNSUPPORTED = {"many_threads": "this adapter shares one async client between agents, and an async client "
               "belongs to a single event loop"}
_m = {}


def do_import():
    import agents
    from openai import AsyncOpenAI
    agents.set_tracing_disabled(True)
    _m.update(agents=agents, AsyncOpenAI=AsyncOpenAI)


def _model():
    if "client" not in _m:
        _m["client"] = _m["AsyncOpenAI"](base_url=BASE_URL, api_key="sk-bench")
    return _m["agents"].OpenAIChatCompletionsModel(model=MODEL, openai_client=_m["client"])


def _tool():
    if "tool" not in _m:
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            return f"Sunny, 21 C in {city}"
        _m["tool"] = _m["agents"].function_tool(get_weather)
    return _m["tool"]


def make_agent(instructions, tools=False, name="assistant"):
    A = _m["agents"]
    return A.Agent(name=name, instructions=instructions, model=_model(), tools=[_tool()] if tools else [])


def task(agent, prompt):
    return _m["agents"].Runner.run_sync(agent, prompt).final_output


async def atask(agent, prompt):
    return (await _m["agents"].Runner.run(agent, prompt)).final_output


def new_conversation(agent):
    return []


def chat(agent, state, prompt):
    r = _m["agents"].Runner.run_sync(agent, state + [{"role": "user", "content": prompt}])
    return r.to_input_list()


def multistep(instructions, prompt):
    """No built-in sequential workflow: three Runner calls, each fed the previous output (manual)."""
    ag = make_agent(instructions)
    out = ""
    for i in range(3):
        out = task(ag, f"Step {i + 1}: {prompt}\n\nPrevious: {out}")
    return out


def multiagent(instructions, prompt):
    """Three agents run in sequence by hand; SDK handoffs are model-driven, not a fixed pipeline."""
    ags = [make_agent(instructions, name=f"agent{i}") for i in range(3)]
    out = ""
    for i, ag in enumerate(ags):
        out = task(ag, f"Step {i + 1}: {prompt}\n\nPrevious: {out}")
    return out


MODES = {"multistep": "manual", "multiagent": "manual"}
