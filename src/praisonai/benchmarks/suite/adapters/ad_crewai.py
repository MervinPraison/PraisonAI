"""CrewAI adapter: Agent.kickoff for single tasks, Crew for workflows. Telemetry disabled by env."""
BASE_URL = None
MODEL = "openai/gpt-4o-mini"
IMPORT = "import crewai"
_m = {}


def do_import():
    import crewai
    from crewai.tools import tool
    _m.update(crewai=crewai, tool=tool)


def _llm():
    if "llm" not in _m:
        _m["llm"] = _m["crewai"].LLM(model=MODEL, base_url=BASE_URL, api_key="sk-bench")
    return _m["llm"]


def _weather():
    if "weather" not in _m:
        @_m["tool"]("get_weather")
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            return f"Sunny, 21 C in {city}"
        _m["weather"] = get_weather
    return _m["weather"]


def make_agent(instructions, tools=False, role="Assistant"):
    return _m["crewai"].Agent(role=role, goal="Answer the user's request", backstory=instructions,
                              llm=_llm(), tools=[_weather()] if tools else [], verbose=False)


def task(agent, prompt):
    return agent.kickoff(prompt).raw


async def atask(agent, prompt):
    return (await agent.kickoff_async(prompt)).raw


def new_conversation(agent):
    return []


def chat(agent, state, prompt):
    msgs = state + [{"role": "user", "content": prompt}]
    out = agent.kickoff(msgs).raw
    return msgs + [{"role": "assistant", "content": out}]


def _crew(agents, prompt):
    c = _m["crewai"]
    tasks = [c.Task(description=f"Step {i + 1}: {prompt}", expected_output="text",
                    agent=agents[i % len(agents)]) for i in range(3)]
    return c.Crew(agents=agents, tasks=tasks, process=c.Process.sequential, verbose=False).kickoff().raw


def multistep(instructions, prompt):
    return _crew([make_agent(instructions)], prompt)


def multiagent(instructions, prompt):
    return _crew([make_agent(instructions, role=f"Specialist {i}") for i in range(3)], prompt)
