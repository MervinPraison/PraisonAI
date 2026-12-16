"""LangChain adapter: langchain.agents.create_agent with ChatOpenAI (langchain + langchain-core + langchain-openai)."""
BASE_URL = None
MODEL = "gpt-4o-mini"
IMPORT = "import langchain.agents, langchain_openai"
UNSUPPORTED = {"multiagent": "LangChain's multi-agent orchestration lives in LangGraph (benchmarked separately)"}
MODES = {"multistep": "native (LCEL RunnableSequence)"}
_m = {}


def do_import():
    from langchain.agents import create_agent
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.runnables import RunnableLambda
    _m.update(create_agent=create_agent, ChatOpenAI=ChatOpenAI, tool=tool, RL=RunnableLambda)


def _model():
    if "model" not in _m:
        _m["model"] = _m["ChatOpenAI"](model=MODEL, base_url=BASE_URL, api_key="sk-bench")
    return _m["model"]


def _weather():
    if "weather" not in _m:
        @_m["tool"]
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            return f"Sunny, 21 C in {city}"
        _m["weather"] = get_weather
    return _m["weather"]


def make_agent(instructions, tools=False):
    return _m["create_agent"](_model(), tools=[_weather()] if tools else [], system_prompt=instructions)


def task(agent, prompt):
    return agent.invoke({"messages": [{"role": "user", "content": prompt}]})["messages"][-1].content


async def atask(agent, prompt):
    r = await agent.ainvoke({"messages": [{"role": "user", "content": prompt}]})
    return r["messages"][-1].content


def new_conversation(agent):
    return []


def chat(agent, state, prompt):
    return agent.invoke({"messages": state + [{"role": "user", "content": prompt}]})["messages"]


def multistep(instructions, prompt):
    model, RL = _model(), _m["RL"]
    def step(i):
        return RL(lambda prev, i=i: [("system", instructions),
                                     ("user", f"Step {i + 1}: {prompt}\n\nPrevious: {getattr(prev, 'content', prev)}")]) | model
    chain = step(0) | step(1) | step(2)
    return chain.invoke("").content
