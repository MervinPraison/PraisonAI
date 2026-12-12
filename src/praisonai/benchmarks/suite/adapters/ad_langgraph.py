"""LangGraph adapter: explicit StateGraph (model node + ToolNode) with ChatOpenAI."""
BASE_URL = None
MODEL = "gpt-4o-mini"
IMPORT = "import langgraph.graph, langchain_openai"
_m = {}


def do_import():
    from langgraph.graph import StateGraph, MessagesState, START, END
    from langgraph.prebuilt import ToolNode, tools_condition
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.messages import SystemMessage
    _m.update(SG=StateGraph, MS=MessagesState, START=START, END=END, ToolNode=ToolNode,
              tools_condition=tools_condition, ChatOpenAI=ChatOpenAI, tool=tool, Sys=SystemMessage)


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
    m = _m
    model = _model().bind_tools([_weather()]) if tools else _model()
    def call(state):
        return {"messages": [model.invoke([m["Sys"](instructions)] + state["messages"])]}
    g = m["SG"](m["MS"])
    g.add_node("model", call)
    g.add_edge(m["START"], "model")
    if tools:
        g.add_node("tools", m["ToolNode"]([_weather()]))
        g.add_conditional_edges("model", m["tools_condition"])
        g.add_edge("tools", "model")
    else:
        g.add_edge("model", m["END"])
    return g.compile()


def task(agent, prompt):
    return agent.invoke({"messages": [("user", prompt)]})["messages"][-1].content


async def atask(agent, prompt):
    return (await agent.ainvoke({"messages": [("user", prompt)]}))["messages"][-1].content


def new_conversation(agent):
    return []


def chat(agent, state, prompt):
    return agent.invoke({"messages": state + [("user", prompt)]})["messages"]


def _pipeline(instructions, prompt, n_agents):
    m = _m
    model = _model()
    g = m["SG"](m["MS"])
    prev = m["START"]
    for i in range(3):
        sys_prompt = f"{instructions} (agent {i % n_agents})"
        def node(state, i=i, sys_prompt=sys_prompt):
            return {"messages": [model.invoke([m["Sys"](sys_prompt), ("user", f"Step {i + 1}: {prompt}\n\nPrevious: {state['messages'][-1].content}")])]}
        g.add_node(f"step{i}", node)
        g.add_edge(prev, f"step{i}")
        prev = f"step{i}"
    g.add_edge(prev, m["END"])
    return g.compile().invoke({"messages": [("user", prompt)]})["messages"][-1].content


def multistep(instructions, prompt):
    return _pipeline(instructions, prompt, 1)


def multiagent(instructions, prompt):
    return _pipeline(instructions, prompt, 3)
