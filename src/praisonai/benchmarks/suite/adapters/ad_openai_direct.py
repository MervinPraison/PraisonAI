"""Direct-provider baseline: the raw openai SDK with no framework.

The floor for execution overhead and the reference request for token overhead.
"""
import json

BASE_URL = None
MODEL = "gpt-4o-mini"
IMPORT = "import openai"
UNSUPPORTED = {
    "multistep": "no framework: a direct SDK has no workflow construct",
    "multiagent": "no framework: a direct SDK has no multi-agent construct",
}
_m = {}

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def get_weather(city: str) -> str:
    return f"Sunny, 21 C in {city}"


def do_import():
    import openai
    _m["openai"] = openai


def make_agent(instructions, tools=False):
    o = _m["openai"]
    return {"sync": o.OpenAI(base_url=BASE_URL, api_key="sk-bench"),
            "async": o.AsyncOpenAI(base_url=BASE_URL, api_key="sk-bench"),
            "instructions": instructions, "tools": TOOLS if tools else None}


def _msgs(agent, prompt):
    return [{"role": "system", "content": agent["instructions"]}, {"role": "user", "content": prompt}]


def _loop(agent, messages):
    kw = {"tools": agent["tools"]} if agent["tools"] else {}
    while True:
        r = agent["sync"].chat.completions.create(model=MODEL, messages=messages, **kw)
        m = r.choices[0].message
        if not m.tool_calls:
            return m.content
        messages.append(m.model_dump(exclude_none=True))
        for c in m.tool_calls:
            args = json.loads(c.function.arguments)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": get_weather(**args)})


def task(agent, prompt):
    return _loop(agent, _msgs(agent, prompt))


async def atask(agent, prompt):
    r = await agent["async"].chat.completions.create(model=MODEL, messages=_msgs(agent, prompt))
    return r.choices[0].message.content


def new_conversation(agent):
    return [{"role": "system", "content": agent["instructions"]}]


def chat(agent, state, prompt):
    state.append({"role": "user", "content": prompt})
    out = _loop(agent, state)
    state.append({"role": "assistant", "content": out})
    return state
