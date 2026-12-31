"""iter_stream() on a model that cannot stream tool calls (Ollama) behaves as chat() does."""

from types import SimpleNamespace

from praisonaiagents.llm.llm import LLM


def lookup(city: str = "x") -> str:
    """Look up a city."""
    return "sunny"


def _reply(content, call=False):
    calls = None
    if call:
        calls = [SimpleNamespace(id="call-1", type="function", function=SimpleNamespace(
            name="lookup", arguments='{"city": "Paris"}'))]
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _stream(replies, **options):
    llm = LLM(model="ollama/llama3")
    sent, runs = [], []

    def completion(**kwargs):
        if not kwargs.get("tools"):  # the last request, with the tools off
            return {"choices": [{"message": {"content": "Final."}, "finish_reason": "stop"}]}
        sent.append([dict(m) for m in kwargs["messages"]])
        return replies(len(sent))

    llm._completion_with_retry = completion
    chunks = list(llm.get_response_stream(
        "weather?", tools=[lookup],
        execute_tool_fn=lambda name, args, **kwargs: runs.append(name) or "sunny", **options))
    return "".join(chunks), sent, runs


def test_an_empty_first_reply_is_asked_again():
    text, sent, runs = _stream(lambda n: _reply("" if n == 1 else "Sunny."))
    assert text == "Sunny."
    assert sent[1][-1]["role"] == "user" and "tool" in sent[1][-1]["content"]
    assert runs == []


def test_the_model_is_asked_again_only_once():
    text, sent, _ = _stream(lambda n: _reply(""))
    assert text == ""
    assert len(sent) == 2


def test_a_call_repeated_with_the_same_words_stops_early():
    text, sent, runs = _stream(
        lambda n: _reply("Let me check.", call=True) if n < 9 else _reply("Sunny."))
    assert runs == ["lookup"]
    assert text == "Let me check.Final."


def test_a_call_repeated_with_new_words_goes_on():
    text, _, runs = _stream(
        lambda n: _reply(f"Check {n}.", call=True) if n < 4 else _reply("Sunny."))
    assert runs == ["lookup"] * 3
    assert text.endswith("Sunny.")


def test_a_call_asked_for_again_by_steering_runs_again():
    notes = [[], ["look again"]]
    _, _, runs = _stream(
        lambda n: _reply("Let me check.", call=True) if n < 3 else _reply("Sunny."),
        steering_drain=lambda: notes.pop(0) if notes else [])
    assert runs == ["lookup"] * 2
