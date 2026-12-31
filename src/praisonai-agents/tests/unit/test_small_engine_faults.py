"""Small engine faults: trace brackets, task guardrail configs, RAG copies and options."""
import io
import re

import pytest

from praisonaiagents import GuardrailConfig, Task
from praisonaiagents.output.trace import TraceOutput
from praisonaiagents.rag.pipeline import RAG


@pytest.mark.parametrize("use_color", [True, False])
def test_brackets_in_a_tool_result_are_shown(use_color):
    out = io.StringIO()
    trace = TraceOutput(file=out, use_color=use_color)
    trace.tool_end("ls", 10, result="[/close] [red]x")
    trace.response("a [/b] [red]c", "agent")
    shown = re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue())  # without the colour codes
    assert "[/close]" in shown and "[red]x" in shown


def test_a_task_takes_a_guardrail_config():
    def check(output):
        return True, output

    task = Task(description="d", guardrails=GuardrailConfig(validator=check, max_retries=1))
    assert task._guardrail_fn is check
    assert task.max_retries == 1


class _Copies:
    def search(self, *args, **kwargs):
        return [{"text": text, "score": 1, "metadata": {}} for text in ("copy", "copy", "copy", "b", "c")]


def test_reranking_drops_copies_before_the_cut():
    rag = RAG(knowledge=_Copies(), llm=lambda prompt: "x")
    assert len(rag._search("q", top_k=3, rerank=True)) == 3


def test_an_option_the_model_function_does_not_take_is_left_out():
    rag = RAG(knowledge=_Copies(), llm=lambda prompt: "fine")
    assert rag.query("q", temperature=0.1).answer == "fine"


def test_both_guardrail_checks_ask_the_same_method():
    from praisonaiagents.guardrails.llm_guardrail import LLMGuardrail

    class Model:
        asked = []

        def chat(self, prompt, **options):
            self.asked.append("chat")
            return "PASS"

        def __call__(self, prompt):
            self.asked.append("call")
            return "FAIL: no"

    guardrail = LLMGuardrail(description="d", llm=Model())
    assert guardrail("text")[0] is False
    assert guardrail.validate_output("text")[0] is False
    assert Model.asked == ["call", "call"]


def test_the_flow_display_marks_a_failed_tool():
    from praisonaiagents.flow_display import FlowDisplay
    from praisonaiagents.main import display_tool_call

    display = FlowDisplay()
    display.start()
    try:
        display_tool_call("called function 'ls'", tool_name="ls", success=False, agent_name="a")
    finally:
        display.tracking = False
    assert display.agent_tools["a"] == ["ls (failed)"]
