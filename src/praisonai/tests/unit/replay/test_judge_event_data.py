"""How the context judge reads trace events and builds its prompts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from praisonai.replay.judge import ContextEffectivenessJudge


def _as_dict(event_type, seq, agent=None, data=None):
    return {"event_type": event_type, "sequence_num": seq, "agent_name": agent, "data": data or {}}


def _as_object(event_type, seq, agent=None, data=None):
    return SimpleNamespace(
        event_type=SimpleNamespace(value=event_type), sequence_num=seq, agent_name=agent, data=data,
    )


@pytest.mark.parametrize("make", [_as_dict, _as_object])
def test_memory_and_knowledge_go_to_the_nearest_agent(make, tmp_path):
    events = [
        make("memory_store", 1, "user", {"content_length": 1}),      # before A
        make("agent_start", 3, "A"),
        make("memory_search", 4, "user", {"query": "in A"}),
        make("agent_end", 5, "A"),
        make("knowledge_add", 6, "kb", {"source": "after A"}),
        make("agent_start", 10, "B"),
        make("agent_end", 12, "B"),
        make("knowledge_search", 15, "kb", {"query": "after B"}),
    ]
    judge = ContextEffectivenessJudge(reports_dir=tmp_path)

    memory = judge._extract_memory_events(events)
    assert memory == {"A": {
        "stores": [{"memory_type": "unknown", "content_length": 1, "metadata": {}}],
        "searches": [{"query": "in A", "result_count": 0, "memory_type": "unknown", "top_score": None}],
    }}
    knowledge = judge._extract_knowledge_events(events)
    assert knowledge["A"]["adds"] == [{"source": "after A", "chunk_count": 0, "metadata": {}}]
    assert [s["query"] for s in knowledge["B"]["searches"]] == ["after B"]


@pytest.mark.parametrize("make", [_as_dict, _as_object])
def test_memory_without_agents_keeps_the_event_name(make, tmp_path):
    judge = ContextEffectivenessJudge(reports_dir=tmp_path)
    assert list(judge._extract_memory_events([make("memory_store", 1, "user")])) == ["user"]


@pytest.mark.parametrize("chunked, context_chars", [(False, 1500), (True, 1000)])
def test_both_judge_paths_fill_the_same_prompt(chunked, context_chars, tmp_path):
    prompts = []
    judge = ContextEffectivenessJudge(reports_dir=tmp_path, chunked=chunked, chunk_size=100, auto_chunk=False)
    judge.prompt_template = (
        "{agent_goal}|{task_description}|{expected_output}|{input_text}|{tool_calls}|{tool_errors}"
        "|{input_validation_status}|{input_content}|{recipe_goal}|{context_summary}"
    )
    with patch(
        "praisonai.replay.judge._complete",
        lambda prompt, **kwargs: prompts.append(prompt) or "TASK_SCORE: 5",
    ), patch(
        "praisonai.replay.judge._smart_truncate", lambda text, max_chars=1000: f"{text[:9]}<{max_chars}>"
    ):
        judge._judge_agent(
            "writer",
            {
                "inputs": ["in"], "outputs": ["out"], "context": ["c" * 200],
                "tool_calls": [{"tool_name": "t", "args": 1, "result": "error x"}, "plain"],
            },
            yaml_info={
                "agent_map": {"writer": "w"}, "input_context": "image",
                "roles": {"w": {"goal": "goal", "tasks": {"x": {"description": "task", "expected_output": "text"}}}},
            },
            recipe_goal="recipe",
            input_validation_issues=["missing"],
        )

    assert prompts == [
        "goal<200>|task<500>|text<300>|in<800>|t(1)\nplai<500>|t: error <500>"
        "|⚠️ INPUT ISSUES DETECTED:\n  - missing|image|recipe"
        f"|ccccccccc<{context_chars}>"
    ]
