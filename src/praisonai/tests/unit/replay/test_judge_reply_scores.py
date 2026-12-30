"""How the context judge reads the scores and fields in a judge's reply."""

from unittest.mock import patch

import pytest

from praisonai.replay.judge import ChunkedEvaluator, ContextEffectivenessJudge

MODE_FIELDS = {
    "context": ("TASK", "CONTEXT", "QUALITY", "INSTRUCTION", "HALLUCINATION", "ERROR"),
    "memory": ("RETRIEVAL", "STORAGE", "RECALL", "EFFICIENCY"),
    "knowledge": ("RETRIEVAL", "COVERAGE", "CITATION", "INTEGRATION"),
}


def _judge(reply, tmp_path, mode="context", tool_reply="INPUT_SCORE: 5", **options):
    """Judge a one-agent trace; the fake model gives ``reply`` for the agent."""
    events = [
        {"event_type": "agent_start", "sequence_num": 1, "agent_name": "writer", "data": {"input": "Write"}},
        {"event_type": "tool_call_end", "sequence_num": 2, "agent_name": "writer",
         "data": {"tool_name": "search", "result": "ok"}},
        {"event_type": "llm_response", "sequence_num": 3, "agent_name": "writer",
         "data": {"response_content": "A" * 300}},
        {"event_type": "agent_end", "sequence_num": 4, "agent_name": "writer", "data": {}},
    ]

    def complete(prompt, **kwargs):
        return tool_reply if prompt.startswith("Evaluate this tool call") else reply

    with patch("praisonai.replay.judge._complete", complete):
        return ContextEffectivenessJudge(mode=mode, reports_dir=tmp_path, **options).judge_trace(events)


def _scores(score):
    return [
        score.task_achievement_score, score.context_utilization_score, score.output_quality_score,
        score.instruction_following_score, score.hallucination_score, score.error_handling_score,
    ]


@pytest.mark.parametrize("value, expected", [
    ("2/10", 2.0), ("9/10", 9.0), ("8.5 / 10", 8.5), ("80/100", 8.0), ("4 out of 5", 8.0), ("20%", 2.0),
    ("[9]", 9.0), ("**9**", 9.0), ("9 (accurate)", 9.0),
    # Plain numbers are read as before.
    ("8", 8.0), ("7.5", 7.5), ("10", 10.0), ("+8", 8.0), ("8.", 8.0), ("0", 1.0), ("-1", 1.0), ("15", 10.0),
])
@pytest.mark.parametrize("mode", MODE_FIELDS)
def test_scores_are_read(mode, value, expected, tmp_path):
    fields = MODE_FIELDS[mode]
    report = _judge("\n".join(f"{name}_SCORE: {value}" for name in fields), tmp_path, mode)
    assert _scores(report.agent_scores[0])[:len(fields)] == pytest.approx([expected] * len(fields))


@pytest.mark.parametrize("value", ["N/A", "", "8-9", "[1-10]", "8/5", "high"])
def test_unreadable_scores_keep_the_defaults(value, tmp_path):
    report = _judge("\n".join(f"{name}_SCORE: {value}" for name in MODE_FIELDS["context"]), tmp_path)
    assert _scores(report.agent_scores[0]) == [5.0, 5.0, 5.0, 5.0, 10.0, 10.0]


@pytest.mark.parametrize("line", ["**{}:** {}", "**{}**: {}", "**{}: {}**", "- **{}:** {}", "### {}: {}"])
def test_decorated_fields_are_read(line, tmp_path):
    fields = [(f"{name}_SCORE", "2/10") for name in MODE_FIELDS["context"]]
    fields += [("FAILURE_DETECTED", "true"), ("FAILURE_REASON", "No input"), ("REASONING", "Made it up")]
    reply = "\n".join(line.format(*field) for field in fields)
    reply += "\n**SUGGESTIONS:**\n- Read the file\n- **ERROR_SCORE:** was low, add a retry"

    report = _judge(reply, tmp_path)

    score = report.agent_scores[0]
    assert _scores(score) == [2.0] * 6
    assert (score.failure_detected, score.failure_reason, score.reasoning) == (True, "No input", "Made it up")
    assert score.suggestions == ["Read the file", "**ERROR_SCORE:** was low, add a retry"]
    assert report.failures_detected == 1


def test_plain_text_fields_keep_their_markup(tmp_path):
    report = _judge("TASK_SCORE: 8\nREASONING: **Good** work, `x` is **right**", tmp_path)
    assert report.agent_scores[0].reasoning == "**Good** work, `x` is **right**"


def test_chunked_and_tool_scores_are_read(tmp_path):
    report = _judge(
        "\n".join(f"{name}_SCORE: 3/10" for name in MODE_FIELDS["context"]), tmp_path,
        tool_reply="INPUT_SCORE: 9/10\n**OUTPUT_SCORE:** 2\nCOMPLETENESS_SCORE: 30/100\nISSUES: none",
        chunked=True, chunk_size=100,
    )
    score = report.agent_scores[0]
    assert score.reasoning.startswith("[Chunked evaluation")
    assert _scores(score) == pytest.approx([3.0] * 6)
    tool = score.tool_evaluations[0]
    assert (tool.input_quality_score, tool.output_utilization_score, tool.result_completeness) == (9.0, 2.0, 3.0)
    assert tool.issues == []


@pytest.mark.parametrize("value", ["80/100", "nan", "1e400", "-1e400"])
def test_an_older_sdk_reads_plain_finite_numbers_only(value, tmp_path, monkeypatch):
    monkeypatch.delattr("praisonaiagents.eval.grader.parse_score_value", raising=False)
    report = _judge(f"**TASK_SCORE:** {value}\n**CONTEXT_SCORE:** 2\nQUALITY_SCORE: 8.5", tmp_path)
    assert _scores(report.agent_scores[0])[:3] == [5.0, 2.0, 8.5]


@pytest.mark.parametrize("reply, expected", [
    ("SCORE: 45/100", 4.5), ("**SCORE:** 4 out of 5", 8.0),
    ("SCORE: 8", 8.0), ("SCORE:\n8.5", 8.5), ("SCORE: 8-9", 8.0),
    ("SCORE: N/A for 3 parts\nSCORE: 8", 8.0), ("I give it 7", 7.0), ("No idea", 5.0),
    ("REASONING: Evaluated 3 parts\nSCORE:\nSCORE: 8", 8.0),
    ("**SCORE**: 45/100", 4.5),
    ("1. **SCORE:** 8", 8.0), ("2) SCORE: 45/100", 4.5),
    ("> 3. SCORE:\n8.5", 8.5),
])
def test_chunked_evaluator_score(reply, expected):
    with patch("praisonai.replay.judge._complete", return_value=reply):
        result = ChunkedEvaluator().evaluate_chunk("text", 0, 1, "{output}")
    assert result["score"] == pytest.approx(expected)
