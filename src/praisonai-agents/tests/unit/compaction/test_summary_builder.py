"""Tests for the default structured summary builder.

Un-stubs the documented ``structured_template=True`` compaction feature: the
builder must render ``SUMMARY_TEMPLATE``'s section headers, preserve file paths
verbatim, and never raise (falling back to a plain summary on failure).
"""

from praisonaiagents.compaction import (
    ContextCompactor,
    CompactionConfig,
    DefaultSummaryBuilder,
)


_HEADERS = [
    "## Active Task",
    "## Completed Actions",
    "## In Progress",
    "## Pending Questions",
    "## Relevant Files / Paths",
    "## Remaining Work",
]


def _conversation():
    return [
        {"role": "system", "content": "You are a helpful agent."},
        {"role": "user", "content": "Refactor src/app/main.py to add logging."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "content": "contents of src/app/main.py"},
        {"role": "assistant", "content": "Should I also update tests/test_main.py?"},
        {"role": "user", "content": "Yes, update tests/test_main.py too."},
    ]


def test_output_contains_all_template_headers():
    builder = DefaultSummaryBuilder()
    out = builder.build_structured_summary(_conversation())
    for header in _HEADERS:
        assert header in out


def test_preserves_file_paths_verbatim():
    builder = DefaultSummaryBuilder()
    out = builder.build_structured_summary(_conversation())
    assert "src/app/main.py" in out
    assert "tests/test_main.py" in out


def test_captures_active_task_and_tool_call():
    builder = DefaultSummaryBuilder()
    out = builder.build_structured_summary(_conversation())
    assert "Refactor src/app/main.py" in out
    assert "read_file" in out


def test_assistant_question_is_pending_not_completed():
    # A proposing/asking assistant turn is unexecuted work: it belongs under
    # "Pending Questions", never "Completed Actions" (else a resumed agent would
    # skip work that was only discussed).
    builder = DefaultSummaryBuilder()
    out = builder.build_structured_summary(_conversation())
    completed = out.split("## Completed Actions", 1)[1].split("##", 1)[0]
    pending = out.split("## Pending Questions", 1)[1].split("##", 1)[0]
    assert "Should I also update tests/test_main.py?" in pending
    assert "Should I also update tests/test_main.py?" not in completed
    # Executed work (the tool call) is still recorded as completed.
    assert "read_file" in completed


def test_statement_after_question_is_not_pending():
    # Text after the last "?" is a statement, not an open question.
    builder = DefaultSummaryBuilder()
    out = builder.build_structured_summary(
        [{"role": "user", "content": "Can you fix the login bug? It fails on Safari."}]
    )
    pending = out.split("## Pending Questions", 1)[1].split("##", 1)[0]
    assert "Can you fix the login bug?" in pending
    assert "It fails on Safari" not in pending
    assert ".?" not in out


def test_compactor_preserves_context_after_questions_in_earlier_turns():
    compactor = ContextCompactor(config=CompactionConfig(structured_template=True))
    summary = compactor._build_structured_summary([
        {"role": "user", "content": "Investigate the login failure."},
        {"role": "assistant", "content": "Which browser? The browser logs are unavailable."},
        {"role": "user", "content": "Which version? Safari 17 is affected."},
        {"role": "assistant", "content": "I will check the release."},
        {"role": "user", "content": "Continue with the login issue."},
    ])

    in_progress = summary.split("## In Progress", 1)[1].split("##", 1)[0]
    pending = summary.split("## Pending Questions", 1)[1].split("##", 1)[0]
    assert [line for line in in_progress.splitlines() if line.startswith("- ")] == [
        "- Continue with the login issue.",
        "- The browser logs are unavailable.",
        "- Safari 17 is affected.",
    ]
    assert "Which browser?" in pending
    assert "Which version?" in pending
    assert "logs are unavailable" not in pending
    assert "Safari 17" not in pending


def test_never_raises_falls_back_to_plain_summary():
    builder = DefaultSummaryBuilder()
    # Malformed messages (None content, non-dict entries) must not raise.
    bad = [None, {"role": "user", "content": None}, 42]  # type: ignore
    out = builder.build_structured_summary(bad)  # type: ignore[arg-type]
    assert isinstance(out, str) and out


def test_merge_summaries_keeps_both():
    builder = DefaultSummaryBuilder()
    merged = builder.merge_summaries("PREV", "CUR")
    assert "PREV" in merged and "CUR" in merged
    assert builder.merge_summaries("", "CUR") == "CUR"
    assert builder.merge_summaries("PREV", "") == "PREV"


def test_compactor_defaults_builder_when_structured_template():
    compactor = ContextCompactor(config=CompactionConfig(structured_template=True))
    assert compactor.summary_builder is not None
    out = compactor._build_structured_summary(_conversation())
    assert "## Active Task" in out
    # No longer the one-line stub.
    assert not out.startswith("Summary of ")


def test_compactor_no_builder_when_disabled():
    compactor = ContextCompactor(
        config=CompactionConfig(structured_template=False)
    )
    assert compactor.summary_builder is None
    out = compactor._build_structured_summary(_conversation())
    assert out.startswith("Summary of ")
