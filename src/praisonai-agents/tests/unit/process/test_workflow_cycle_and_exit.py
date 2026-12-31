"""Tests for TRI-103: team workflow unconditional cycle warnings and 'exit' semantics."""

import asyncio
import json
import logging

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.process.process import Process


def _decision(value: str) -> str:
    return json.dumps({"response": "r", "decision": value})


@pytest.fixture(params=["start", "astart"])
def run_team(request, monkeypatch, tmp_path):
    """Run an AgentTeam(process='workflow') in both sync and async modes."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def _run(specs, answers=None):
        ran = []
        reply_map = {k: list(v) if isinstance(v, list) else v for k, v in (answers or {}).items()}
        names = [name for name, _ in specs]

        def chat(prompt, *args, **kwargs):
            name = next(n for n in names if f"[{n}]" in prompt)
            ran.append(name)
            ans = reply_map.get(name, f"<{name} result>")
            if isinstance(ans, list):
                ans = ans.pop(0) if ans else f"<{name} result>"
            return ans

        async def achat(prompt, *args, **kwargs):
            return chat(prompt)

        agent = Agent(name="A", instructions="x", model="gpt-4o-mini", output="silent", rules=False)
        agent.chat = chat
        agent.achat = achat
        tasks = [
            Task(name=name, description=f"[{name}]", agent=agent, **options)
            for name, options in specs
        ]
        team = AgentTeam(agents=[agent], tasks=tasks, process="workflow", output="silent")
        result = team.start() if request.param == "start" else asyncio.run(team.astart())
        return result, ran, {t.name: t for t in tasks}

    return _run


def _cycle_warnings(caplog):
    return [
        rec.getMessage()
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "cycle" in rec.getMessage().lower()
    ]


def test_unconditional_two_task_cycle_emits_warning(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        _, ran, _ = run_team([
            ("a", {"is_start": True, "next_tasks": ["b"]}),
            ("b", {"next_tasks": ["a"]}),
        ])

    warnings = _cycle_warnings(caplog)
    assert len(warnings) == 1
    assert "a -> b -> a" in warnings[0]
    assert "decision" in warnings[0].lower()
    # Still bounded by max_iter + len(tasks) rather than hanging forever.
    assert len(ran) == 12


def test_unconditional_self_loop_emits_warning(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        run_team([("loop_self", {"is_start": True, "next_tasks": ["loop_self"]})])

    warnings = _cycle_warnings(caplog)
    assert len(warnings) == 1
    assert "loop_self -> loop_self" in warnings[0]


def test_unconditional_cycle_with_lead_in_reports_cycle_only(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        run_team([
            ("start", {"is_start": True, "next_tasks": ["a"]}),
            ("a", {"next_tasks": ["b"]}),
            ("b", {"next_tasks": ["c"]}),
            ("c", {"next_tasks": ["a"]}),
        ])

    warnings = _cycle_warnings(caplog)
    assert len(warnings) == 1
    assert "a -> b -> c -> a" in warnings[0]
    assert "start ->" not in warnings[0]


def test_unconditional_cycle_via_then_task_without_when_emits_warning(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        run_team([
            ("a", {"is_start": True, "then_task": "b"}),
            ("b", {"then_task": "a"}),
        ])

    warnings = _cycle_warnings(caplog)
    assert len(warnings) == 1
    assert "a -> b -> a" in warnings[0]


@pytest.mark.parametrize("extra", [{}, {"next_tasks": ["publish", "write"]}, {"next_tasks": ["write"]}])
def test_decision_gated_cycle_does_not_emit_warning(run_team, caplog, extra):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        _, ran, _ = run_team(
            [
                ("write", {"is_start": True, "next_tasks": ["review"]}),
                (
                    "review",
                    {
                        "task_type": "decision",
                        "condition": {"yes": ["publish"], "no": ["write"]},
                        **extra,
                    },
                ),
                ("publish", {}),
            ],
            answers={"review": [_decision("no"), _decision("yes")]},
        )

    assert ran == ["write", "review", "write", "review", "publish"]
    assert _cycle_warnings(caplog) == []


def test_when_gated_cycle_does_not_emit_warning(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        _, ran, _ = run_team(
            [
                ("write", {"is_start": True, "next_tasks": ["gate"]}),
                (
                    "gate",
                    {
                        "when": "{{previous_output}} == high",
                        "then_task": "publish",
                        "else_task": "write",
                    },
                ),
                ("publish", {}),
            ],
            answers={"gate": ["low", "high"]},
        )

    assert ran == ["write", "gate", "write", "gate", "publish"]
    assert _cycle_warnings(caplog) == []


def test_ignored_back_edge_sibling_does_not_emit_warning(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        _, ran, _ = run_team([
            ("draft", {"is_start": True, "next_tasks": ["review"]}),
            ("review", {"next_tasks": ["publish", "draft"]}),
            ("publish", {}),
        ])

    assert ran == ["draft", "review", "publish"]
    assert _cycle_warnings(caplog) == []


@pytest.mark.parametrize("exit_target", ["exit", ["exit"], []])
def test_exit_ends_entire_workflow_including_pending_branches(run_team, caplog, exit_target):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        _, ran, tasks = run_team(
            [
                ("start", {"is_start": True, "next_tasks": ["check", "other"]}),
                (
                    "check",
                    {
                        "task_type": "decision",
                        "condition": {"stop": exit_target, "go": ["after_check"]},
                    },
                ),
                ("after_check", {"next_tasks": ["join"]}),
                ("other", {"next_tasks": ["join"]}),
                ("join", {}),
            ],
            answers={"check": _decision("stop")},
        )

    assert ran == ["start", "check"]
    assert tasks["after_check"].status == "not started"
    assert tasks["other"].status == "not started"
    assert tasks["join"].status == "not started"
    assert _cycle_warnings(caplog) == []


def test_exit_after_decision_cycle_ends_other_branches_without_cycle_warning(run_team, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        _, ran, tasks = run_team(
            [
                ("start", {"is_start": True, "next_tasks": ["work", "other"]}),
                ("work", {"next_tasks": ["check"]}),
                (
                    "check",
                    {
                        "task_type": "decision",
                        "condition": {"retry": ["work"], "stop": "exit"},
                    },
                ),
                ("other", {}),
            ],
            answers={"check": [_decision("retry"), _decision("stop")]},
        )

    assert ran == ["start", "work", "check", "work", "check"]
    assert tasks["other"].status == "not started"
    assert _cycle_warnings(caplog) == []


@pytest.mark.parametrize("is_async", [False, True])
def test_direct_process_workflow_warns_on_unconditional_cycle(monkeypatch, caplog, is_async):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = Agent(name="A", instructions="x", model="gpt-4o-mini", output="silent", rules=False)
    t1 = Task(name="a", description="a", agent=agent, is_start=True, next_tasks=["b"])
    t2 = Task(name="b", description="b", agent=agent, next_tasks=["a"])
    proc = Process(tasks={t1.id: t1, t2.id: t2}, agents=[agent], max_iter=2)

    with caplog.at_level(logging.WARNING, logger="praisonaiagents.process.process"):
        if is_async:
            async def _drain():
                async for tid in proc.aworkflow():
                    proc.tasks[tid].status = "completed"
            asyncio.run(_drain())
        else:
            for tid in proc.workflow():
                proc.tasks[tid].status = "completed"

    warnings = _cycle_warnings(caplog)
    assert len(warnings) == 1
    assert "a -> b -> a" in warnings[0]


def test_workflow_docstrings_document_exit_and_cycle_behavior():
    for method in (Process.workflow, Process.aworkflow):
        doc = (method.__doc__ or "").lower()
        assert "exit" in doc
        assert "branch" in doc
        assert "cycle" in doc
