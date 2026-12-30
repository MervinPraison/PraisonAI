"""``auto_approve`` of an approve step skips the question only when it is really true."""
import sys
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features.hybrid_workflow import _validate_job_workflow_steps
from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor


@pytest.fixture
def asked(monkeypatch):
    """The questions that a person got. Every answer is no."""
    questions = []

    class _Console:
        def request_approval_sync(self, request):
            questions.append(request)
            return SimpleNamespace(approved=False, reason="no", approver="user")

    monkeypatch.setattr("praisonaiagents.approval.backends.ConsoleBackend", _Console)
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    monkeypatch.delenv("SHIP_IT", raising=False)
    return questions


def _job(value, tmp_path):
    after = f'"{sys.executable}" -c "open(\'ran\', \'w\').close()"'
    return JobWorkflowExecutor({
        "name": "release", "flags": {"yes": {}},
        "steps": [{"name": "gate", "approve": {"description": "Ship", "auto_approve": value}},
                  {"name": "ship", "run": after}],
    }, str(tmp_path / "job.yaml"))


@pytest.mark.parametrize("value, args, env, skips", [
    (True, [], None, True), ("true", [], None, True), (" True ", [], None, True),
    ("{{ flags.yes }}", ["--yes"], None, True), ("${{ env.SHIP_IT }}", [], "true", True),
    (False, [], None, False), (None, [], None, False), ("false", [], None, False), ("", [], None, False),
    ("{{ flags.yes }}", [], None, False), ("{{ flags.other }}", ["--yes"], None, False),
    ("${{ env.SHIP_IT }}", [], None, False), ("${{ env.SHIP_IT }}", [], "no", False),
])
def test_only_true_skips_the_question(asked, monkeypatch, tmp_path, value, args, env, skips):
    if env:
        monkeypatch.setenv("SHIP_IT", env)
    result = _job(value, tmp_path).run(args)
    assert result["ok"] is skips and len(asked) == (0 if skips else 1)
    assert (tmp_path / "ran").exists() is skips


@pytest.mark.parametrize("value", ["yes", "{{ flags.yes }} or true", "{{ yes }}", 1, ["true"], {"a": 1}])
def test_anything_else_is_refused_before_the_first_step(asked, tmp_path, value):
    job = _job(value, tmp_path)
    with pytest.raises(ValueError, match="Step 1: auto_approve must be true, false"):
        job.run([])
    with pytest.raises(ValueError, match="auto_approve"):
        _validate_job_workflow_steps({"steps": [{"parallel": [job._data["steps"][0]]}], "type": "hybrid"}, "h.yaml")
    assert not asked and not (tmp_path / "ran").exists()
