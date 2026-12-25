"""`if:` conditions mean the same in job and hybrid workflows."""

import pytest

from praisonai_code.cli.features.hybrid_workflow import HybridWorkflowExecutor
from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor


@pytest.mark.parametrize("executor", [JobWorkflowExecutor, HybridWorkflowExecutor])
@pytest.mark.parametrize("condition, expected", [
    ("{{ flags.no_bump }}", True),
    ("not flags.dry", True),
    ("flags.no_bump and not flags.dry", True),
    ("flags.dry or 1 + 1 == 2", True),
    ("1 < 2 < 3", True),
    ("'WF_MODE' in env", True),
    ("env.get('WF_MODE') == 'on'", False),
    ("env['WF_MODE'] == 'on'", False),
    ("flags.missing", False),
    ("flags.__class__", False),
    ("__import__('os')", False),
    ("[1]", False),
    ("1 / 0", False),
    ("not valid python", False),
    ("", False),
])
def test_condition(executor, condition, expected, monkeypatch):
    monkeypatch.setenv("WF_MODE", "on")
    runner = executor({"flags": {"no-bump": {}, "dry": {}}}, "wf.yaml")
    flags = runner._parse_flags(["--no-bump"])
    assert flags == {"no_bump": True, "dry": False}
    assert runner._eval_condition(condition, flags) is expected
