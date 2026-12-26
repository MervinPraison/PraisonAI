"""`praisonai workflow run` runs the steps of a file, or fails. It never reports success for nothing."""

import sys

import pytest

NESTED = """
workflow:
  name: Blog
  agents:
    writer: {role: Writer, goal: Write, instructions: Write}
  steps:
    - agent: writer
      action: Write
"""


@pytest.fixture
def workflow(tmp_path, monkeypatch, capsys):
    """Run `praisonai workflow <verb> flow.yaml ...` and return the exit code and the output."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")

    def run(text, *options, verb="run"):
        from praisonai.__main__ import main

        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        (tmp_path / "flow.yaml").write_text(text)
        monkeypatch.setattr(sys, "argv", ["praisonai", "workflow", verb, "flow.yaml", *options])
        with pytest.raises(SystemExit) as stop:
            main()
        return stop.value.code, " ".join(capsys.readouterr().out.split())

    return run


@pytest.mark.parametrize("kind", ["job", "hybrid"])
def test_a_job_file_runs_its_steps(workflow, tmp_path, kind):
    text = f"type: {kind}\nname: build\nsteps:\n  - name: make\n    run: mkdir made\n"
    code, out = workflow(text, "--dry-run")
    assert code == 0 and "1 steps planned" in out and not (tmp_path / "made").exists()
    assert workflow(text)[0] == 0
    assert (tmp_path / "made").is_dir()
    assert workflow(text)[0] == 1  # the folder exists now, so mkdir fails


def test_a_job_file_still_needs_the_permission(workflow, tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_ALLOW_JOB_WORKFLOWS")
    code, out = workflow("type: job\nsteps:\n  - run: mkdir made\n")
    assert code == 1 and "PRAISONAI_ALLOW_JOB_WORKFLOWS=true" in out
    assert not (tmp_path / "made").exists()


@pytest.mark.parametrize("verb", ["run", "validate"])
@pytest.mark.parametrize("text, hint", [
    pytest.param(NESTED, "Move `steps:` and `agents:` out of `workflow:`", id="workflow-as-root"),
    pytest.param("agents:\n  writer: {role: Writer, goal: g, instructions: i}\n", "praisonai flow.yaml", id="only-agents"),
    pytest.param("type: job\nname: x\nsteps: []\n", "Add `steps:` to the file.", id="empty-job"),
])
def test_a_file_without_steps_is_an_error(workflow, verb, text, hint):
    code, out = workflow(text, verb=verb)
    assert code == 1 and "no steps to run" in out and hint in out
    assert "success" not in out and "is valid" not in out


def test_a_broken_job_file_is_an_error(workflow):
    code, out = workflow("type: job\nflags: 5\nsteps:\n  - run: mkdir made\n")
    assert code == 1 and "Workflow failed" in out and "completed" not in out
