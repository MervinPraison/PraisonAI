"""Regression test for issue #4374: ``run <file>.yaml`` must reach the agent
runner, not the async-jobs argparse parser.

The legacy dispatcher routed every ``args.command == 'run'`` to the async-jobs
API (``handle_run_command``), whose argparse only accepts
``{submit,status,result,cancel,list,stream}``. So the documented example
``praisonai run agents.yaml`` (and the unified dispatcher's rewrite of
``praisonai agents.yaml`` -> ``run agents.yaml``) hit the jobs parser and
failed with ``invalid choice`` (exit 2) instead of running the team.

This drives the real router and asserts a YAML file first token is handed to
the modern Typer agent runner while genuine job verbs still reach jobs.
"""

import re

import pytest


def _load_module():
    try:
        import praisonai_code.cli.legacy.praison_ai as pa
    except ImportError as exc:  # pragma: no cover - depends on optional wrapper
        pytest.skip(f"legacy dispatcher unavailable: {exc}")
    return pa


def _require_wrapper_argparse():
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        import_wrapper_module("praisonai.cli.legacy.dispatch.argparse_builder")
    except ImportError as exc:  # pragma: no cover - depends on optional wrapper
        pytest.skip(f"wrapper argparse builder unavailable: {exc}")


def _run_with_argv(monkeypatch, pa, argv):
    """Run the real router with ``argv`` capturing run-vs-jobs dispatch."""
    calls = {"run_app": None, "jobs": None}

    import praisonai_code.cli.commands.run as run_mod
    import praisonai_code.cli.features.jobs as jobs_mod

    def fake_run_app(args=None, *a, **k):
        calls["run_app"] = list(args) if args is not None else []

    def fake_handle_run_command(unknown_args, *a, **k):
        calls["jobs"] = list(unknown_args)

    monkeypatch.setattr(run_mod, "app", fake_run_app)
    monkeypatch.setattr(jobs_mod, "handle_run_command", fake_handle_run_command)

    import sys as _sys
    monkeypatch.setattr(_sys, "argv", argv)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        pa.PraisonAI().main()
    return calls, exc_info.value.code


def test_run_yaml_file_reaches_agent_runner_not_jobs(monkeypatch, tmp_path):
    pa = _load_module()
    _require_wrapper_argparse()

    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")
    monkeypatch.chdir(tmp_path)

    calls, code = _run_with_argv(
        monkeypatch, pa, ["praisonai", "run", str(yaml_path)]
    )

    # The YAML path went to the modern agent runner, not the jobs parser.
    assert calls["jobs"] is None
    assert calls["run_app"] == [str(yaml_path)]
    assert code == 0


def test_run_missing_yaml_reaches_agent_runner_not_jobs(monkeypatch, tmp_path):
    """Issue #5095: ``run <file>.yaml`` must reach the agent runner even when
    the file does not exist (typo/wrong dir), so it is the runner — not the
    async-jobs ``invalid choice`` / missing-``job_id`` parser — that ultimately
    handles the path and can report a clear error, instead of the confusing
    jobs failure that made the documented onboarding path look broken.

    This asserts dispatch only: the runner ``app`` is stubbed by the recorder,
    so the target is not read here. The point is that a YAML-suffixed target is
    routed to the agent runner regardless of whether the file exists on disk."""
    pa = _load_module()
    _require_wrapper_argparse()
    monkeypatch.chdir(tmp_path)

    missing = str(tmp_path / "agents.yaml")  # never created on disk
    calls, code = _run_with_argv(
        monkeypatch, pa, ["praisonai", "run", missing]
    )

    # A YAML-suffixed target routes to the agent runner, not the jobs argparse
    # parser, even when the file is absent.
    assert calls["jobs"] is None
    assert calls["run_app"] == [missing]
    assert code == 0


def test_run_submit_still_reaches_jobs(monkeypatch, tmp_path):
    pa = _load_module()
    _require_wrapper_argparse()
    monkeypatch.chdir(tmp_path)

    calls, code = _run_with_argv(
        monkeypatch, pa, ["praisonai", "run", "submit", "do a thing"]
    )

    # A genuine job verb still reaches the jobs API unchanged.
    assert calls["run_app"] is None
    assert calls["jobs"] == ["submit", "do a thing"]
    assert code == 0


def test_run_submit_wins_over_same_named_path(monkeypatch, tmp_path):
    pa = _load_module()
    _require_wrapper_argparse()

    # A stray file named after a job verb must NOT steal the jobs invocation.
    (tmp_path / "submit").write_text("not yaml")
    monkeypatch.chdir(tmp_path)

    calls, code = _run_with_argv(
        monkeypatch, pa, ["praisonai", "run", "submit", "do a thing"]
    )

    assert calls["run_app"] is None
    assert calls["jobs"] == ["submit", "do a thing"]
    assert code == 0


def test_modern_run_delegation_does_not_reenter_run_app(monkeypatch, tmp_path):
    """Issue #5597: ``python -m praisonai <file>.yaml`` must not recurse.

    The modern Typer ``run`` command delegates YAML execution to the legacy
    ``PraisonAI`` class. That class re-parses ``sys.argv`` (``run <file>.yaml``)
    and, before this fix, dispatched the ``run`` command straight back into the
    modern ``run_app`` — which calls the legacy executor again, looping forever
    until ``maximum recursion depth exceeded``.

    With the ``PRAISONAI_IN_MODERN_RUN`` re-entrancy sentinel set (as the modern
    runner does while delegating), the legacy ``run`` branch must execute the
    YAML directly instead of bouncing back to ``run_app``.
    """
    pa = _load_module()
    _require_wrapper_argparse()

    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")
    monkeypatch.chdir(tmp_path)

    calls = {"run_app": None, "jobs": None}
    ran = {"direct": False}

    import praisonai_code.cli.commands.run as run_mod
    import praisonai_code.cli.features.jobs as jobs_mod

    def fake_run_app(args=None, *a, **k):
        calls["run_app"] = list(args) if args is not None else []

    def fake_handle_run_command(unknown_args, *a, **k):
        calls["jobs"] = list(unknown_args)

    # Stub the agents generator so the direct YAML execution path is observed
    # without spinning up a real team / LLM call.
    class _FakeGenerator:
        def __init__(self, *a, **k):
            ran["direct"] = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def generate_crew_and_kickoff(self):
            return "READY"

    monkeypatch.setattr(run_mod, "app", fake_run_app)
    monkeypatch.setattr(jobs_mod, "handle_run_command", fake_handle_run_command)
    monkeypatch.setattr(pa, "_get_agents_generator", lambda: _FakeGenerator)
    monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", "1")

    import sys as _sys
    monkeypatch.setattr(_sys, "argv", ["praisonai", "run", str(yaml_path)])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    result = pa.PraisonAI(agent_file=str(yaml_path)).main()

    # No re-entry into the modern runner (which caused the infinite recursion),
    # no mis-routing to jobs, and the YAML was executed directly instead.
    assert calls["run_app"] is None
    assert calls["jobs"] is None
    assert ran["direct"] is True
    assert result == "READY"


def test_modern_run_delegation_preserves_resolved_agent_file(monkeypatch, tmp_path):
    """Greptile #5606: the delegated legacy ``run`` branch must keep the
    constructor-provided (resolved, possibly absolute) ``agent_file`` instead of
    overwriting it with the relative ``sys.argv`` token.

    For ``run <file>.yaml --worktree`` the modern runner resolves the target to
    an absolute path *before* chdir'ing into the isolated worktree, then passes
    that path to ``PraisonAI(agent_file=...)``. If the legacy branch replaced it
    with the relative CLI arg, an untracked/ignored YAML (absent from the fresh
    worktree) would fail to load. This asserts the resolved path survives.
    """
    pa = _load_module()
    _require_wrapper_argparse()

    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")
    resolved = str(yaml_path)  # absolute path, as the worktree runner passes

    seen = {"agent_file": None}

    class _FakeGenerator:
        def __init__(self, agent_file, *a, **k):
            seen["agent_file"] = agent_file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def generate_crew_and_kickoff(self):
            return "READY"

    monkeypatch.setattr(pa, "_get_agents_generator", lambda: _FakeGenerator)
    monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", "1")

    import sys as _sys

    # sys.argv carries the *relative* CLI token; a bare "agents.yaml" that is not
    # present in the (simulated) new cwd. The resolved absolute path handed to the
    # constructor must win.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_sys, "argv", ["praisonai", "run", "agents.yaml"])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    result = pa.PraisonAI(agent_file=resolved).main()

    assert seen["agent_file"] == resolved
    assert result == "READY"


@pytest.mark.parametrize("previous", [None, "already-running"])
@pytest.mark.parametrize("raises", [False, True])
def test_profiled_yaml_run_sets_and_restores_modern_run_sentinel(
    monkeypatch, tmp_path, previous, raises
):
    """The profiled YAML path must guard against legacy re-dispatch recursion.

    ``_run_from_file_profiled`` delegates to the legacy ``PraisonAI.run()`` just
    like the non-profiled ``_run_from_file`` does. Without the
    ``PRAISONAI_IN_MODERN_RUN`` sentinel the legacy dispatcher would re-enter the
    modern Typer ``run`` app and recurse. This asserts the sentinel is set while
    the legacy ``run()`` executes and the prior value is restored afterwards so
    the suppression never leaks into a later in-process invocation.
    """
    import os

    import praisonai_code.cli.commands.run as run_mod

    observed = {"in_run": None}

    class _FakePraisonAI:
        config_list = [{"model": None}]

        def __init__(self, *a, **k):
            """Accept the legacy engine constructor arguments."""
            pass

        def run(self):
            """Observe routing state and optionally simulate execution failure."""
            observed["in_run"] = os.environ.get("PRAISONAI_IN_MODERN_RUN")
            if raises:
                raise RuntimeError("execution failed")
            return "DONE"

    import praisonai_code.cli.main as main_mod

    monkeypatch.setattr(main_mod, "PraisonAI", _FakePraisonAI)
    if previous is None:
        monkeypatch.delenv("PRAISONAI_IN_MODERN_RUN", raising=False)
    else:
        monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", previous)

    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")

    if raises:
        with pytest.raises(RuntimeError, match="execution failed"):
            run_mod._run_from_file_profiled(str(yaml_path), no_save=True)
    else:
        run_mod._run_from_file_profiled(str(yaml_path), no_save=True)

    # The sentinel was active for the duration of the legacy run...
    assert observed["in_run"] == "1"
    # ...and restored afterwards, including when legacy execution fails.
    assert os.environ.get("PRAISONAI_IN_MODERN_RUN") == previous


@pytest.mark.parametrize("previous", [None, "already-running"])
@pytest.mark.parametrize("boundary", ["mark_exec_start", "mark_exec_end"])
def test_profiled_yaml_restores_sentinel_when_profiler_raises(
    monkeypatch, tmp_path, previous, boundary
):
    """Profiler bookkeeping must not leak routing suppression into later runs."""
    import os

    import praisonai_code.cli.commands.run as run_mod
    import praisonai_code.cli.main as main_mod
    from praisonai_code.cli.features.cli_profiler import CLIProfiler

    class _Engine:
        """Execute without provider calls while retaining the real profiler."""

        def __init__(self, *args, **kwargs):
            """Accept the engine's normal initialization parameters."""

        def run(self):
            """Verify routing suppression is active during execution."""
            assert os.environ["PRAISONAI_IN_MODERN_RUN"] == "1"
            return "DONE"

    def fail_boundary(self):
        """Simulate an instrumentation failure at the selected boundary."""
        raise RuntimeError("profiler boundary failed")

    monkeypatch.setattr(main_mod, "PraisonAI", _Engine)
    monkeypatch.setattr(CLIProfiler, boundary, fail_boundary)
    if previous is None:
        monkeypatch.delenv("PRAISONAI_IN_MODERN_RUN", raising=False)
    else:
        monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", previous)
    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")

    with pytest.raises(RuntimeError, match="profiler boundary failed"):
        run_mod._run_from_file_profiled(str(yaml_path), no_save=True)
    assert os.environ.get("PRAISONAI_IN_MODERN_RUN") == previous


def _run_from_file_with_broken_import(monkeypatch, tmp_path):
    """Drive ``_run_from_file`` with the ``PraisonAI`` import forced to fail.

    Returns ``exc_info.value.code`` so callers can assert the deliberate
    ``typer.Exit(1)`` propagates instead of an ``UnboundLocalError`` leaking from
    the ``finally`` sentinel restore.
    """
    import typer
    import praisonai_code.cli.commands.run as run_mod

    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")

    # Force the guarded ``from praisonai_code.cli.main import PraisonAI`` to raise
    # before ``_prev_in_run`` would historically have been assigned.
    import builtins

    real_import = builtins.__import__

    def _boom(name, *args, **kwargs):
        if name == "praisonai_code.cli.main":
            raise ImportError("boom: simulated main import failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _boom)

    with pytest.raises(typer.Exit) as exc_info:
        run_mod._run_from_file(str(yaml_path))
    return exc_info.value.exit_code


def test_run_from_file_import_failure_exits_one_no_prior_sentinel(
    monkeypatch, tmp_path
):
    """Issue #5632: a failed ``PraisonAI`` import must surface ``typer.Exit(1)``
    (not ``UnboundLocalError`` from the ``finally`` sentinel restore), and must
    leave an *absent* sentinel absent."""
    monkeypatch.delenv("PRAISONAI_IN_MODERN_RUN", raising=False)

    import os

    code = _run_from_file_with_broken_import(monkeypatch, tmp_path)

    assert code == 1
    # The previously-absent sentinel is restored to absent, not left set to "1".
    assert "PRAISONAI_IN_MODERN_RUN" not in os.environ


def test_run_from_file_import_failure_exits_one_preserves_sentinel(
    monkeypatch, tmp_path
):
    """Issue #5632: when a sentinel already exists, a failed ``PraisonAI`` import
    must still exit 1 and leave the prior sentinel value unchanged."""
    monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", "preexisting")

    import os

    code = _run_from_file_with_broken_import(monkeypatch, tmp_path)

    assert code == 1
    # The existing sentinel is restored to its original value, not overwritten.
    assert os.environ.get("PRAISONAI_IN_MODERN_RUN") == "preexisting"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _run_yaml_for_real(monkeypatch, tmp_path, options):
    """Run ``run <options> agents.yaml`` with only the agent engine replaced.

    ``PraisonAI.run()`` reads ``sys.argv`` a second time with the legacy parser,
    so the real argv is set and that parser runs.
    """
    import sys
    from typer.testing import CliRunner

    import praisonai_code.cli.commands.run as run_mod
    from praisonai_code.cli.output import console

    pa = _load_module()
    _require_wrapper_argparse()
    seen = {}

    class FakeGenerator:
        def __init__(self, agent_file, framework, config_list, cli_config=None, **_kw):
            seen.update(framework=framework, cli_config=cli_config)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def generate_crew_and_kickoff(self):
            seen["mode"] = console.get_output_controller().mode
            return "the answer"

    (tmp_path / "agents.yaml").write_text(
        "framework: praisonai\ntopic: t\nagents:\n  a: {role: R, goal: G, instructions: Hi}\n"
    )
    argv = ["--no-save", "--no-checkpoint", *options, "agents.yaml"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(pa, "_get_agents_generator", lambda: FakeGenerator)
    monkeypatch.setattr(sys, "argv", ["praisonai", "run", *argv])
    controller = console.OutputController()
    monkeypatch.setattr(run_mod, "get_output_controller", lambda: controller)
    monkeypatch.setattr(console, "get_output_controller", lambda: controller)
    result = CliRunner().invoke(run_mod.app, argv)
    assert sys.argv == ["praisonai", "run", *argv]
    return result, seen, controller


@pytest.mark.parametrize("options,expected_framework", [
    (["--output", "verbose"], None),
    (["--output=actions"], None),
    (["-f", "praisonai"], "praisonai"),
    (["-fpraisonai"], "praisonai"),
    (["-f", "praisonai", "--profile"], "praisonai"),
])
def test_run_yaml_options_survive_the_legacy_parser(monkeypatch, tmp_path, options, expected_framework):
    result, seen, _ = _run_yaml_for_real(monkeypatch, tmp_path, options)

    assert result.exit_code == 0, result.output
    assert seen["framework"] == expected_framework


@pytest.mark.parametrize("options", [[], ["--profile"], ["--output", "json"]])
def test_run_yaml_refuses_plan(monkeypatch, tmp_path, options):
    """The YAML path has no read-only planning mode, so nothing may run."""
    result, seen, _ = _run_yaml_for_real(monkeypatch, tmp_path, ["--plan", *options])

    assert result.exit_code == 2
    # CI forces colors, which split the option name.
    message = re.sub(r"\x1b\[[0-9;]*m", "", result.stderr)
    assert "--plan" in message and "YAML" in message
    assert seen == {}


@pytest.mark.parametrize("mode", ["stream-json", "jsonl"])
@pytest.mark.parametrize("options", [[], ["--profile"]])
def test_run_yaml_stream_json_prints_only_events(monkeypatch, tmp_path, options, mode):
    import json

    from praisonai_code.cli.output.console import OutputMode

    result, seen, controller = _run_yaml_for_real(
        monkeypatch, tmp_path, ["--output", mode, *options]
    )

    assert result.exit_code == 0, result.output
    events = [json.loads(line)["event"] for line in result.stdout.splitlines()]
    assert events[:2] == ["start", "run.start"]
    assert "the answer" in result.stderr
    assert seen["mode"] == OutputMode.STREAM_JSON
    assert seen["cli_config"]["output"] == "stream-json"
    # The controller is process-wide: the next run must start neutral again.
    assert controller.mode == OutputMode.TEXT
    assert controller.event_stream is None


def test_run_yaml_session_id_is_not_read_as_save(monkeypatch):
    import sys

    import praisonai_code.cli.commands.run as run_mod

    argv = ["praisonai", "run", "-s", "abc", "--session=x", "a.yaml", "--", "-f", "x"]
    monkeypatch.setattr(sys, "argv", argv)
    with run_mod._legacy_argv():
        assert sys.argv == [
            "praisonai", "run", "--session=x", "a.yaml", "--", "-f", "x",
        ]
    assert sys.argv is argv
