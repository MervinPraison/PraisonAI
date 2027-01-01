"""Tests: YAML workflow runs gain permission gating on the unified `run` path.

`praisonai run workflow.yaml` reaches the Typer `run` engine (`_run_from_file`),
which already threads session continuity and emits structured `--output` events.
This verifies the remaining parity gap is closed: approval/permission flags
(`--approval`, `--approve-all-tools`, `--allow`/`--deny`) are forwarded into the
YAML engine's ``args`` so YAML agents are permission-gated exactly like
single-agent `run "<prompt>"`, instead of silently bypassing the approval gate.
"""

import sys
from types import ModuleType

import pytest

from praisonai_code.cli.commands import run as run_cmd


class _RecordingOutput:
    mode = "text"
    event_stream = None

    def __init__(self):
        self.is_json_mode = False
        self.info_messages = []

    def print_info(self, *a, **k):
        if a:
            self.info_messages.append(a[0])

    def print_warning(self, *a, **k):
        pass

    def print_error(self, *a, **k):
        pass

    def print_success(self, *a, **k):
        pass

    def emit_result(self, message=None, data=None):
        pass

    def emit_error(self, message=None, data=None):
        pass

    def emit_start(self, *args, **kwargs):
        """Accept the CLI's initial execution event."""


class _FakePraisonAI:
    """Captures the ``args`` object threaded onto the YAML engine."""

    last_instance = None

    def __init__(self, agent_file=None, framework=None):
        self.agent_file = agent_file
        self.framework = framework
        self.config_list = [{"model": "gpt-4o"}]
        self.args = None
        _FakePraisonAI.last_instance = self

    def run(self):
        return "workflow result"


@pytest.fixture(autouse=True)
def _patch_engine(monkeypatch):
    # Route the YAML run through a fake engine so no LLM/network is hit and we
    # can assert exactly which permission/session args were threaded through.
    monkeypatch.setattr(
        "praisonai_code.cli.main.PraisonAI", _FakePraisonAI, raising=False
    )
    monkeypatch.setattr(
        run_cmd, "get_output_controller", lambda: _RecordingOutput()
    )
    yield
    _FakePraisonAI.last_instance = None


@pytest.mark.parametrize("profiled", [False, True])
def test_explicit_approval_is_threaded_into_yaml_args(profiled):
    """Both YAML execution routes preserve explicit approval settings."""
    runner = run_cmd._run_from_file_profiled if profiled else run_cmd._run_from_file
    runner(
        "workflow.yaml",
        no_save=True,
        approval="plan",
        approve_all_tools=True,
        approval_timeout="30",
        permissions_config={"bash:rm *": "deny"},
    )
    args = _FakePraisonAI.last_instance.args
    assert args is not None
    assert args.approval == "plan"
    assert args.approve_all_tools is True
    assert args.approval_timeout == "30"


@pytest.mark.parametrize("profiled", [False, True])
def test_permission_patterns_default_to_console_backend(profiled):
    """Both YAML execution routes activate approval for permission patterns."""
    # --allow/--deny rules (permissions_config) with no explicit --approval must
    # still activate a console backend so deny/ask patterns are enforced.
    runner = run_cmd._run_from_file_profiled if profiled else run_cmd._run_from_file
    runner(
        "workflow.yaml",
        no_save=True,
        permissions_config={"bash:rm *": "deny"},
    )
    args = _FakePraisonAI.last_instance.args
    assert args is not None
    assert args.approval == "console"


@pytest.mark.parametrize("profiled", [False, True])
def test_no_permission_flags_leaves_approval_unset(profiled):
    """Profiling preserves the default without adding an approval override."""
    # Backward compatible: a plain --no-save YAML run with no session and no
    # permission flags threads no args at all, so the legacy engine's
    # getattr(..., 'approval', None) default preserves prior behaviour exactly.
    runner = run_cmd._run_from_file_profiled if profiled else run_cmd._run_from_file
    runner("workflow.yaml", no_save=True)
    assert _FakePraisonAI.last_instance.args is None


@pytest.mark.parametrize("profiled", [False, True])
def test_session_run_without_permission_flags_has_no_approval(profiled):
    """Auto-save alone does not select an approval backend on either route."""
    # A session run builds an args object for continuity, but must not carry an
    # approval override when no approval/permission flags were supplied.
    runner = run_cmd._run_from_file_profiled if profiled else run_cmd._run_from_file
    runner("workflow.yaml")  # no_save defaults False -> auto_save
    args = _FakePraisonAI.last_instance.args
    assert args is not None
    assert not hasattr(args, "approval")
    assert not hasattr(args, "approve_all_tools")


@pytest.mark.parametrize("profiled", [False, True])
def test_yaml_usage_is_added_to_earlier_totals(monkeypatch, profiled):
    """YAML agents write no totals of their own, on either route."""
    from praisonai_code.cli.state import project_sessions

    seen = []
    monkeypatch.setattr(
        project_sessions, "accumulate_session_usage",
        lambda *args, **kwargs: seen.append(kwargs["agent_saves_totals"]) or {},
    )
    runner = run_cmd._run_from_file_profiled if profiled else run_cmd._run_from_file
    runner("workflow.yaml")
    assert seen == [False]


@pytest.mark.parametrize("no_save", [False, True])
def test_custom_agent_usage_respects_no_save(monkeypatch, tmp_path, no_save):
    """Under --no-save, custom agent runs leave the on-disk session store untouched."""
    from types import SimpleNamespace
    import praisonaiagents
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonaiagents.telemetry.token_collector import TokenMetrics, get_token_collector
    from praisonai_code.cli.state import project_sessions

    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    store.add_message("s1", "user", "earlier question")
    store.add_message("s1", "assistant", "earlier answer")
    initial_usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "cached_tokens": 0,
        "total_tokens": 150,
        "cost": 0.01,
        "requests": 1,
    }
    store.update_session_metadata(
        "s1",
        usage=dict(initial_usage),
        total_tokens=150,
        cost=0.01,
    )

    monkeypatch.setattr(project_sessions, "get_project_session_store", lambda *a, **k: store)
    monkeypatch.setattr(project_sessions, "_resolve_usage_store", lambda *a, **k: store)
    monkeypatch.setattr(project_sessions, "session_exists_anywhere", lambda sid: sid == "s1")

    metadata_writes = []
    real_update = store.update_session_metadata

    def _spy_update(sid, **kwargs):
        metadata_writes.append((sid, kwargs))
        return real_update(sid, **kwargs)

    monkeypatch.setattr(store, "update_session_metadata", _spy_update)

    auto_titles = []
    monkeypatch.setattr(
        project_sessions,
        "maybe_auto_title_session",
        lambda sid, *a, **k: auto_titles.append(sid),
    )

    output = _RecordingOutput()
    monkeypatch.setattr(run_cmd, "get_output_controller", lambda: output)

    collector = get_token_collector()
    collector.reset()
    project_sessions.reset_tool_stats()

    class _Agent:
        def __init__(self, **config):
            self.chat_history = []
            self.name = config.get("name", "assistant")
            self.llm = config.get("llm", "gpt-4o-mini")

        def start(self, prompt):
            collector.track_tokens(
                "gpt-4o-mini",
                self.name,
                TokenMetrics(input_tokens=40, output_tokens=20),
            )
            project_sessions._on_after_tool(
                SimpleNamespace(tool_name="read_file", execution_time_ms=12.0, tool_error=None)
            )
            return "done"

    monkeypatch.setattr(praisonaiagents, "Agent", _Agent)
    try:
        run_cmd._run_custom_agent(
            {"name": "assistant"},
            "hi",
            model="gpt-4o-mini",
            session="s1",
            no_save=no_save,
        )
        # Verify accumulate_session_usage itself drained the collector (not our finally).
        assert collector.get_session_summary()["total_metrics"]["total_tokens"] == 0
    finally:
        collector.reset()
        project_sessions.reset_tool_stats()

    persisted = store.get_session("s1").metadata
    if no_save:
        assert metadata_writes == []
        assert auto_titles == []
        assert persisted["usage"] == initial_usage
        assert persisted["total_tokens"] == 150
        assert persisted["cost"] == 0.01
        assert "tool_stats" not in persisted
        # In-memory usage footer is still displayed cleanly with exact running totals.
        assert any("140 in / 70 out" in msg for msg in output.info_messages)
    else:
        assert metadata_writes
        assert auto_titles == ["s1"]
        assert persisted["usage"]["input_tokens"] == 140
        assert persisted["usage"]["output_tokens"] == 70
        assert persisted["total_tokens"] == 210
        assert persisted["tool_stats"]["read_file"]["calls"] == 1


@pytest.mark.parametrize(
    "route", ["prompt", "prompt_wrapper", "prompt_profiled", "yaml", "yaml_profiled"]
)
def test_no_save_never_mutates_existing_session_usage_or_title(monkeypatch, tmp_path, route):
    """Every `run` execution route honours --no-save without writing usage or auto-title."""
    from types import SimpleNamespace
    import praisonaiagents
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonaiagents.telemetry.token_collector import TokenMetrics, get_token_collector
    from praisonai_code.cli.state import project_sessions

    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    store.add_message("s1", "user", "earlier")
    store.add_message("s1", "assistant", "reply")
    initial_usage = {
        "input_tokens": 50,
        "output_tokens": 25,
        "cached_tokens": 0,
        "total_tokens": 75,
        "cost": 0.005,
        "requests": 1,
    }
    store.update_session_metadata(
        "s1", usage=dict(initial_usage), total_tokens=75, cost=0.005
    )

    monkeypatch.setattr(project_sessions, "get_project_session_store", lambda *a, **k: store)
    monkeypatch.setattr(project_sessions, "_resolve_usage_store", lambda *a, **k: store)
    monkeypatch.setattr(project_sessions, "session_exists_anywhere", lambda sid: sid == "s1")

    metadata_writes = []
    real_update = store.update_session_metadata
    monkeypatch.setattr(
        store,
        "update_session_metadata",
        lambda sid, **kw: metadata_writes.append((sid, kw)) or real_update(sid, **kw),
    )

    auto_titles = []
    monkeypatch.setattr(
        project_sessions,
        "maybe_auto_title_session",
        lambda sid, *a, **k: auto_titles.append(sid),
    )

    collector = get_token_collector()
    collector.reset()
    project_sessions.reset_tool_stats()

    def _emit_usage():
        collector.track_tokens(
            "gpt-4o-mini",
            "agent",
            TokenMetrics(input_tokens=30, output_tokens=15),
        )
        project_sessions._on_after_tool(
            SimpleNamespace(tool_name="grep", execution_time_ms=5.0, tool_error=None)
        )

    class _Agent:
        def __init__(self, **config):
            self.chat_history = []
            self.name = config.get("name", "RunAgent")
            self.llm = config.get("llm", "gpt-4o-mini")

        def start(self, prompt):
            _emit_usage()
            return "done"

    class _UsageFakePraisonAI(_FakePraisonAI):
        def __init__(self, agent_file=None, framework=None, _lazy_config_list=False):
            super().__init__(agent_file=agent_file, framework=framework)

        def run(self):
            _emit_usage()
            return "workflow result"

        def handle_direct_prompt(self, prompt):
            _emit_usage()
            return "prompt result"

    monkeypatch.setattr(praisonaiagents, "Agent", _Agent)
    monkeypatch.setattr("praisonai_code.cli.main.PraisonAI", _UsageFakePraisonAI, raising=False)
    monkeypatch.setattr(run_cmd, "_try_attach_runtime", lambda *a, **k: False)
    monkeypatch.setattr(run_cmd, "_maybe_autostart_runtime", lambda *a, **k: None)
    monkeypatch.setattr(run_cmd, "_begin_manifest_run", lambda *a, **k: None)
    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.wrapper_available",
        lambda: route == "prompt_wrapper",
    )

    class _Profiler:
        def __init__(self, config):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: None

    profiler_module = ModuleType("praisonai_code.cli.features.cli_profiler")
    profiler_module.CLIProfileConfig = lambda **kwargs: kwargs
    profiler_module.CLIProfiler = _Profiler
    monkeypatch.setitem(
        sys.modules, "praisonai_code.cli.features.cli_profiler", profiler_module
    )

    try:
        if route in ("prompt", "prompt_wrapper"):
            run_cmd._run_prompt("hi", model="gpt-4o-mini", session="s1", no_save=True)
        elif route == "prompt_profiled":
            run_cmd._run_prompt_profiled("hi", model="gpt-4o-mini", session="s1", no_save=True)
        elif route == "yaml":
            run_cmd._run_from_file("workflow.yaml", model="gpt-4o-mini", session="s1", no_save=True)
        elif route == "yaml_profiled":
            run_cmd._run_from_file_profiled("workflow.yaml", model="gpt-4o-mini", session="s1", no_save=True)
    finally:
        collector.reset()
        project_sessions.reset_tool_stats()

    persisted = store.get_session("s1").metadata
    assert metadata_writes == []
    assert auto_titles == []
    assert persisted["usage"] == initial_usage
    assert persisted["total_tokens"] == 75
    assert persisted["cost"] == 0.005
    assert "tool_stats" not in persisted


@pytest.mark.parametrize("profile_flag", ["--profile", "--profile-deep"])
@pytest.mark.parametrize("source", ["cli", "project"])
def test_profiled_cli_resolves_yaml_permissions(monkeypatch, tmp_path, profile_flag, source):
    """The parsed CLI carries resolved project and invocation rules to profiling."""
    import typer
    from typer.testing import CliRunner

    import praisonai_code.llm.credentials as credentials

    monkeypatch.setattr(credentials, "ensure_configured_or_onboard", lambda *a, **k: "gpt-4o")
    monkeypatch.setattr(run_cmd, "_auto_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(run_cmd, "_record_session_usage", lambda *a, **k: None)
    pattern = "bash:rm *"
    rules = {pattern: "deny"}
    monkeypatch.setattr(
        run_cmd, "_apply_config_defaults",
        lambda mcp, env, permissions: (mcp, env, rules if source == "project" else permissions, []),
    )
    captured = []
    monkeypatch.setattr(run_cmd, "_run_from_file_profiled", lambda *a, **k: captured.append(k))
    yaml_path = tmp_path / "workflow.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")
    app = typer.Typer()
    app.command()(run_cmd.run_main)
    argv = [str(yaml_path), profile_flag, "--no-save"]
    if source == "cli":
        argv.extend(["--deny", pattern])
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert captured[0]["permissions_config"] == rules


class _PreservedArgs:
    """Args pre-set on ``praison.args`` by the YAML ``run`` path."""

    def __init__(self, **kw):
        self.approval = None
        self.approve_all_tools = None
        self.approval_timeout = None
        self.output = None
        self.cli_project_sessions = False
        for k, v in kw.items():
            setattr(self, k, v)


def _run_main_preserving(monkeypatch, preserved):
    """Drive the *real* legacy ``PraisonAI.main()`` args-preservation boundary.

    parse_args() returns a fresh namespace (as it does after real CLI parsing);
    an invalid framework forces an early ``sys.exit`` right after the preservation
    loop and ``self.args = args`` assignment, so we can assert exactly which
    fields survived the reparse without executing any workflow/LLM.
    """
    from praisonai_code.cli.legacy import praison_ai as legacy

    class _Fresh:
        def __init__(self):
            self.framework = "definitely-not-a-real-framework"
            self.prompt_flag = None

    praison = legacy.PraisonAI.__new__(legacy.PraisonAI)
    praison.agent_file = "workflow.yaml"
    praison.framework = ""
    praison.config_list = [{"model": "gpt-4o"}]
    praison.args = preserved

    monkeypatch.setattr(praison, "parse_args", lambda: (_Fresh(), []))
    monkeypatch.setattr(legacy, "_load_env_once", lambda: None, raising=False)
    monkeypatch.setattr(legacy, "_ensure_availability_flags", lambda: None, raising=False)

    class _Boom(Exception):
        pass

    def _raise_available(_fw):
        raise ImportError("stop after preservation")

    monkeypatch.setattr(
        legacy, "_fw_validators_module",
        lambda: type("M", (), {"assert_framework_available": staticmethod(_raise_available)}),
        raising=False,
    )
    monkeypatch.setattr(legacy.sys, "exit", lambda *a: (_ for _ in ()).throw(_Boom()))

    with pytest.raises(_Boom):
        praison.main()
    return praison.args


def test_main_preserves_approval_across_parse_args_boundary(monkeypatch):
    # Regression: parse_args() replaces args, so approval settings threaded onto
    # praison.args must be re-applied or YAML runs silently bypass the gate.
    preserved = _PreservedArgs(
        approval="console", approve_all_tools=True, approval_timeout="30",
    )
    args = _run_main_preserving(monkeypatch, preserved)
    assert args.approval == "console"
    assert args.approve_all_tools is True
    assert args.approval_timeout == "30"


def test_main_preserves_approval_without_session_flag(monkeypatch):
    # --allow/--deny with --no-save sets approval but NOT cli_project_sessions;
    # the approval gate must still survive the reparse independently of sessions.
    preserved = _PreservedArgs(approval="console", cli_project_sessions=False)
    args = _run_main_preserving(monkeypatch, preserved)
    assert args.approval == "console"


def test_main_preserves_output_across_parse_args_boundary(monkeypatch):
    preserved = _PreservedArgs(output="stream-json")
    args = _run_main_preserving(monkeypatch, preserved)
    assert args.output == "stream-json"


def test_profiled_yaml_path_forwards_output_mode(monkeypatch):
    class _Profiler:
        def __init__(self, config):
            pass

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    profiler_module = ModuleType("praisonai_code.cli.features.cli_profiler")
    profiler_module.CLIProfileConfig = lambda **kwargs: kwargs
    profiler_module.CLIProfiler = _Profiler
    monkeypatch.setitem(
        sys.modules, "praisonai_code.cli.features.cli_profiler", profiler_module
    )

    run_cmd._run_from_file_profiled(
        "workflow.yaml",
        no_save=True,
        output_mode="stream-json",
    )

    args = _FakePraisonAI.last_instance.args
    assert args is not None
    assert args.output == "stream-json"


@pytest.mark.parametrize("profiled", [False, True])
@pytest.mark.parametrize("section", ["roles", "agents"])
@pytest.mark.parametrize("action", ["deny", "allow"])
def test_yaml_rules_reach_approval_decision(monkeypatch, tmp_path, profiled, section, action):
    """Resolved rules survive reparse, YAML merge and actual backend decisions."""
    import asyncio
    import logging

    from praisonai.agents_generator import AgentsGenerator
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter
    from praisonai_code.cli.legacy.praison_ai import PraisonAI
    from praisonaiagents.approval.protocols import ApprovalRequest

    monkeypatch.chdir(tmp_path)
    runner = run_cmd._run_from_file_profiled if profiled else run_cmd._run_from_file
    rules = {"audit_probe:*": action}
    runner("workflow.yaml", no_save=True, permissions_config=rules)
    with monkeypatch.context() as parsing_patch:
        args = _run_main_preserving(parsing_patch, _FakePraisonAI.last_instance.args)
    legacy = PraisonAI.__new__(PraisonAI)
    legacy.args = args
    cli_config = legacy._extract_cli_config_for_yaml()
    generator = AgentsGenerator.__new__(AgentsGenerator)
    generator.logger = logging.getLogger(__name__)
    config = {section: {"reviewer": {}}}
    generator._merge_cli_config(config, cli_config)
    adapter = PraisonAIAdapter.__new__(PraisonAIAdapter)
    approval = adapter._resolve_agent_approval(config[section]["reviewer"], config)

    def unexpected_prompt(request):
        """A matched declarative rule must decide without an interactive fallback."""
        pytest.fail("resolved rule was lost before tool approval")

    monkeypatch.setattr(approval.backend, "_prompt_user", unexpected_prompt)
    decision = asyncio.run(approval.backend.request_approval(
        ApprovalRequest(tool_name="audit_probe", arguments={}, risk_level="low")
    ))
    assert decision.approved is (action == "allow")
    assert decision.approver == "permission_rule"
    assert approval.permissions == rules
