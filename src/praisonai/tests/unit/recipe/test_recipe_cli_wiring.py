"""Regression tests for TRI-60a: unreachable/divergent ``praisonai recipe`` subcommands and options."""

import importlib
import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands import recipe as commands
from praisonai.cli.features.recipe import RecipeHandler
from praisonai.recipe import history


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setattr(history, "_default_history", history.RunHistory(tmp_path / "runs"))
    return tmp_path


def _invoke(*args):
    return CliRunner().invoke(commands.app, [str(a) for a in args])


# ---------------------------------------------------------------------------
# 1. `praisonai recipe install`
# ---------------------------------------------------------------------------


def test_install_local_bundle_and_directory(_isolated_env):
    init_res = _invoke("init", "demo")
    assert init_res.exit_code == 0, init_res.output
    pack_res = _invoke("pack", "./demo", "--output", "demo.praison")
    assert pack_res.exit_code == 0, pack_res.output

    # Install from packed .praison bundle into default ~/.praison/recipes
    res = _invoke("install", "demo.praison")
    assert res.exit_code == 0, res.output
    installed_bundle = _isolated_env / "home" / ".praison" / "recipes" / "demo" / "agents.yaml"
    assert installed_bundle.is_file()

    # Install from local directory into explicit --output directory
    out_dir = _isolated_env / "installed_recipes"
    res_dir = _invoke("install", "./demo", "--output", str(out_dir), "--json")
    assert res_dir.exit_code == 0, res_dir.output
    payload = json.loads(res_dir.output)
    assert payload["ok"] is True
    assert (out_dir / "demo" / "agents.yaml").is_file()


def test_install_remote_uri_delegates_to_install_template(monkeypatch, tmp_path):
    templates_mod = importlib.import_module("praisonai.templates")
    cached = MagicMock()
    cached.path = tmp_path / "cached_recipe"
    cached.path.mkdir()
    install_mock = Mock(return_value=cached)
    monkeypatch.setattr(templates_mod, "install_template", install_mock)

    res = _invoke("install", "github:org/repo/my-recipe@v1.0.0", "--offline", "--json")
    assert res.exit_code == 0, res.output
    install_mock.assert_called_once_with("github:org/repo/my-recipe@v1.0.0", offline=True)
    payload = json.loads(res.output)
    assert payload["ok"] is True
    assert payload["path"] == str(cached.path)


# ---------------------------------------------------------------------------
# 2. Unreachable `run` flags
# ---------------------------------------------------------------------------


def test_run_exposes_and_forwards_all_handler_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(commands, "_run_recipe_handler", calls.append)

    res = _invoke(
        "run", "demo",
        "--background",
        "--explain",
        "--timeout", "42",
        "--non-interactive",
        "--policy", "policy.yaml",
        "--mode", "prod",
    )
    assert res.exit_code == 0, res.output
    assert calls == [[
        "run", "demo",
        "--background",
        "--explain",
        "--timeout", "42",
        "--non-interactive",
        "--policy", "policy.yaml",
        "--mode", "prod",
    ]]


def test_run_options_reach_recipe_run_and_background(monkeypatch):
    from praisonai import recipe as recipe_api
    from praisonai.recipe import operations

    run_mock = Mock()
    run_mock.return_value.ok = True
    run_mock.return_value.recipe = "demo"
    run_mock.return_value.run_id = "run-1"
    run_mock.return_value.metrics = {"duration_sec": 0.1}
    run_mock.return_value.output = "ok"
    run_mock.return_value.to_dict.return_value = {"ok": True}
    run_mock.return_value.to_exit_code.return_value = 0
    monkeypatch.setattr(recipe_api, "run", run_mock)

    res = _invoke(
        "run", "demo",
        "--explain",
        "--timeout", "42",
        "--non-interactive",
        "--policy", "policy.yaml",
        "--mode", "prod",
        "--json",
    )
    assert res.exit_code == 0, res.output
    opts = run_mock.call_args.kwargs["options"]
    assert opts["dry_run"] is True
    assert opts["timeout_sec"] == 42
    assert opts["non_interactive"] is True
    assert opts["policy"] == "policy.yaml"
    assert opts["mode"] == "prod"

    bg_task = MagicMock(task_id="task-1", recipe_name="demo", session_id="s1")
    bg_mock = Mock(return_value=bg_task)
    monkeypatch.setattr(operations, "run_background", bg_mock)

    res_bg = _invoke("run", "demo", "--background", "--timeout", "99", "--json")
    assert res_bg.exit_code == 0, res_bg.output
    bg_mock.assert_called_once()
    assert bg_mock.call_args.kwargs["timeout_sec"] == 99


# ---------------------------------------------------------------------------
# 3. Unreachable `init` and `info` flags
# ---------------------------------------------------------------------------


def test_init_supports_template_flag(_isolated_env):
    assert _invoke("init", "base-recipe").exit_code == 0
    (_isolated_env / "base-recipe" / "extra.txt").write_text("from-template", encoding="utf-8")

    res_long = _invoke("init", "child-long", "--template", "./base-recipe")
    assert res_long.exit_code == 0, res_long.output
    assert (_isolated_env / "child-long" / "agents.yaml").is_file()
    assert (_isolated_env / "child-long" / "extra.txt").read_text(encoding="utf-8") == "from-template"

    res_short = _invoke("init", "child-short", "-t", "./base-recipe")
    assert res_short.exit_code == 0, res_short.output
    assert (_isolated_env / "child-short" / "extra.txt").read_text(encoding="utf-8") == "from-template"


def test_info_supports_offline_flag(_isolated_env, monkeypatch):
    assert _invoke("init", "demo").exit_code == 0

    res = _invoke("info", "./demo", "--offline")
    assert res.exit_code == 0, res.output
    assert "demo" in res.output

    calls = []
    monkeypatch.setattr(commands, "_run_recipe_handler", calls.append)
    res_json = _invoke("info", "./demo", "--offline", "--json")
    assert res_json.exit_code == 0, res_json.output
    assert calls == [["info", "./demo", "--json", "--offline"]]


# ---------------------------------------------------------------------------
# 4. Divergent/unreachable `serve`, `runs`, `judge`, `optimize`, `apply`
# ---------------------------------------------------------------------------


def test_serve_exposes_all_config_options(monkeypatch):
    serve_mod = importlib.import_module("praisonai.recipe.serve")
    recipe_mod = importlib.import_module("praisonai.recipe")
    serve_mock = Mock()
    preload_mock = Mock(return_value=[])
    monkeypatch.setattr(serve_mod, "serve", serve_mock)
    monkeypatch.setattr(recipe_mod, "list_recipes", preload_mock)

    res = _invoke(
        "serve",
        "--auth", "api-key",
        "--api-key", "secret-key",
        "--preload",
        "--recipes", "alpha,beta",
        "--rate-limit", "50",
        "--max-request-size", "2048",
        "--trace-exporter", "otlp",
        "--enable-metrics",
        "--enable-admin",
    )
    assert res.exit_code == 0, res.output
    serve_mock.assert_called_once()
    cfg = serve_mock.call_args.kwargs["config"]
    assert cfg["auth"] == "api-key"
    assert cfg["api_key"] == "secret-key"
    assert cfg["preload"] is True
    assert cfg["recipes"] == ["alpha", "beta"]
    assert cfg["rate_limit"] == 50
    assert cfg["max_request_size"] == 2048
    assert cfg["trace_exporter"] == "otlp"
    assert cfg["enable_metrics"] is True
    assert cfg["enable_admin"] is True
    preload_mock.assert_called_once()


def test_runs_supports_list_action_recipe_option_and_forwards_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(commands, "_run_recipe_handler", calls.append)

    res_stats = _invoke("runs", "stats", "--limit", "5", "--session", "s1", "--json")
    assert res_stats.exit_code == 0, res_stats.output
    assert calls == [["runs", "stats", "--session", "s1", "--limit", "5", "--json"]]

    res_list = _invoke("runs", "list", "--recipe", "demo", "--status", "failed", "--session", "s1", "--limit", "5", "--json")
    assert res_list.exit_code == 0, res_list.output
    payload = json.loads(res_list.output)
    assert payload == {"runs": [], "count": 0}

    # Handler cmd_runs also honours --status and -s
    hist = MagicMock()
    hist.list_runs.return_value = []
    monkeypatch.setattr(history, "get_history", lambda: hist)
    rc = RecipeHandler().cmd_runs(["list", "--recipe", "demo", "--status", "failed", "-s", "s1", "--limit", "5", "--json"])
    assert rc == 0
    hist.list_runs.assert_called_once_with(recipe="demo", session_id="s1", status="failed", limit=5)


def test_judge_handler_matches_cli_flags(monkeypatch):
    replay = importlib.import_module("praisonai.replay")

    captured_init = {}
    captured_trace = {}

    class _Reader:
        def __init__(self, trace_id):
            pass

        def get_all(self):
            return [{"event": "one"}]

    class _Judge:
        def __init__(self, **kwargs):
            captured_init.update(kwargs)

        def judge_trace(self, events, **kwargs):
            captured_trace.update(kwargs)
            return object()

    monkeypatch.setattr(replay, "ContextTraceReader", _Reader)
    monkeypatch.setattr(replay, "ContextEffectivenessJudge", _Judge)
    monkeypatch.setattr(replay, "format_judge_report", lambda r: "REPORT")

    rc = RecipeHandler().cmd_judge([
        "run-abc",
        "--goal", "ship it",
        "--chunked",
        "--no-auto-chunk",
        "--chunk-size", "4000",
        "--max-chunks", "3",
        "--aggregation", "average",
    ])
    assert rc == 0
    assert captured_init == {
        "mode": "context",
        "chunked": True,
        "auto_chunk": False,
        "chunk_size": 4000,
        "max_chunks": 3,
        "aggregation_strategy": "average",
    }
    assert captured_trace["recipe_goal"] == "ship it"

    assert RecipeHandler().cmd_judge(["run-abc", "--chunk-size", "0"]) == RecipeHandler.EXIT_VALIDATION_ERROR


def test_optimize_handler_matches_cli_flags(monkeypatch, tmp_path):
    recipe_dir = tmp_path / "opt-recipe"
    recipe_dir.mkdir()
    (recipe_dir / "agents.yaml").write_text("framework: praisonai\n", encoding="utf-8")

    opt_mod = importlib.import_module("praisonai.cli.features.recipe_optimizer")
    mock_opt = MagicMock()
    mock_opt.optimize.return_value = MagicMock(overall_score=9.0)
    mock_opt_cls = Mock(return_value=mock_opt)
    monkeypatch.setattr(opt_mod, "RecipeOptimizer", mock_opt_cls)

    rc = RecipeHandler().cmd_optimize([
        str(recipe_dir),
        "speed up",
        "-i", "5",
        "-t", "9.0",
        "-c", "fast and accurate",
        "--input", "hello",
        "-v",
    ])
    assert rc == 0
    assert mock_opt_cls.call_args.kwargs["max_iterations"] == 5
    assert mock_opt_cls.call_args.kwargs["score_threshold"] == 9.0
    assert mock_opt_cls.call_args.kwargs["criteria"] == "fast and accurate"
    mock_opt.optimize.assert_called_once_with(
        recipe_dir,
        input_data="hello",
        optimization_target="speed up",
    )


def test_apply_handler_matches_cli_flags(monkeypatch, tmp_path):
    plan_file = tmp_path / "judge_plan.yaml"
    plan_file.write_text("trace_id: run-1\n", encoding="utf-8")

    replay = importlib.import_module("praisonai.replay")
    fake_plan = MagicMock()
    fake_applier = MagicMock()
    fake_applier.preview.return_value = "preview"
    fake_applier.apply.return_value = {"applied": 1}
    fake_applier.validate.return_value = True

    monkeypatch.setattr(replay.JudgePlan, "load", classmethod(lambda cls, p: fake_plan))
    applier_cls = Mock(return_value=fake_applier)
    monkeypatch.setattr(replay, "PlanApplier", applier_cls)

    rc = RecipeHandler().cmd_apply([
        str(plan_file),
        "--confirm",
        "--no-backup",
        "--fix-ids", "fix_001,fix_002",
    ])
    assert rc == 0
    fake_applier.apply.assert_called_once_with(backup=False, fix_ids=["fix_001", "fix_002"])

    fake_applier.apply.reset_mock()
    rc_dry = RecipeHandler().cmd_apply([str(plan_file), "--dry-run"])
    assert rc_dry == 0
    fake_applier.apply.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Fail-closed `--recipes` allowlist in `recipe/serve.py` & CLI
# ---------------------------------------------------------------------------


def test_serve_enforces_recipes_allowlist_fail_closed(monkeypatch):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient
    import praisonai.recipe as recipe_pkg
    from praisonai.recipe import serve as serve_mod
    from praisonai.recipe.models import RecipeConfig, RecipeInfo, RecipeResult, RecipeStatus, ValidationResult

    alpha_info = RecipeInfo(name="alpha", version="1.0.0", description="a", tags=[], path="/tmp/alpha", source="local")
    beta_info = RecipeInfo(name="beta", version="1.0.0", description="b", tags=[], path="/tmp/beta", source="local")
    alpha_cfg = RecipeConfig(name="alpha", version="1.0.0", description="a")

    list_mock = Mock(return_value=[alpha_info, beta_info])
    describe_mock = Mock(side_effect=lambda name: alpha_cfg if name == "alpha" else RecipeConfig(name=name))
    validate_mock = Mock(side_effect=lambda name: ValidationResult(valid=True, recipe=name, version="1.0.0"))
    run_calls = []

    def _run(name, **kw):
        run_calls.append((name, kw.get("options")))
        return RecipeResult(run_id="r1", recipe=name, version="1.0.0", status=RecipeStatus.SUCCESS, output="ok")

    stream_mock = Mock(return_value=iter([]))

    monkeypatch.setattr(recipe_pkg, "list_recipes", list_mock)
    monkeypatch.setattr(recipe_pkg, "describe", describe_mock)
    monkeypatch.setattr(recipe_pkg, "validate", validate_mock)
    monkeypatch.setattr(recipe_pkg, "run", _run)
    monkeypatch.setattr(recipe_pkg, "run_stream", stream_mock)

    client = TestClient(serve_mod.create_app({"recipes": ["alpha"]}))

    # List is filtered to only allowed recipes
    r_list = client.get("/v1/recipes")
    assert r_list.status_code == 200
    assert [r["name"] for r in r_list.json()["recipes"]] == ["alpha"]

    # Disallowed recipe is rejected with 404 on every endpoint without invoking recipe module
    assert client.get("/v1/recipes/beta").status_code == 404
    assert client.get("/v1/recipes/beta/schema").status_code == 404
    assert client.post("/v1/recipes/validate", json={"recipe": "beta"}).status_code == 404
    assert client.post("/v1/recipes/run", json={"recipe": "beta"}).status_code == 404
    assert client.post("/v1/recipes/stream", json={"recipe": "beta"}).status_code == 404
    describe_mock.assert_not_called()
    validate_mock.assert_not_called()
    assert run_calls == []
    stream_mock.assert_not_called()

    # Allowed recipe works and request-supplied policy option is stripped
    assert client.get("/v1/recipes/alpha").status_code == 200
    assert client.get("/v1/recipes/alpha/schema").status_code == 200
    assert client.post("/v1/recipes/validate", json={"recipe": "alpha"}).status_code == 200
    r_run = client.post(
        "/v1/recipes/run",
        json={"recipe": "alpha", "options": {"policy": "/etc/passwd", "x": 1}},
    )
    assert r_run.status_code == 200
    assert run_calls == [("alpha", {"x": 1})]

    # Empty explicit allowlist denies all recipes (fail-closed)
    empty_client = TestClient(serve_mod.create_app({"recipes": []}))
    assert empty_client.get("/v1/recipes").json()["recipes"] == []
    assert empty_client.get("/v1/recipes/alpha").status_code == 404

    # Invalid allowlist config fails closed at app creation
    with pytest.raises(ValueError, match="allowlist"):
        serve_mod.create_app({"recipes": 123})


def test_serve_cli_rejects_empty_recipes_flag(monkeypatch):
    serve_mod = importlib.import_module("praisonai.recipe.serve")
    serve_mock = Mock()
    monkeypatch.setattr(serve_mod, "serve", serve_mock)

    res = _invoke("serve", "--recipes", ",")
    assert res.exit_code != 0
    serve_mock.assert_not_called()

    rc = RecipeHandler().cmd_serve(["--recipes", ","])
    assert rc == RecipeHandler.EXIT_VALIDATION_ERROR
    serve_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 6. Fail-closed `--policy` and `--mode` in `recipe/core.py`
# ---------------------------------------------------------------------------


def test_policy_unreadable_and_invalid_fail_closed(_isolated_env, monkeypatch):
    from praisonai import recipe as recipe_api
    from praisonai.recipe import operations
    from praisonai.recipe.models import RecipeStatus

    assert _invoke("init", "demo").exit_code == 0

    # Missing policy file fails closed on recipe.run (even with dry_run=True)
    res = recipe_api.run("./demo", options={"policy": str(_isolated_env / "missing.yaml"), "dry_run": True})
    assert res.status == RecipeStatus.POLICY_DENIED
    assert res.to_exit_code() == RecipeHandler.EXIT_POLICY_DENIED

    # Missing policy file fails closed on recipe.run_stream
    events = list(recipe_api.run_stream("./demo", options={"policy": str(_isolated_env / "missing.yaml")}))
    assert events[-1].event_type == "error"
    assert events[-1].data["code"] == "policy_denied"

    # Malformed / non-mapping YAML policy fails closed
    bad_policy = _isolated_env / "bad_policy.yaml"
    bad_policy.write_text("- not-a-mapping\n", encoding="utf-8")
    res_bad = recipe_api.run("./demo", options={"policy": str(bad_policy), "dry_run": True})
    assert res_bad.status == RecipeStatus.POLICY_DENIED

    # Background CLI fails closed on missing policy without submitting task
    bg_mock = Mock()
    monkeypatch.setattr(operations, "run_background", bg_mock)
    cli_bg = _invoke("run", "./demo", "--background", "--policy", str(_isolated_env / "missing.yaml"))
    assert cli_bg.exit_code == RecipeHandler.EXIT_POLICY_DENIED
    bg_mock.assert_not_called()

    # Unsupported mode fails closed
    res_mode = recipe_api.run("./demo", options={"mode": "bogus", "dry_run": True})
    assert res_mode.status == RecipeStatus.POLICY_DENIED


def test_policy_denies_tools_even_with_allow_dangerous_tools(_isolated_env):
    from praisonai import recipe as recipe_api
    from praisonai.recipe.models import RecipeStatus

    assert _invoke("init", "demo").exit_code == 0
    # init creates an agents.yaml that uses read_file and write_file
    deny_policy = _isolated_env / "deny_read.yaml"
    deny_policy.write_text(
        "name: no-read\ntools:\n  deny:\n    - read_file\n",
        encoding="utf-8",
    )

    res = recipe_api.run(
        "./demo",
        options={"policy": str(deny_policy), "allow_dangerous_tools": True, "dry_run": True},
    )
    assert res.status == RecipeStatus.POLICY_DENIED
    assert "read_file" in (res.error or "")

    # Strict mode policy blocks tools not in allowlist
    strict_policy = _isolated_env / "strict.yaml"
    strict_policy.write_text(
        "name: strict-dev\ntools:\n  allow:\n    - web_search\nmodes:\n  dev:\n    strict_tool_enforcement: true\n",
        encoding="utf-8",
    )
    res_strict = recipe_api.run(
        "./demo",
        options={"policy": str(strict_policy), "dry_run": True},
    )
    assert res_strict.status == RecipeStatus.POLICY_DENIED
    assert "allowlist" in (res_strict.error or "")


# ---------------------------------------------------------------------------
# 7. Control flags: `--background --explain`, `--timeout`, `--non-interactive`
# ---------------------------------------------------------------------------


def test_background_with_explain_or_dry_run_rejected_without_execution(monkeypatch):
    from praisonai import recipe as recipe_api
    from praisonai.recipe import operations

    bg_mock = Mock()
    run_mock = Mock()
    monkeypatch.setattr(operations, "run_background", bg_mock)
    monkeypatch.setattr(recipe_api, "run", run_mock)

    for flag in ("--explain", "--dry-run"):
        res = _invoke("run", "demo", "--background", flag, "--json")
        assert res.exit_code == RecipeHandler.EXIT_VALIDATION_ERROR
        payload = json.loads(res.output)
        assert payload["ok"] is False
        assert "--background" in payload["error"]

    bg_mock.assert_not_called()
    run_mock.assert_not_called()


def test_foreground_timeout_and_non_interactive_enforced(_isolated_env, monkeypatch):
    import threading
    from praisonai import recipe as recipe_api
    from praisonai.recipe import core as recipe_core
    from praisonai.recipe.models import RecipeStatus
    from praisonaiagents.permissions import PermissionMode

    recipe_dir = _isolated_env / "simple"
    recipe_dir.mkdir()
    (recipe_dir / "agents.yaml").write_text(
        "name: simple\nrole: Helper\ngoal: Help\n",
        encoding="utf-8",
    )

    # Foreground timeout triggers RecipeStatus.TIMEOUT (use Event.wait so conftest's time.sleep patch doesn't bypass it)
    release = threading.Event()

    def _slow_execute(*args, **kwargs):
        release.wait(timeout=2.0)
        return "too late"

    monkeypatch.setattr(recipe_core, "_execute_recipe", _slow_execute)
    try:
        res_timeout = recipe_api.run(str(recipe_dir), input="hi", options={"timeout_sec": 0.05})
        assert res_timeout.status == RecipeStatus.TIMEOUT
        assert res_timeout.to_exit_code() == RecipeHandler.EXIT_TIMEOUT

        stream_events = list(recipe_api.run_stream(str(recipe_dir), input="hi", options={"timeout_sec": 0.05}))
        assert stream_events[-1].event_type == "error"
        assert stream_events[-1].data["code"] == "timeout"
    finally:
        release.set()

    # Invalid timeout rejected in CLI handler
    assert RecipeHandler().cmd_run([str(recipe_dir), "--timeout", "0"]) == RecipeHandler.EXIT_VALIDATION_ERROR

    # non_interactive sets PermissionMode.DONT_ASK on executed agent
    captured_modes = []

    class _FakeAgent:
        def __init__(self, **kwargs):
            self._permission_mode = None

        def chat(self, prompt):
            captured_modes.append(self._permission_mode)
            return "done"

    import praisonaiagents
    monkeypatch.setattr(praisonaiagents, "Agent", _FakeAgent)
    recipe_core._execute_simple_agent(
        {"name": "simple", "role": "Helper", "goal": "Help"},
        {"input": "hello"},
        tool_registry=None,
        options={"non_interactive": True},
    )
    assert captured_modes == [PermissionMode.DONT_ASK]


# ---------------------------------------------------------------------------
# 8. Self-copy guard & remote cache ref-name collision
# ---------------------------------------------------------------------------


def test_self_copy_into_source_subdirectory_rejected(_isolated_env):
    assert _invoke("init", "base").exit_code == 0

    # init --template ./base --output ./base would write into ./base/child
    res_init = _invoke("init", "child", "--template", "./base", "--output", "./base")
    assert res_init.exit_code == RecipeHandler.EXIT_VALIDATION_ERROR
    assert not (_isolated_env / "base" / "child").exists()

    # install ./base --output ./base would write into ./base/base
    res_install = _invoke("install", "./base", "--output", "./base")
    assert res_install.exit_code == RecipeHandler.EXIT_VALIDATION_ERROR
    assert not (_isolated_env / "base" / "base").exists()


def test_install_remote_uses_template_metadata_name_not_cache_ref(monkeypatch, _isolated_env):
    templates_mod = importlib.import_module("praisonai.templates")

    cache_a = _isolated_env / "cache" / "github" / "org" / "repo" / "alpha-recipe" / "main"
    cache_a.mkdir(parents=True)
    (cache_a / "TEMPLATE.yaml").write_text("name: alpha-recipe\nversion: '1.0.0'\n", encoding="utf-8")

    cache_b = _isolated_env / "cache" / "github" / "org" / "repo" / "beta-recipe" / "main"
    cache_b.mkdir(parents=True)
    (cache_b / "agents.yaml").write_text("metadata:\n  name: beta-recipe\nframework: praisonai\n", encoding="utf-8")

    mapping = {
        "github:org/repo/alpha-recipe@main": MagicMock(path=cache_a, config={}),
        "github:org/repo/beta-recipe@main": MagicMock(path=cache_b, config={}),
    }
    monkeypatch.setattr(templates_mod, "install_template", lambda src, offline=False: mapping[src])

    out_dir = _isolated_env / "installed"
    res_a = _invoke("install", "github:org/repo/alpha-recipe@main", "--output", str(out_dir), "--json")
    res_b = _invoke("install", "github:org/repo/beta-recipe@main", "--output", str(out_dir), "--json")
    assert res_a.exit_code == 0, res_a.output
    assert res_b.exit_code == 0, res_b.output

    payload_a = json.loads(res_a.output)
    payload_b = json.loads(res_b.output)
    assert payload_a["recipe"] == "alpha-recipe"
    assert payload_b["recipe"] == "beta-recipe"
    assert (out_dir / "alpha-recipe" / "TEMPLATE.yaml").is_file()
    assert (out_dir / "beta-recipe" / "agents.yaml").is_file()
    assert not (out_dir / "main").exists()


# ---------------------------------------------------------------------------
# 9. `--fix-ids ','`, `cmd_apply` failure exit code, and `runs stats --recipe`
# ---------------------------------------------------------------------------


def test_apply_rejects_empty_fix_ids_and_returns_nonzero_on_failure(monkeypatch, tmp_path):
    plan_file = tmp_path / "judge_plan.yaml"
    plan_file.write_text("trace_id: run-1\n", encoding="utf-8")

    replay = importlib.import_module("praisonai.replay")
    fake_plan = MagicMock()
    fake_applier = MagicMock()
    fake_applier.preview.return_value = "preview"
    fake_applier.apply.return_value = {"applied": [], "failed": []}
    fake_applier.validate.return_value = True

    monkeypatch.setattr(replay.JudgePlan, "load", classmethod(lambda cls, p: fake_plan))
    monkeypatch.setattr(replay, "PlanApplier", Mock(return_value=fake_applier))

    # Empty parsed --fix-ids (',' or '') must fail validation and never call apply()
    for bad in (",", " , ", ""):
        rc = RecipeHandler().cmd_apply([str(plan_file), "--confirm", "--fix-ids", bad])
        assert rc == RecipeHandler.EXIT_VALIDATION_ERROR
        res_cli = _invoke("apply", str(plan_file), "--confirm", "--fix-ids", bad)
        assert res_cli.exit_code == RecipeHandler.EXIT_VALIDATION_ERROR
    fake_applier.apply.assert_not_called()

    # Non-empty failed list returns non-zero
    fake_applier.apply.return_value = {"applied": [], "failed": ["fix_001"]}
    fake_applier.validate.return_value = True
    assert RecipeHandler().cmd_apply([str(plan_file), "--confirm"]) == RecipeHandler.EXIT_RUNTIME_ERROR

    # Failed YAML validation returns non-zero
    fake_applier.apply.return_value = {"applied": ["fix_001"], "failed": []}
    fake_applier.validate.return_value = False
    assert RecipeHandler().cmd_apply([str(plan_file), "--confirm"]) == RecipeHandler.EXIT_RUNTIME_ERROR


def test_plan_applier_empty_fix_ids_list_applies_zero_fixes(tmp_path):
    from praisonai.replay.applier import PlanApplier
    from praisonai.replay.plan import ActionableFix, JudgePlan

    yaml_file = tmp_path / "agents.yaml"
    yaml_file.write_text("goal: original\n", encoding="utf-8")
    plan = JudgePlan(
        trace_id="run-1",
        yaml_file=str(yaml_file),
        goal="test",
        overall_score=5.0,
        fixes=[
            ActionableFix(
                fix_id="fix_001",
                agent_name="a",
                fix_type="add_goal",
                target_path="goal",
                current_value="original",
                suggested_value="mutated",
                reasoning="test",
                confidence=0.9,
                priority="high",
            )
        ],
    )
    res = PlanApplier(plan).apply(backup=False, fix_ids=[])
    assert res["applied"] == []
    assert "original" in yaml_file.read_text(encoding="utf-8")


def test_runs_stats_filters_by_recipe(_isolated_env):
    from praisonai.recipe.models import RecipeResult, RecipeStatus

    hist = history.get_history()
    hist.store(RecipeResult(run_id="run-a1", recipe="alpha", version="1.0.0", status=RecipeStatus.SUCCESS))
    hist.store(RecipeResult(run_id="run-a2", recipe="alpha", version="1.0.0", status=RecipeStatus.SUCCESS))
    hist.store(RecipeResult(run_id="run-b1", recipe="beta", version="1.0.0", status=RecipeStatus.FAILED))

    res_all = _invoke("runs", "stats", "--json")
    assert res_all.exit_code == 0, res_all.output
    assert json.loads(res_all.output)["total_runs"] == 3

    res_alpha = _invoke("runs", "stats", "--recipe", "alpha", "--json")
    assert res_alpha.exit_code == 0, res_alpha.output
    data = json.loads(res_alpha.output)
    assert data["total_runs"] == 2
    assert data["recipe"] == "alpha"

