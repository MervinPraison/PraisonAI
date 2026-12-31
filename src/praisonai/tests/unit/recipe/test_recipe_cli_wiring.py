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
