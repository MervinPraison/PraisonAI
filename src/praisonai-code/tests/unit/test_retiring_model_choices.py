"""No default, router choice or generated file may land on a retiring OpenAI model."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from praisonai_code.cli.features import capabilities as cap_mod
from praisonai_code.cli.features.router import RouterHandler

RETIRING = {"gpt-4o", "gpt-4o-mini"}
PROMPTS = {
    "simple": "What is 2+2?",
    "medium": "Write a short story about a lighthouse keeper and the boat that comes back "
              "every winter with letters from a far away town",
    "complex": "Analyze and research the comprehensive impact of AI on healthcare",
}


@pytest.fixture
def vision_calls(monkeypatch):
    litellm = pytest.importorskip("litellm")
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content="a cat")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(litellm, "completion", completion)
    return calls


def test_vision_default_request_and_explicit_model_unchanged(vision_calls):
    from praisonai_code.cli.features.image import ImageHandler

    handler = ImageHandler()
    url = "https://example.com/a.png"
    assert handler.execute("Describe", url) == "a cat"
    assert handler.execute("Describe", f"{url},{url}") == "a cat"
    assert handler.execute("Describe", url, llm="gpt-4o") == "a cat"

    assert [c["model"] for c in vision_calls] == [
        "openai/gpt-6-luna", "openai/gpt-6-luna", "gpt-4o",
    ]
    # gpt-6-luna refuses sampling parameters and max_tokens at its default effort.
    assert all(set(c) == {"model", "messages"} for c in vision_calls)


@pytest.mark.parametrize("complexity", PROMPTS)
@pytest.mark.parametrize("provider", [None, "openai"])
@pytest.mark.parametrize("merged", [False, True])
def test_router_never_picks_a_retiring_model_by_itself(complexity, provider, merged):
    router = RouterHandler()
    if merged:
        router.load_models_from_config({}, merge_with_defaults=True)
    assert router.analyze_complexity(PROMPTS[complexity]) == complexity
    selected = router.select_model(PROMPTS[complexity], provider)
    assert selected not in RETIRING
    if provider == "openai":
        assert selected.startswith("gpt-6")


def test_router_fallbacks_are_current():
    router = RouterHandler()
    assert router.execute() == "gpt-6-luna"
    router.load_models_from_config({"hard-only": {"complexity": ["very_complex"]}})
    assert router.select_model(PROMPTS["simple"]) == "gpt-6-luna"


def test_router_still_knows_and_honours_a_configured_old_model():
    router = RouterHandler()
    assert RETIRING <= set(router.get_available_models())
    assert router.get_model_cost("gpt-4o-mini") == 0.00075

    router.load_models_from_config(
        {"gpt-4o": {"provider": "openai", "complexity": ["simple"], "cost_per_1k": 0.00001}},
        merge_with_defaults=True,
    )
    assert router.select_model(PROMPTS["simple"]) == "gpt-4o"


class _Gone(Exception):
    status_code = 410


@pytest.mark.parametrize("args", [["create", "file-1"], ["list"]])
def test_fine_tuning_explains_the_closed_openai_api(monkeypatch, capsys, args):
    def gone(**kwargs):
        raise _Gone("gone")

    monkeypatch.setattr(cap_mod, "_cap", lambda *a: gone)
    assert cap_mod.CapabilitiesHandler.handle_fine_tuning(None, args) == 1
    assert cap_mod.FINE_TUNING_CLOSED_NOTE in capsys.readouterr().out


def test_fine_tuning_still_forwards_to_a_provider_and_keeps_other_errors_plain(monkeypatch, capsys):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(id="ftjob-1", status="queued", model=kwargs["model"])

    monkeypatch.setattr(cap_mod, "_cap", lambda *a: create)
    assert cap_mod.CapabilitiesHandler.handle_fine_tuning(None, ["create", "file-1", "-m", "my-base"]) == 0
    assert seen == {"training_file": "file-1", "model": "my-base", "suffix": None}

    def refuse(**kwargs):
        raise ValueError("file-4100 not found")

    monkeypatch.setattr(cap_mod, "_cap", lambda *a: refuse)
    capsys.readouterr()
    assert cap_mod.CapabilitiesHandler.handle_fine_tuning(None, ["create", "file-4100"]) == 1
    assert cap_mod.FINE_TUNING_CLOSED_NOTE not in capsys.readouterr().out


def test_interactive_fixtures_use_the_current_judge():
    from pathlib import Path

    import praisonai_code
    from praisonai_code.cli.features.csv_test_runner import parse_csv

    folder = Path(praisonai_code.__file__).parent / "data" / "fixtures" / "interactive"
    paths = sorted(folder.glob("*.csv"))
    assert paths
    for path in paths:
        cases = parse_csv(path)
        assert cases and {case.judge_model for case in cases} == {"gpt-6-luna"}


def test_ship_workflow_default_and_override():
    from praisonai_code.ship import onboard

    assert "vars.OPENSHIP_MODEL || 'gpt-6-luna' }}" in onboard.render_workflow_yaml()
    custom = onboard.render_workflow_yaml(model="ollama/qwen3.5:9b")
    assert "vars.OPENSHIP_MODEL || 'ollama/qwen3.5:9b' }}" in custom
    assert "vars.OPENSHIP_MODEL || 'gpt-6-luna'" not in custom


@pytest.mark.parametrize("model, advised", [("gpt-4o-mini", True), ("gpt-6-luna", False)])
def test_ship_check_moves_an_earlier_workflow_off_the_retiring_default(tmp_path, model, advised):
    import subprocess

    from praisonai_code.ship import onboard

    workflow = tmp_path / ".github" / "workflows" / "openship.yml"
    workflow.parent.mkdir(parents=True)
    content = onboard.render_workflow_yaml(model=model)
    workflow.write_text(content, encoding="utf-8")

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}\n", stderr="")

    report = onboard.check_readiness(
        tmp_path, run=run, env={"OPENAI_API_KEY": "sk-test"}, which=lambda _: None, find_spec=lambda _: None,
    )
    advice = "gh variable set OPENSHIP_MODEL --body gpt-6-luna"
    text = onboard.format_readiness(report)
    assert (advice in text) is advised
    assert ("skip if this repository or organization variable names another model" in text) is advised
    assert workflow.read_text(encoding="utf-8") == content

    with patch.object(Path, "read_text", side_effect=PermissionError):
        unreadable = onboard.check_readiness(
            tmp_path, run=run, env={}, which=lambda _: None, find_spec=lambda _: None,
        )
    assert unreadable.has_workflow and not unreadable.workflow_model_retiring


def test_catalogue_prefers_an_active_model_from_a_stale_cache():
    from praisonai_code.llm.catalogue import ModelInfo, _rank_score

    active = ModelInfo(id="gpt-6-luna", provider="openai", max_context=400000, supports_tools=True)
    for old in ("gpt-4", "gpt-4-turbo", "gpt-5.1", "gpt-5.3-codex", "gpt-5.4-nano", "o4-mini"):
        retired = ModelInfo(id=old, provider="openai", max_context=900000, supports_tools=True,
                            supports_reasoning=True, supports_vision=True)
        assert _rank_score(active) > _rank_score(retired), old
