"""The task registry: names come from each task package's TASK literal, read
without importing the package; the launcher routes through it."""
import pytest

from praisonai_train.train import tasks
from praisonai_train.train.llm.launch import trainer_invocation


def test_shipped_tasks_are_discovered_with_their_trainers():
    names = {s.name: s for s in tasks.tasks()}
    assert names["embedding"].trainer == "praisonai_train.train.embedding.trainer"
    assert names["reranker"].trainer == "praisonai_train.train.reranker.trainer"
    assert not names["embedding"].needs_unsloth
    assert tasks.spec_for("Cross_Encoder").name == "reranker"
    assert tasks.spec_for("") is None and tasks.spec_for("sft") is None


def test_every_declared_trainer_is_importable_and_follows_the_protocol():
    import importlib
    for spec in tasks.tasks():
        mod = importlib.import_module(spec.trainer)
        assert callable(mod.main)
        cls = next(v for v in vars(mod).values()
                   if isinstance(v, type) and v.__module__ == mod.__name__
                   and hasattr(v, "train") and hasattr(v, "load_model"))
        assert {"load_model", "load_dataset", "train"} <= set(dir(cls))


def test_a_new_task_package_is_picked_up_without_importing_it(tmp_path, monkeypatch):
    pkg = tmp_path / "speech"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'raise RuntimeError("must not be imported")\n'
        'TASK = {"names": ("speech", "asr"), "needs_unsloth": True, "extra": "audio"}\n')
    (tmp_path / "notatask").mkdir()
    (tmp_path / "notatask" / "__init__.py").write_text("X = 1\n")
    monkeypatch.setattr(tasks, "_ROOT", tmp_path)
    tasks.registry.cache_clear()
    try:
        spec = tasks.spec_for("ASR")
        assert spec.trainer == "praisonai_train.train.speech.trainer"
        assert spec.extra == "audio" and [s.name for s in tasks.tasks()] == ["speech"]
    finally:
        tasks.registry.cache_clear()


def test_duplicate_task_names_are_refused(tmp_path, monkeypatch):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "__init__.py").write_text('TASK = {"names": ("same",)}\n')
    monkeypatch.setattr(tasks, "_ROOT", tmp_path)
    tasks.registry.cache_clear()
    try:
        with pytest.raises(ValueError, match="declared by both"):
            tasks.registry()
    finally:
        tasks.registry.cache_clear()


def test_launcher_routes_registered_tasks():
    assert trainer_invocation({"task": "rerank", "model_name": "m"}) == [
        "-m", "praisonai_train.train.reranker.trainer", "train"]


def test_cli_reports_config_errors_and_exits_1(tmp_path, capsys):
    class Bad:
        def __init__(self, config_path):
            raise ValueError("Set model_name")
    with pytest.raises(SystemExit) as exc:
        tasks.cli(Bad, "x")(["train", "--config", str(tmp_path / "c.yaml")])
    assert exc.value.code == 1 and "Set model_name" in capsys.readouterr().err


def test_an_unknown_task_is_refused_with_a_suggestion_not_trained_as_an_llm():
    with pytest.raises(ValueError, match="Did you mean 'embedding'") as err:
        trainer_invocation({"task": "embeding", "model_name": "m"})
    assert "leave task unset" in str(err.value) and "tts" in str(err.value)


@pytest.mark.parametrize("task", [None, "", "llm", "LLM", "text", "vision"])
def test_default_task_values_still_reach_the_llm_or_vision_trainers(task):
    assert tasks.require(task) is None
    assert trainer_invocation({"task": task, "model_name": "m", "vision": False}) == [
        "-m", "praisonai_train.train.llm.trainer", "train"]
