"""Five gaps at the package boundary, each invisible from inside the package.

None of these could fail a test that only imported praisonai_train and ran it:
they are about what the wheel declares, what the integrated CLI can reach, what
CI collects, and what the tool does to the directory you run it from.
"""

import inspect
import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT.parents[1]


# --------------------------------------------------------------------------- #
# 1. The invocation directory's config.yaml
# --------------------------------------------------------------------------- #
def test_the_invocation_directory_config_is_never_touched(tmp_path, monkeypatch):
    """The resolved config used to be written to ./config.yaml (with a .bak),
    rewriting a file in whatever directory the user stood in. It now goes to
    the run's output folder and the trainer is pointed at it."""
    from praisonai_train.cli.commands.train import _materialize_config

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("PRECIOUS: hand written\n")

    path = _materialize_config({"model_name": "m", "dataset": "d.jsonl",
                                "output_dir": "runs/a"})

    assert (tmp_path / "config.yaml").read_text() == "PRECIOUS: hand written\n"
    assert not (tmp_path / "config.yaml.bak").exists()
    assert path.resolve().parent == (tmp_path / "runs" / "a").resolve()
    written = yaml.safe_load(path.read_text())
    assert written["dataset"] == [{"name": "d.jsonl"}]


def test_a_first_run_writes_nothing_into_the_invocation_directory(tmp_path, monkeypatch):
    from praisonai_train.cli.commands.train import _materialize_config

    monkeypatch.chdir(tmp_path)
    path = _materialize_config({"model_name": "m"})
    assert not (tmp_path / "config.yaml").exists()
    assert yaml.safe_load(path.read_text()) == {"model_name": "m"}


def test_a_tilde_output_dir_is_the_home_folder_not_a_literal_tilde(tmp_path, monkeypatch):
    # transformers' TrainingArguments expands ~ for the real run folder, so the
    # config must land there too, not in ./~/runs/a.
    from praisonai_train.cli.commands.train import _materialize_config
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = _materialize_config({"model_name": "m", "output_dir": "~/runs/a"})
    assert path.parent.resolve() == (tmp_path / "home" / "runs" / "a").resolve()
    assert not (tmp_path / "~").exists()


def test_launch_points_the_trainer_at_the_written_config(monkeypatch, tmp_path):
    from praisonai_train.train.llm import launch as launch_mod

    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: None)
    calls = []
    monkeypatch.setattr(launch_mod, "_stream", lambda cmd, env: calls.append(cmd))
    cfg = tmp_path / "run.yaml"
    launch_mod.launch({"task": "embedding", "model_name": "m", "use_unsloth": False},
                      config_path=cfg)
    assert calls[0][-2:] == ["--config", str(cfg)]


# --------------------------------------------------------------------------- #
# 2. The integrated CLI must reach every command
# --------------------------------------------------------------------------- #
def test_importing_the_train_module_alone_registers_every_command():
    """`praisonai train` exposed 6 of 15 commands and no `remote` group.

    The integrated CLI (praisonai_code/cli/app.py:429) imports
    `praisonai_train.cli.commands.train` and takes its `app`. Every other
    command registers as a side effect of importing `praisonai_train.cli.app`,
    which that path never touches -- so nine commands and a whole group were
    invisible from `praisonai`.
    """
    import importlib
    import sys

    for mod in [m for m in sys.modules if m.startswith("praisonai_train.cli")]:
        del sys.modules[mod]
    app = importlib.import_module("praisonai_train.cli.commands.train").app

    # `serve` is a group (serve [run] | serve lora load/unload), the rest are commands.
    names = {c.name or c.callback.__name__ for c in app.registered_commands}
    names |= {g.name for g in app.registered_groups}
    for expected in ("llm", "models", "checkpoints", "infer", "serve",
                     "benchmark", "generate", "dedup", "validate"):
        assert expected in names, f"`praisonai train {expected}` is unreachable"
    assert "remote" in {g.name for g in app.registered_groups}


def test_one_broken_command_module_does_not_hide_the_others():
    # A missing optional dependency in one command must not take the rest down.
    src = inspect.getsource(
        __import__("praisonai_train.cli.commands.train", fromlist=["x"])
        ._register_sibling_commands)
    assert "except Exception" in src


# --------------------------------------------------------------------------- #
# 3. CI must actually collect the tests
# --------------------------------------------------------------------------- #
WORKFLOW = REPO / ".github" / "workflows" / "test-core.yml"


@pytest.mark.skipif(not WORKFLOW.exists(), reason="workflow not in this checkout")
def test_ci_collects_every_test_directory():
    """tests/unit/data/ -- 96 tests -- was collected by no workflow at all."""
    # Comments stripped first. The comment explaining this very fix sits
    # inside the shard block and contains "tests/unit/data/", so an assertion
    # over the raw text matches the explanation rather than the test paths
    # and passes however the workflow is configured. Third time this exact
    # shape has come up, so it is spelled out.
    body = "\n".join(l for l in WORKFLOW.read_text().splitlines()
                     if not l.lstrip().startswith("#"))
    assert "\n        suite train " in body, "CI no longer runs the train suite"
    shard = body[body.index("\n        train() {"):]
    shard = shard[:shard.index("\n        }")]
    for directory in sorted(p.name for p in (ROOT / "tests" / "unit").iterdir()
                            if p.is_dir() and not p.name.startswith("_")):
        assert f"tests/unit/{directory}/" in shard, (
            f"tests/unit/{directory}/ is never collected by CI")


# --------------------------------------------------------------------------- #
# 4. The suite must run on the floor the package declares
# --------------------------------------------------------------------------- #
def test_tests_do_not_require_a_newer_python_than_pyproject_allows():
    """`requires-python = ">=3.10"` while two tests needed 3.11.

    CI pins 3.11, so this was invisible: a 3.10 user got collection errors from
    a package that claims to support them.
    """
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    floor = data["project"]["requires-python"]
    assert "3.10" in floor, f"floor moved to {floor}; update this test deliberately"

    only_311 = {"tomllib": "3.11", "sys.stdlib_module_names": "3.10"}
    for path in (ROOT / "tests").rglob("*.py"):
        text = path.read_text()
        for symbol in only_311:
            if symbol in text:
                assert re.search(r"ModuleNotFoundError|getattr\(sys,", text), (
                    f"{path.name} uses {symbol} with no fallback for the "
                    f"declared floor")


# --------------------------------------------------------------------------- #
# 5. Everything the llm path imports must be declared
# --------------------------------------------------------------------------- #
def test_the_llm_extra_pulls_no_other_praisonai_package():
    """`praisonai-train llm` starts its own trainer (train/llm/launch.py).

    It used to reach the trainer through praisonai-code's legacy dispatcher,
    whose parse_args() imports the wrapper, so the extra had to declare both
    `praisonai-code` and `praisonai` -- a Tier 2 -> Tier 3 edge and a cycle
    (`praisonai` requires `praisonai-train`). Neither is needed now.
    """
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = data["project"]["optional-dependencies"]
    names = {re.split(r"[<>=!\[ ]", spec)[0].strip() for spec in extras["cuda"]}
    assert not {n for n in names if n.startswith("praisonai")}, names
    # [llm] is the old name for [cuda] and must keep installing the same stack.
    assert extras["llm"] == ["praisonai-train[cuda]"]


def test_classification_extra_supports_sentencepiece_tokenizers():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    classification = data["project"]["optional-dependencies"]["classification"]
    requirements = {req.name: req for req in map(Requirement, classification)}
    assert "sentencepiece" in requirements["transformers"].extras
