"""Unit tests for deep-merged config resolution across global + project files.

Covers the fix for first-file-wins: a project config must selectively override
the user-global config instead of shadowing it entirely.
"""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from praisonaiagents.config import loader


@pytest.fixture(autouse=True)
def _clear_cache():
    loader.clear_config_cache()
    yield
    loader.clear_config_cache()


def _write_yaml(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_deep_merge_recurses_dicts_and_replaces_scalars():
    base = {"defaults": {"model": "global", "memory": {"backend": "sqlite"}}}
    override = {"defaults": {"model": "project", "memory": {"provider": "x"}}}
    merged = loader._deep_merge(base, override)
    assert merged == {
        "defaults": {
            "model": "project",
            "memory": {"backend": "sqlite", "provider": "x"},
        }
    }
    # Inputs untouched.
    assert base["defaults"]["model"] == "global"


def test_deep_merge_lists_replace():
    base = {"plugins": {"enabled": ["a", "b"]}}
    override = {"plugins": {"enabled": ["c"]}}
    assert loader._deep_merge(base, override) == {"plugins": {"enabled": ["c"]}}


def test_deep_merge_of_mappings_that_contain_themselves():
    base = yaml.safe_load("m: &x {self: *x, a: 1, b: 1}")
    override = yaml.safe_load("m: &x {self: *x, b: 2, c: 2}")
    node = loader._deep_merge(base, override)["m"]
    assert node["self"] is node
    assert {k: v for k, v in node.items() if k != "self"} == {"a": 1, "b": 2, "c": 2}
    assert base["m"]["self"] is base["m"] and "c" not in base["m"]
    # A mapping that contains itself also merges with a plain one.
    node = loader._deep_merge(base, {"m": {"self": {"b": 3}}})["m"]
    assert (node["b"], node["self"]["b"], node["self"]["self"]["b"]) == (1, 3, 1)


def test_deep_merge_visits_each_pair_of_shared_mappings_once():
    text = "\n".join(["l0: &l0 {%s: 1}"] + [f"l{i}: &l{i} {{x: *l{i - 1}, y: *l{i - 1}}}" for i in range(1, 60)])
    node = loader._deep_merge(yaml.safe_load(text % "a"), yaml.safe_load(text % "b"))["l59"]
    for _ in range(59):
        node = node["y"]
    assert node == {"a": 1, "b": 1}


def test_user_and_project_config_that_contain_themselves(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    _write_yaml(home / "config.yaml", "defaults:\n  memory: &m {again: *m, backend: sqlite, user_id: a}\n")
    _write_yaml(project / ".praisonai" / "config.yaml", "defaults:\n  memory: &m {again: *m, user_id: b}\n")
    _run_with_dirs(tmp_path, monkeypatch, home, project)

    memory = loader.get_default("memory")
    node = memory["again"]["again"]
    assert node["again"] is node
    assert all((n["backend"], n["user_id"]) == ("sqlite", "b") for n in (memory, memory["again"], node))


def _run_with_dirs(tmp_path, monkeypatch, home_dir, cwd_dir):
    monkeypatch.setenv("PRAISONAI_HOME", str(home_dir))
    monkeypatch.chdir(cwd_dir)
    loader.clear_config_cache()
    from praisonaiagents import paths
    paths._clear_cache()


def test_global_only(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / "config.yaml", "defaults:\n  model: global-model\n")
    project = tmp_path / "project"
    project.mkdir()
    _run_with_dirs(tmp_path, monkeypatch, home, project)

    raw = loader._load_config()
    assert raw["defaults"]["model"] == "global-model"


def test_project_only(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    _write_yaml(project / ".praisonai" / "config.yaml", "defaults:\n  model: proj-model\n")
    _run_with_dirs(tmp_path, monkeypatch, home, project)

    raw = loader._load_config()
    assert raw["defaults"]["model"] == "proj-model"


def test_both_present_project_overrides_with_global_fallthrough(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(
        home / "config.yaml",
        "defaults:\n  model: global-model\n  base_url: https://global\n",
    )
    project = tmp_path / "project"
    _write_yaml(
        project / ".praisonai" / "config.yaml",
        "defaults:\n  model: project-model\n",
    )
    _run_with_dirs(tmp_path, monkeypatch, home, project)

    raw = loader._load_config()
    # Project overrides model; global base_url falls through.
    assert raw["defaults"]["model"] == "project-model"
    assert raw["defaults"]["base_url"] == "https://global"


def test_ancestor_directory_discovery_nearest_wins(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "workspace"
    _write_yaml(
        root / ".praisonai" / "config.yaml",
        "defaults:\n  model: root-model\n  memory: true\n",
    )
    nested = root / "sub" / "deep"
    _write_yaml(
        nested / ".praisonai" / "config.yaml",
        "defaults:\n  model: nested-model\n",
    )
    _run_with_dirs(tmp_path, monkeypatch, home, nested)

    raw = loader._load_config()
    # Nearest (nested) wins for model; an ancestor-only key falls through.
    # (base_url is a trust key, honoured from the user config only.)
    assert raw["defaults"]["model"] == "nested-model"
    assert raw["defaults"]["memory"] is True


def test_write_target_prefers_highest_precedence_file(tmp_path, monkeypatch):
    # Global config exists AND a nearer ancestor config exists. The CLI must
    # write to the ancestor (which wins the merge), not the global — otherwise
    # the ancestor overrides the write on reload and the CLI has no effect.
    home = tmp_path / "home"
    _write_yaml(home / "config.yaml", "plugins:\n  enabled: []\n")
    root = tmp_path / "workspace"
    ancestor_cfg = root / ".praisonai" / "config.yaml"
    _write_yaml(ancestor_cfg, "plugins:\n  enabled: []\n")
    nested = root / "sub" / "deep"
    nested.mkdir(parents=True)
    _run_with_dirs(tmp_path, monkeypatch, home, nested)

    target = loader._config_write_target()
    assert target == ancestor_cfg


def test_set_plugin_enabled_writes_ancestor_and_takes_effect(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / "config.yaml", "plugins:\n  enabled: []\n")
    root = tmp_path / "workspace"
    ancestor_cfg = root / ".praisonai" / "config.yaml"
    _write_yaml(ancestor_cfg, "plugins:\n  enabled: []\n")
    nested = root / "sub" / "deep"
    nested.mkdir(parents=True)
    _run_with_dirs(tmp_path, monkeypatch, home, nested)

    written = loader.set_plugin_enabled("pii_guardrail", True)
    assert written == ancestor_cfg
    # The runtime (merged) view reflects the change, not overridden by global.
    loader.clear_config_cache()
    assert loader.get_enabled_plugins() == ["pii_guardrail"]


def test_single_file_fast_path_matches_direct_parse(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    cfg = project / ".praisonai" / "config.yaml"
    _write_yaml(cfg, "defaults:\n  model: only-model\n")
    _run_with_dirs(tmp_path, monkeypatch, home, project)

    files = loader._discover_config_files()
    assert files == [cfg]
    assert loader._load_config() == loader._parse_config_file(cfg)
