"""Recipe run ids, replay trace names and archive links stay inside their dirs.

``options.trace_name`` becomes the run id, which names the run-history folder
and the replay trace file. An archive extracted without the tarfile data
filter (older CPython) must not contain links.
"""

import io
import logging
import tarfile

import pytest

from praisonai import templates
from praisonai.recipe import core
from praisonai.recipe.history import RunHistory, RunHistoryError
from praisonai.recipe.models import RecipeResult
from praisonai.recipe.registry import RegistryError, _safe_extractall

BAD_IDS = ["../../../../ESCAPED_RUN", "../x", "a/b", "/abs", ".."]


def _result(run_id):
    return RecipeResult(run_id=run_id, recipe="demo", version="1.0", status="success")


@pytest.mark.parametrize("run_id", BAD_IDS)
def test_history_refuses_run_id_outside_runs_dir(tmp_path, run_id):
    hist = RunHistory(path=tmp_path / "a" / "b" / "c" / "runs")
    with pytest.raises(RunHistoryError):
        hist.store(_result(run_id))
    with pytest.raises(RunHistoryError):
        hist.get(run_id)
    assert not any(p.name == "ESCAPED_RUN" for p in tmp_path.rglob("*"))
    assert not (tmp_path / "a" / "b" / "c" / "x").exists()


def test_history_plain_run_id_still_works(tmp_path):
    hist = RunHistory(path=tmp_path / "runs")
    hist.store(_result("my-trace_1"))
    assert hist.get("my-trace_1")["run_id"] == "my-trace_1"


@pytest.mark.parametrize("name", BAD_IDS)
def test_trace_path_refuses_names_outside_traces_dir(tmp_path, name):
    from praisonai.replay.storage import get_trace_path

    with pytest.raises(ValueError):
        get_trace_path(name, tmp_path / "traces")
    assert get_trace_path("run-1", tmp_path / "traces") == tmp_path / "traces" / "run-1.jsonl"


def test_links_refused_without_tar_data_filter(tmp_path, monkeypatch):
    """Chain a -> ., a/b -> .., then a/b/escaped.txt (link ordering)."""
    dest = tmp_path / "x" / "dest"
    dest.mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, target in (("a", "."), ("a/b", "..")):
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tf.addfile(info)
        info = tarfile.TarInfo("a/b/escaped.txt")
        info.size = 3
        tf.addfile(info, io.BytesIO(b"pwn"))
    buf.seek(0)
    with tarfile.open(fileobj=buf) as tf:
        orig = tf.extractall
        tf.extractall = lambda path, **kw: orig(path) if not kw else (_ for _ in ()).throw(TypeError())
        with pytest.raises(RegistryError):
            _safe_extractall(tf, dest)
    assert not (tmp_path / "x" / "escaped.txt").exists()


TEMPLATE_YAML = """\
name: every-field
version: 2.3.4
description: Every field is set
author: someone
license: MIT
tags: [one, two]
requires: {env: [SOME_KEY]}
tools: {deny: [shell.exec]}
config: {topic: {type: string}}
defaults: {topic: whales}
outputs: [{name: report}]
governance: {max_cost: 1}
data_policy: {pii: redact}
"""

RAW = {
    "name": "every-field",
    "version": "2.3.4",
    "description": "Every field is set",
    "author": "someone",
    "license": "MIT",
    "tags": ["one", "two"],
    "requires": {"env": ["SOME_KEY"]},
    "tools": {"deny": ["shell.exec"]},
    "config": {"topic": {"type": "string"}},
    "defaults": {"topic": "whales"},
    "outputs": [{"name": "report"}],
    "governance": {"max_cost": 1},
    "data_policy": {"pii": "redact"},
}


@pytest.fixture
def recipe_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_RECIPE_PATH", raising=False)
    folder = tmp_path.resolve() / "recipes" / "every-field"
    folder.mkdir(parents=True)
    (folder / "TEMPLATE.yaml").write_text(TEMPLATE_YAML)
    return folder


def _replace_loader(monkeypatch, load):
    class Loader:
        def __init__(self, offline=False):
            pass

        def load(self, uri):
            return load(uri)

    monkeypatch.setattr(templates, "TemplateLoader", Loader)


def _load_three_ways(folder, monkeypatch):
    """By absolute path, by name, and as a URI that discovery does not find."""
    by_path = core._load_recipe(str(folder))
    by_name = core._load_recipe("every-field")
    real = templates.TemplateLoader
    _replace_loader(monkeypatch, lambda uri: real().load(str(folder)))
    by_uri = core._load_recipe("pkg:elsewhere")
    return [by_path, by_name, by_uri]


def test_every_way_to_a_template_gives_the_same_config(recipe_folder, monkeypatch):
    expected = {
        "name": "every-field",
        "version": "2.3.4",
        "description": "Every field is set",
        "author": "someone",
        "license": "MIT",
        "tags": ["one", "two"],
        "requires": {"env": ["SOME_KEY"]},
        "tools": {"deny": ["shell.exec"]},
        "config_schema": {"topic": {"type": "string"}},
        "defaults": {"topic": "whales"},
        "outputs": [{"name": "report"}],
        "governance": {"max_cost": 1},
        "data_policy": {"pii": "redact"},
        "path": str(recipe_folder),
        "raw": RAW,
    }
    for config in _load_three_ways(recipe_folder, monkeypatch):
        assert vars(config) == expected


def test_every_way_to_a_template_builds_the_config_in_one_place(recipe_folder, monkeypatch):
    built = object()
    monkeypatch.setattr(core, "_config_from_template", lambda template: built)
    assert _load_three_ways(recipe_folder, monkeypatch) == [built] * 3


def _refuse(uri):
    raise ValueError("refused")


@pytest.mark.parametrize("way", ["path", "name", "uri"])
def test_a_loader_that_raises_gives_none(recipe_folder, monkeypatch, way):
    name = {"path": str(recipe_folder), "name": "every-field", "uri": "pkg:elsewhere"}[way]
    _replace_loader(monkeypatch, _refuse)
    assert core._load_recipe(name) is None


def test_a_folder_that_fails_to_load_as_a_uri_is_reported(recipe_folder, monkeypatch, caplog):
    (recipe_folder.parent.parent / "plain-folder").mkdir()
    _replace_loader(monkeypatch, _refuse)
    with caplog.at_level(logging.WARNING, logger="praisonai.recipe.core"):
        assert core._load_recipe("./plain-folder") is None
    assert "exists but cannot be loaded: refused" in caplog.text


def test_a_uri_template_that_cannot_be_built_gives_none_quietly(recipe_folder, monkeypatch, caplog):
    _replace_loader(monkeypatch, lambda uri: object())
    with caplog.at_level(logging.WARNING, logger="praisonai.recipe.core"):
        assert core._load_recipe("pkg:elsewhere") is None
    assert not caplog.records
