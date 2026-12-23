"""An expired model cache must not make a run import litellm before it answers.

``praisonai "say hi"`` did so about once an hour, to rank a model that the
credential check then threw away.
"""

import json
import os
import subprocess
import sys
import time
import types

import pytest

from praisonai_code.llm import catalogue as cat_mod
from praisonai_code.llm import env as env_mod
from praisonai_code.llm.catalogue import ModelCatalogue

HOUR = 3600


@pytest.fixture
def litellm(monkeypatch):
    """A stand-in litellm; ``imports`` counts how often the catalogue rebuilt from it."""
    fake = types.ModuleType("litellm")
    fake.model_list = ["gpt-new"]
    fake.model_cost = {"gpt-new": {"max_input_tokens": 9, "supports_function_calling": True}}
    fake.imports = 0
    load = ModelCatalogue._load_from_litellm

    def counted(self):
        fake.imports += 1
        return load(self)

    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr(ModelCatalogue, "_load_from_litellm", counted)
    monkeypatch.setattr(cat_mod, "_litellm_version", lambda: "1.0")
    return fake


def _write(folder, *, age=2 * HOUR, version="1.0", code=cat_mod.__version__, text=None):
    path = folder / "models.json"
    data = {"timestamp": 0, "models": [
        {"id": "gpt-cached", "provider": "openai", "supports_tools": True}]}
    if version:
        data["litellm_version"] = version
    if code:
        data["praisonai_code_version"] = code
    path.write_text(json.dumps(data) if text is None else text)
    then = time.time() - age
    os.utime(path, (then, then))
    return path


def test_default_model_uses_an_expired_cache_from_the_same_litellm(litellm, tmp_path):
    path = _write(tmp_path)
    before = path.read_bytes(), path.stat().st_mtime
    assert ModelCatalogue(cache_dir=tmp_path).best_available("openai") == "gpt-cached"
    assert litellm.imports == 0
    assert (path.read_bytes(), path.stat().st_mtime) == before  # still expired


@pytest.mark.parametrize("cache", [
    {"version": "0.9"},                # litellm was upgraded
    {"version": None},                 # written before the version was recorded
    {"code": "0.0.1"},                 # praisonai-code was upgraded
    {"code": None},
    {"text": '{"models": [{"id": '},   # corrupt
    {"text": "[]"},
    {"text": '{"models": [], "litellm_version": "1.0"}'},
])
def test_unusable_cache_is_rebuilt_once(litellm, tmp_path, cache):
    path = _write(tmp_path, **cache)
    ModelCatalogue(cache_dir=tmp_path).best_available("openai")
    assert litellm.imports == 1
    assert json.loads(path.read_text())["litellm_version"] == "1.0"
    os.utime(path, (0, 0))
    ModelCatalogue(cache_dir=tmp_path).best_available("openai")
    assert litellm.imports == 1


def test_upgrade_of_this_package_brings_its_new_models(litellm, tmp_path, monkeypatch):
    """The cache holds our own model table too, so a new release must replace it."""
    path = tmp_path / "models.json"
    ModelCatalogue(cache_dir=tmp_path).refresh()
    os.utime(path, (0, 0))
    monkeypatch.setattr(cat_mod, "__version__", "99.0")
    new = cat_mod.ModelInfo(id="gpt-99", provider="openai", max_context=10**9,
                            supports_tools=True, supports_reasoning=True, supports_vision=True)
    monkeypatch.setattr(cat_mod, "FALLBACK_MODELS", [*cat_mod.FALLBACK_MODELS, new])
    assert ModelCatalogue(cache_dir=tmp_path).best_available("openai") == "gpt-99"


@pytest.mark.parametrize("ask", [
    lambda c: c.list_models(),
    lambda c: c.describe_model("gpt-new"),
    lambda c: c.validate_model("gpt-new"),
    lambda c: c.get_suggestions("gpt-nwe"),
    lambda c: c.list_providers(),
])
def test_lists_and_name_checks_still_refresh(litellm, tmp_path, ask):
    path = _write(tmp_path)
    catalogue = ModelCatalogue(cache_dir=tmp_path)
    catalogue.best_available("openai")  # must not leave the old list behind
    assert ask(catalogue)
    assert litellm.imports == 1
    assert "gpt-new" in path.read_text()


def test_unwritable_cache_folder_still_gives_a_model(litellm, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    catalogue = ModelCatalogue(cache_dir=blocked)
    assert catalogue.best_available("openai")
    assert catalogue.refresh()["cached"] is False


def test_failed_write_keeps_the_old_cache(litellm, tmp_path, monkeypatch):
    """Readers see the old file or the new one, never a part of one."""
    path = _write(tmp_path)
    before = path.read_bytes()

    def full_disk(*args, **kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(os, "replace", full_disk)
    assert ModelCatalogue(cache_dir=tmp_path).refresh()["cached"] is False
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["models.json"]


def test_unranked_default_names_the_same_provider(monkeypatch):
    from praisonai_code.llm.catalogue import provider_for_model

    monkeypatch.setattr(cat_mod.ModelCatalogue, "__init__",
                        lambda *a, **k: pytest.fail("read the catalogue"))
    for key_var, _ in env_mod._PROVIDER_DEFAULTS:
        monkeypatch.delenv(key_var, raising=False)
    for key_var, representative in env_mod._PROVIDER_DEFAULTS:
        with monkeypatch.context() as m:
            m.setenv(key_var, "x")
            model = env_mod.default_model_for_available_provider(ranked=False)
        assert provider_for_model(model) == provider_for_model(representative)


@pytest.mark.parametrize("cache", ["missing", "corrupt", "expired"])
def test_credential_check_imports_no_litellm(tmp_path, cache):
    """The check that every run makes first, in a fresh process."""
    folder = tmp_path / "home" / "cache"
    folder.mkdir(parents=True)
    if cache != "missing":
        _write(folder, text="{" if cache == "corrupt" else None)
    before = sorted((p.name, p.read_bytes()) for p in folder.iterdir())
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "MODEL_NAME"))}
    # The child runs elsewhere, so relative entries must not send it to another copy.
    path = os.pathsep.join(os.path.abspath(p) for p in sys.path)
    env.update(PRAISONAI_HOME=str(tmp_path / "home"), OPENAI_API_KEY="k", PYTHONPATH=path)
    done = subprocess.run([sys.executable, "-c", """
import sys
from praisonai_code.llm.credentials import ensure_configured_or_onboard
print(ensure_configured_or_onboard(interactive=False), "litellm" in sys.modules)
"""], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.stdout.split() == ["None", "False"], done.stderr
    assert sorted((p.name, p.read_bytes()) for p in folder.iterdir()) == before


@pytest.mark.parametrize("cache", ["missing", "corrupt", "unwritable"])
def test_direct_prompt_setup_never_reads_the_list(monkeypatch, tmp_path, cache):
    """``PraisonAI()`` runs before a direct prompt, which has no use for its LLM config."""
    from praisonai_code.cli.main import PraisonAI

    home = tmp_path / "home"
    if cache == "unwritable":
        home.write_text("")
    else:
        (home / "cache").mkdir(parents=True)
        if cache == "corrupt":
            _write(home / "cache", text="{")
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    for name in ("MODEL_NAME", "OPENAI_MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    ranked = []
    monkeypatch.setattr(ModelCatalogue, "_load_from_litellm", lambda self: ranked.append(1))

    praison = PraisonAI()
    assert ranked == []
    assert praison.config_list[0]["api_key"] == "k"  # still there for YAML runs
    assert ranked == [1]
    praison.config_list[0]["model"] = "m"
    assert praison.config_list[0]["model"] == "m"
