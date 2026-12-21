"""Git attribution reads the canonical project config (issue #7665).

``attribution`` used to be read only from the legacy ``praison.json`` family
(``config_hierarchy``). It now comes from ``resolve_config()``, the same
resolver that drives a run; ``praison.json`` remains a deprecated fallback.
"""

import json
import warnings

import pytest

from praisonai_code.cli.configuration import resolver as resolver_mod
from praisonai_code.cli.features import config_hierarchy
from praisonai_code.cli.features.git_attribution import (
    AttributionStyle,
    get_attribution_from_config,
)


@pytest.fixture
def project(tmp_path, monkeypatch, isolated_config_env):
    home = tmp_path / "home"
    home.mkdir()
    proj = tmp_path / "proj"
    (proj / ".git").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.delenv("PRAISONAI_MANAGED_CONFIG_URL", raising=False)
    monkeypatch.delenv("PRAISONAI_MANAGED_CONFIG_DIR", raising=False)
    monkeypatch.chdir(proj)
    monkeypatch.setattr(resolver_mod, "_default_resolver", None)
    # Keep the host's /etc/praison/praison.json out of the test.
    monkeypatch.setattr(
        config_hierarchy, "GLOBAL_CONFIG_PATH", str(tmp_path / "no-global.json")
    )
    return proj


def test_attribution_read_from_canonical_yaml(project):
    cfg = project / ".praisonai" / "config.yaml"
    cfg.parent.mkdir()
    cfg.write_text(
        "agent:\n  model: gpt-test\n"
        "attribution:\n  style: co-authored-by\n  include_model: false\n"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager = get_attribution_from_config()

    # 'attribution' is a known key, and no legacy fallback is used.
    messages = [str(w.message) for w in caught]
    assert not [m for m in messages if "attribution" in m or "praison.json" in m]

    assert manager.config.style is AttributionStyle.CO_AUTHORED_BY
    assert manager.config.include_model is False
    assert manager.model == "gpt-test"


def test_legacy_praison_json_still_honoured_with_deprecation(project):
    (project / "praison.json").write_text(
        json.dumps({"model": "legacy-model", "attribution": {"style": "none"}})
    )

    with pytest.warns(DeprecationWarning, match="praison.json"):
        manager = get_attribution_from_config()

    assert manager.config.style is AttributionStyle.NONE
    assert manager.model == "legacy-model"


def test_defaults_without_any_config(project):
    manager = get_attribution_from_config()
    assert manager.config.style is AttributionStyle.ASSISTED_BY
    assert manager.config.include_model is True


def test_legacy_loaders_are_deprecated(project, monkeypatch):
    from praisonai_code.cli.features import config_hierarchy

    monkeypatch.setattr(config_hierarchy, "_config", None)
    with pytest.warns(DeprecationWarning):
        config_hierarchy.load_config()
    with pytest.warns(DeprecationWarning):
        config_hierarchy.get_config()


def test_legacy_model_only_praison_json_keeps_model(project):
    (project / "praison.json").write_text(json.dumps({"model": "legacy-model"}))

    manager = get_attribution_from_config()

    assert manager.model == "legacy-model"


def test_legacy_settings_survive_strict_warning_filter(project):
    (project / "praison.json").write_text(json.dumps({"attribution": {"style": "none"}}))

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning):
            get_attribution_from_config()
