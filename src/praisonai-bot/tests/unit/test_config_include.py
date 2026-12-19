"""``$include`` composition for gateway.yaml / bot.yaml (Issue #7831)."""

import pytest

from praisonai_bot.bots._config_compose import deep_merge, load_composed_yaml


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_deep_merge_maps_merge_and_lists_replace():
    base = {"gateway": {"host": "127.0.0.1", "port": 8765}, "tags": [1, 2]}
    out = deep_merge(base, {"gateway": {"host": "0.0.0.0"}, "tags": [3]})
    assert out == {"gateway": {"host": "0.0.0.0", "port": 8765}, "tags": [3]}
    assert base["gateway"]["host"] == "127.0.0.1"


def test_file_without_include_is_unchanged(tmp_path):
    cfg = _write(tmp_path / "bot.yaml", "gateway:\n  port: 1\n")
    assert load_composed_yaml(str(cfg)) == {"gateway": {"port": 1}}


def test_include_order_and_including_file_wins(tmp_path):
    _write(tmp_path / "base.yaml", "gateway:\n  host: 127.0.0.1\n  port: 8765\nx: base\n")
    _write(tmp_path / "channels" / "tg.yaml", "channels:\n  telegram:\n    token: ${TG}\nx: tg\n")
    cfg = _write(
        tmp_path / "prod.yaml",
        "$include: [./base.yaml, ./channels/tg.yaml]\ngateway:\n  host: 0.0.0.0\n",
    )
    out = load_composed_yaml(str(cfg))
    assert out == {
        "gateway": {"host": "0.0.0.0", "port": 8765},
        "channels": {"telegram": {"token": "${TG}"}},  # resolved later
        "x": "tg",
    }
    assert "$include" not in out


def test_include_outside_config_dir_is_rejected(tmp_path):
    _write(tmp_path / "secret.yaml", "a: 1\n")
    cfg = _write(tmp_path / "conf" / "bot.yaml", "$include: ../secret.yaml\n")
    with pytest.raises(ValueError, match="outside the config directory"):
        load_composed_yaml(str(cfg))


def test_include_cycle_is_rejected(tmp_path):
    _write(tmp_path / "a.yaml", "$include: b.yaml\n")
    _write(tmp_path / "b.yaml", "$include: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_composed_yaml(str(tmp_path / "a.yaml"))


def test_missing_include_is_rejected(tmp_path):
    cfg = _write(tmp_path / "bot.yaml", "$include: nope.yaml\n")
    with pytest.raises(ValueError, match="not found"):
        load_composed_yaml(str(cfg))


def test_canonical_loader_composes_before_validation(tmp_path, monkeypatch):
    from praisonai_bot.bots import _config_schema

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _write(tmp_path / "base.yaml", "gateway:\n  host: 127.0.0.1\n  port: 8765\n")
    cfg = _write(tmp_path / "prod.yaml", "$include: base.yaml\ngateway:\n  port: 9100\n")

    captured = {}
    monkeypatch.setattr(
        _config_schema, "validate_gateway_config",
        lambda raw, *a, **k: captured.setdefault("raw", raw),
    )
    _config_schema.load_and_validate_gateway_yaml(str(cfg))
    assert captured["raw"] == {"gateway": {"host": "127.0.0.1", "port": 9100}}
