"""Where the gateway checks of ``praisonai doctor`` look for the config."""
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features.doctor.checks import gateway_checks as checks

CHECKS = {
    "gateway_config_validation": (checks.check_gateway_config_validation, "No gateway/bot config found", "warn"),
    "gateway_security": (checks.check_gateway_security, "No config found - security check skipped", "skip"),
    "gateway_config_migration": (checks.check_gateway_config_migration,
                                 "No config found - migration check skipped", "skip"),
    "gateway_env_substitution": (checks.check_gateway_env_substitution,
                                 "No config found - env check skipped", "skip"),
}


@pytest.fixture
def folders(monkeypatch, tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "cwd").mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_BOT_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path / "cwd")
    monkeypatch.setattr(checks, "skip_if_no_wrapper", lambda *a, **k: None)
    monkeypatch.setattr(checks, "skip_if_no_bot_package", lambda *a, **k: None)
    seen = []

    def read(path):
        seen.append(str(path))
        raise RuntimeError("stop here")

    monkeypatch.setattr(checks, "load_bot_yaml", read)
    monkeypatch.setattr(checks, "_bots_config_schema",
                        lambda: SimpleNamespace(load_and_validate_gateway_yaml=read))
    # The env check opens the file itself; an $include sends it through load_bot_yaml.
    text = "$include: x.yaml\n"
    places = {"gateway": tmp_path / "cwd" / "gateway.yaml", "cwd": tmp_path / "cwd" / "bot.yaml",
              "home": tmp_path / "home" / "bot.yaml", "file": tmp_path / "mine.yaml"}

    def write(*names):
        for name in names:
            places[name].write_text(text)

    return SimpleNamespace(places=places, write=write, seen=seen)


@pytest.mark.parametrize("check", CHECKS)
def test_nothing_found(folders, check):
    run, message, status = CHECKS[check]
    result = run(SimpleNamespace(config_file=None))
    assert (result.id, result.message, result.status.value) == (check, message, status)


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("present,used", [
    (("gateway", "cwd", "home"), "gateway"), (("cwd", "home"), "cwd"), (("home",), "home"),
])
def test_order(folders, check, present, used):
    folders.write(*present)
    CHECKS[check][0](SimpleNamespace(config_file=None))
    assert [p.rsplit("/", 1)[-1] for p in folders.seen] == [folders.places[used].name]
    assert folders.seen[0] in (str(folders.places[used]), folders.places[used].name)
    if used == "home":
        assert folders.seen == [str(folders.places["home"])]


def test_validation_uses_the_file_option(folders):
    folders.write("gateway", "file")
    checks.check_gateway_config_validation(SimpleNamespace(config_file=str(folders.places["file"])))
    checks.check_gateway_config_validation(SimpleNamespace(config_file="missing.yaml"))
    assert folders.seen == [str(folders.places["file"]), "gateway.yaml"]


@pytest.mark.parametrize("check", [c for c in CHECKS if c != "gateway_config_validation"])
def test_other_checks_do_not_read_the_file_option(folders, check):
    run, message, status = CHECKS[check]
    folders.write("file")
    result = run(SimpleNamespace(config_file=str(folders.places["file"])))
    assert (result.message, result.status.value, folders.seen) == (message, status, [])


@pytest.mark.parametrize("check", CHECKS)
def test_the_default_places_are_named_once(folders, monkeypatch, check):
    folders.write("file")
    monkeypatch.setattr(checks, "_default_gateway_config_path", lambda: str(folders.places["file"]))
    CHECKS[check][0](SimpleNamespace(config_file=None))
    assert folders.seen == [str(folders.places["file"])]
