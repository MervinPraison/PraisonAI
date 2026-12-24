"""YAML declarative session id (#7883)."""

import textwrap

import pytest

from praisonai_code.cli.state import yaml_run_session as yrs


def test_parse_top_level_session_id_defaults_to_create():
    spec = yrs.parse_yaml_run_session({"session_id": "ci-pr-99", "roles": {}})
    assert spec.session_id == "ci-pr-99"
    assert yrs.resolve_create_session(spec) is True


def test_parse_session_alias():
    spec = yrs.parse_yaml_run_session({"session": "nightly"})
    assert spec.session_id == "nightly"


def test_nested_run_block():
    raw = {"run": {"session_id": "from-run", "require_existing_session": True}}
    spec = yrs.parse_yaml_run_session(raw)
    assert spec.session_id == "from-run"
    assert spec.require_existing_session is True
    assert yrs.resolve_create_session(spec) is False


@pytest.mark.parametrize(("root_key", "nested_key"), [
    ("session_id", "session"),
    ("session", "session_id"),
])
def test_nested_session_identity_takes_precedence_across_aliases(root_key, nested_key):
    spec = yrs.parse_yaml_run_session({root_key: "root", "run": {nested_key: "nested"}})
    assert spec.session_id == "nested"


def test_blank_nested_session_identity_falls_back_to_root():
    spec = yrs.parse_yaml_run_session({"session": "root", "run": {"session_id": " "}})
    assert spec.session_id == "root"


def test_strip_removes_session_keys():
    raw = {
        "session_id": "x",
        "create_session": True,
        "roles": {"a": {"goal": "g"}},
        "run": {"session_id": "ignored-after-strip"},
    }
    stripped = yrs.strip_yaml_run_session_keys(raw)
    assert "session_id" not in stripped
    assert "create_session" not in stripped
    assert "run" not in stripped
    assert stripped["roles"]


def test_apply_yaml_session_defaults_when_cli_silent(tmp_path):
    p = tmp_path / "agents.yaml"
    p.write_text(
        textwrap.dedent(
            """
            session_id: declarative-job
            roles:
              helper:
                goal: help
                backstory: test
            """
        ),
        encoding="utf-8",
    )
    session, create = yrs.apply_yaml_session_defaults(
        str(p), cli_session=None, cli_create_session=False, cli_continue=False
    )
    assert session == "declarative-job"
    assert create is True


def test_cli_session_overrides_yaml(tmp_path):
    p = tmp_path / "agents.yaml"
    p.write_text("session_id: yaml-id\nroles:\n  a:\n    goal: g\n", encoding="utf-8")
    session, create = yrs.apply_yaml_session_defaults(
        str(p),
        cli_session="cli-id",
        cli_create_session=False,
        cli_continue=False,
    )
    assert session == "cli-id"
    assert create is False


@pytest.mark.parametrize("key", ["require_existing_session", "create_session"])
@pytest.mark.parametrize("value", ["tru", 2, []])
def test_invalid_booleans_raise(key, value):
    with pytest.raises(ValueError, match=key):
        yrs.parse_yaml_run_session({"session_id": "job", key: value})


def test_numeric_boolean_preserves_strict_resume():
    spec = yrs.parse_yaml_run_session({"session_id": "job", "require_existing_session": 1})
    assert spec.require_existing_session
    assert yrs.resolve_create_session(spec) is False


def test_unrelated_legacy_yaml_is_ignored():
    raw = {"run": {"service_metadata": {"task": "nightly"}}, "custom_top_level": True}
    assert yrs.parse_yaml_run_session(raw) == yrs.YamlRunSession()


@pytest.mark.parametrize("run", ["plain text", ["a"], {"max": 3}, {}, {"session": {"reset": "daily"}}])
def test_unrelated_run_metadata_next_to_a_root_session_is_not_used(run):
    spec = yrs.parse_yaml_run_session({"session_id": "job", "run": run})
    assert spec == yrs.YamlRunSession(session_id="job")


@pytest.mark.parametrize("root", [{}, {"session_id": "root"}])
def test_typo_in_a_nested_session_block_is_reported(root):
    raw = {**root, "run": {"session_id": "job", "create_sesion": True}}
    with pytest.raises(ValueError, match="settings: create_sesion"):
        yrs.parse_yaml_run_session(raw)
