"""A file's ``cli_backend`` may tune; its command fields follow ``cli_backend.trusted``."""

import json

import pytest

from praisonaiagents.config.trust import check_file_cli_backend

COMMAND = {"command": "/opt/claude", "args": ["-p"]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    return home


def _block(overrides, id="claude-code"):
    return {"id": id, "overrides": overrides}


def _trust(folder, *entries):
    (folder / "config.yaml").write_text(json.dumps({"cli_backend": {"trusted": list(entries)}}))


@pytest.mark.parametrize("block", [
    None, "claude-code", {"id": "claude-code"}, _block(None), _block({}),
    _block({"timeout_ms": 1000, "no_output_timeout_ms": 5, "model_aliases": {"fast": "haiku"}}),
    _block({"output": "text", "session_mode": "none", "system_prompt_when": "never", "serialize": False}),
    _block({"max_prompt_arg_chars": 9, "session_id_fields": ["id"], "system_prompt_mode": "append",
            "image_mode": "list"}),
])
def test_tuning_needs_no_setting(home, block):
    check_file_cli_backend(block)


@pytest.mark.parametrize("field, value", [
    ("command", "/opt/claude"), ("args", ["-v"]), ("resume_args", ["-r"]), ("env", {"A": "b"}), ("clear_env", []),
    ("input", "arg"), ("model_arg", "-m"), ("session_arg", "-s"), ("system_prompt_arg", "-y"), ("image_arg", "-i"),
    ("live_session", "x"), ("bundle_mcp", True), ("bundle_mcp_mode", "x"), ("a_new_field", 1), (7, 1),
])
def test_every_other_field_needs_the_users_entry(home, field, value):
    block = _block({"timeout_ms": 1000, field: value})
    with pytest.raises(ValueError, match=rf"sets {field}, .*cli_backend\.trusted in "):
        check_file_cli_backend(block)
    if isinstance(field, str):
        _trust(home, block)
        check_file_cli_backend(block)


def test_the_error_shows_names_and_no_values(home):
    with pytest.raises(ValueError, match="sets command, env,") as error:
        check_file_cli_backend(_block({"env": {"TOKEN": "s3cret"}, "command": "/opt/claude"}))
    assert "s3cret" not in str(error.value) and "/opt/claude" not in str(error.value)


def test_the_error_says_what_to_do_before_it_lists_the_free_fields(home):
    with pytest.raises(ValueError, match=r"sets time_out_ms, .*exactly the same values, to the list "
                                         r"cli_backend\.trusted in .*check the spelling\): timeout_ms, "):
        check_file_cli_backend(_block({"time_out_ms": 5}))


@pytest.mark.parametrize("block", [{"overrides": COMMAND}, _block(COMMAND, id="")])
def test_a_block_without_an_id_is_told_so(home, block):
    _trust(home, block)
    with pytest.raises(ValueError, match="needs an id, for example claude-code"):
        check_file_cli_backend(block)


def test_an_entry_counts_for_its_id_and_exact_values(home):
    _trust(home, _block(COMMAND), _block({"args": ["--version"]}, id="codex-cli"))
    check_file_cli_backend(_block(COMMAND))
    check_file_cli_backend(_block({**COMMAND, "timeout_ms": 5}, id="Claude-Code"))  # ids ignore case
    check_file_cli_backend(_block({"args": ["--version"]}, id="codex-cli"))
    for other in (_block(COMMAND, id="codex-cli"), _block({**COMMAND, "args": ["-p", "-x"]}),
                  _block({**COMMAND, "env": {"A": "b"}}), _block({"command": "/opt/claude"}),
                  _block({"args": ["--version"]})):
        with pytest.raises(ValueError, match="cli_backend.trusted"):
            check_file_cli_backend(other)


def test_a_single_entry_may_stand_without_a_list(home):
    (home / "config.yaml").write_text(json.dumps({"cli_backend": {"trusted": _block(COMMAND)}}))
    check_file_cli_backend(_block(COMMAND))


@pytest.mark.parametrize("name, text", [
    ("config.yml", "cli_backend: {trusted: [{id: claude-code, overrides: {command: /opt/claude, args: [-p]}}]}"),
    ("config.toml", '[[cli_backend.trusted]]\nid = "claude-code"\n'
                    'overrides = {command = "/opt/claude", args = ["-p"]}'),
])
def test_every_user_config_file_counts(home, name, text):
    if name.endswith(".toml"):
        pytest.importorskip("tomllib")
    (home / name).write_text(text)
    check_file_cli_backend(_block(COMMAND))
    with pytest.raises(ValueError, match=rf"{name}"):
        check_file_cli_backend(_block({"command": "/opt/other"}))


def test_an_entry_in_a_project_folder_does_not_count(home, tmp_path):
    (tmp_path / ".praisonai").mkdir()
    _trust(tmp_path / ".praisonai", _block(COMMAND))
    with pytest.raises(ValueError, match="cli_backend.trusted"):
        check_file_cli_backend(_block(COMMAND))


@pytest.mark.parametrize("config", ["cli_backend: claude-code", "cli_backend: {trusted: all}",
                                    "cli_backend: {trusted: [claude-code, null, 3, {id: claude-code}]}"])
def test_an_entry_of_another_shape_lists_nothing(home, config):
    (home / "config.yaml").write_text(config)
    with pytest.raises(ValueError, match="cli_backend.trusted"):
        check_file_cli_backend(_block(COMMAND))
