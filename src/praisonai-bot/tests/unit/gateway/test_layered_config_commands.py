"""Commands that read or edit gateway.yaml honour its ``$include`` files."""

import argparse
import os

import pytest
import yaml
from typer.testing import CliRunner

from praisonai_bot.bots._config_compose import load_composed_yaml
from praisonai_bot.cli.commands.gateway import app
from praisonai_bot.gateway import admin

SHARED = """\
# shared by every deployment
config_version: 1
agents:
  default: {instructions: hi, model: gpt-4o-mini}
channels:
  support:  # the help desk
    platform: telegram
    token: "${TG_TOKEN}"
    group_policy: mention_only
    display: {streaming: "off", verbose: true}
  local: {platform: local}
gateway:
  host: 0.0.0.0
  auth_token: changeme
  drain_timeout: 300
hooks:
  - {path: github, agent: default}
schedules:
  daily: {agent: default, prompt: hi, cron: "0 9 * * *"}
"""
ROOT = "# my deployment\n$include: shared.yaml  # base\n"


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)

    def _make(root=ROOT, shared=SHARED):
        (tmp_path / "shared.yaml").write_text(shared, encoding="utf-8")
        path = tmp_path / "gateway.yaml"
        path.write_text(root, encoding="utf-8")
        return path

    yield _make
    shared = tmp_path / "shared.yaml"
    if shared.exists():  # included files are never written
        assert shared.read_text(encoding="utf-8").startswith("# shared by every deployment")


def _channels(*args):
    return CliRunner().invoke(app, ["channels", *args])


def test_readers_agree_with_the_flat_file(make, tmp_path):
    from praisonai_bot.daemon import stop_timeout_seconds
    from praisonai_bot.gateway.diagnostics import _collect_config_shape

    root, flat = str(make()), tmp_path / "flat.yaml"
    flat.write_text(SHARED, encoding="utf-8")
    flat = str(flat)
    assert stop_timeout_seconds(root) == stop_timeout_seconds(flat) == 615
    assert admin._check_gateway_secret_strength(flat)
    assert admin._check_gateway_secret_strength(root) == admin._check_gateway_secret_strength(flat)
    assert admin._config_has_explicit_weak_token(root)
    assert _collect_config_shape(root)["shape"] == _collect_config_shape(flat)["shape"]


def test_secret_repair_overrides_the_included_token(make):
    path = make()
    admin._repair_gateway_secret(config_path=str(path))
    assert admin._check_gateway_secret_strength(str(path)) is None
    # The minted token stays in the private env file, not in the root.
    assert path.read_text() == ROOT + "gateway:\n  auth_token: ${GATEWAY_AUTH_TOKEN}\n"
    assert (path.parent / "shared.yaml").read_text() == SHARED


def test_channel_from_include_is_overridden_in_the_root(make):
    path = make()
    result = _channels("disable", "local", "--config", str(path))
    assert result.exit_code == 0, result.output
    result = _channels("update", "support", "--set", "group_policy=respond_all", "--config", str(path))
    assert result.exit_code == 0, result.output
    assert path.read_text() == ROOT + (
        "channels:\n  local:\n    enabled: false\n  support:\n    group_policy: respond_all\n"
    )
    channels = load_composed_yaml(str(path))["channels"]
    assert channels["local"] == {"platform": "local", "enabled": False}
    assert channels["support"]["token"] == "${TG_TOKEN}"
    assert channels["support"]["group_policy"] == "respond_all"
    assert (path.parent / "shared.yaml").read_text() == SHARED


def test_root_comments_and_layout_survive_an_edit(make):
    path = make(
        ROOT
        + "channels:\n"
        "  # only here\n"
        "  extra: {platform: local, enabled: true}  # inline\n"
        "  support:\n"
        "    # louder than shared\n"
        "    group_policy: respond_all # was mention_only\n"
        "\n"
        "# network\n"
        "gateway: {port: 9000}"
    )
    assert _channels("disable", "extra", "--config", str(path)).exit_code == 0
    assert _channels("disable", "support", "--config", str(path)).exit_code == 0
    assert _channels("add", "more", "--platform", "local", "--config", str(path)).exit_code == 0
    text = path.read_text()
    for comment in ("# my deployment", "# base", "# only here", "# inline",
                    "# louder than shared", "# was mention_only", "# network"):
        assert comment in text
    assert "extra: {platform: local, enabled: false}  # inline" in text
    channels = load_composed_yaml(str(path))["channels"]
    assert channels["support"]["enabled"] is False
    assert channels["support"]["group_policy"] == "respond_all"
    assert channels["more"]["platform"] == "local"


def test_included_channel_counts_as_existing_for_add(make):
    path = make()
    result = _channels("add", "support", "--platform", "telegram", "--config", str(path))
    assert result.exit_code == 1 and "already exists" in result.output
    assert path.read_text() == ROOT


@pytest.mark.parametrize("args", [
    ("remove", "support"),
    ("update", "support", "--set", "display={streaming: partial}"),  # replaces a mapping
])
def test_change_the_root_cannot_express_names_the_included_file(make, args):
    path = make()
    result = _channels(*args, "--config", str(path))
    assert result.exit_code == 1
    assert "shared.yaml" in result.output.replace("\n", "")
    assert path.read_text() == ROOT
    assert not (path.parent / "gateway.yaml.bak").exists()
    assert not list(path.parent.glob(".gateway.*"))


def test_root_only_channel_can_be_removed(make):
    path = make(ROOT + "channels:\n  extra: {platform: local}\n")
    result = _channels("remove", "extra", "--config", str(path))
    assert result.exit_code == 0, result.output
    assert set(load_composed_yaml(str(path))["channels"]) == {"support", "local"}
    assert path.read_text().startswith(ROOT)


def test_legacy_single_bot_root_keeps_its_include(make):
    shared = "# shared by every deployment\nagent: {name: a, instructions: hi}\n"
    path = make('$include: shared.yaml\n# bot\nplatform: telegram\ntoken: "${TG_TOKEN}"\n', shared)
    result = _channels("add", "local", "--platform", "local", "--config", str(path))
    assert result.exit_code == 0, result.output
    composed = load_composed_yaml(str(path))
    assert set(composed) == {"agent", "channels"}
    assert composed["channels"]["telegram"]["token"] == "${TG_TOKEN}"
    assert "# bot" in path.read_text()


def test_layered_backup_can_be_restored(make):
    path = make()
    assert _channels("disable", "local", "--config", str(path)).exit_code == 0
    admin.restore_config(path)
    assert path.read_text() == ROOT


def test_broken_include_is_reported(make):
    path = make("$include: missing.yaml\n")
    result = _channels("disable", "local", "--config", str(path))
    assert result.exit_code == 1 and "missing.yaml" in result.output.replace("\n", "")


def _handler(section, config, command, **kwargs):
    from praisonai_bot.cli.features.gateway import GatewayHandler

    args = argparse.Namespace(config_file=str(config), **{f"{section}_command": command}, **kwargs)
    return getattr(GatewayHandler(), section)(args)


def test_hooks_and_schedules_see_included_entries(make, capsys):
    path = make()
    assert _handler("hooks", path, "list") == 0
    assert "/hooks/github" in capsys.readouterr().out
    assert _handler("schedules", path, "list") == 0
    assert "daily" in capsys.readouterr().out

    # Lists replace, so writing one hook to the root would drop the shared ones.
    assert _handler("hooks", path, "add", path="gmail", agent="default") == 1
    assert "shared.yaml" in capsys.readouterr().out
    assert _handler("schedules", path, "remove", name="daily") == 1
    assert "shared.yaml" in capsys.readouterr().out
    assert path.read_text() == ROOT

    assert _handler("schedules", path, "add", name="weekly", agent="default",
                    prompt="hi", every="1h") == 0
    assert set(load_composed_yaml(str(path))["schedules"]) == {"daily", "weekly"}
    assert path.read_text().startswith(ROOT)
    assert _handler("schedules", path, "remove", name="weekly") == 0
    assert set(load_composed_yaml(str(path))["schedules"]) == {"daily"}


def test_hooks_owned_by_the_root_stay_editable(make):
    path = make(ROOT + "hooks:\n  - {path: own, agent: default}\n")
    assert _handler("hooks", path, "add", path="gmail", agent="default") == 0
    assert [h["path"] for h in load_composed_yaml(str(path))["hooks"]] == ["own", "gmail"]
    assert path.read_text().startswith(ROOT)


@pytest.mark.parametrize("section", ["agent: {name: Ada, instructions: be brief}\n",
                                     "agents:\n  ada: {name: Ada, instructions: be brief}\n"])
def test_dlq_replay_uses_the_included_agent(make, tmp_path, monkeypatch, section):
    from praisonai_bot.bots import BotSessionManager, InboundDLQ
    from praisonai_bot.cli.commands.bot import dlq_app

    path = make("$include: shared.yaml\n", "# shared by every deployment\nplatform: telegram\n" + section)
    dlq = InboundDLQ(path=str(tmp_path / "dlq.sqlite"))
    dlq.enqueue(platform="telegram", user_id="u", prompt="hello", error="boom")
    seen = []

    async def chat(self, agent, user_id, prompt, **kwargs):
        seen.append((self._platform, agent.name, agent.instructions))

    monkeypatch.setattr(BotSessionManager, "chat", chat)
    result = CliRunner().invoke(
        dlq_app, ["replay", "--config", str(path), "--path", str(tmp_path / "dlq.sqlite")])
    assert result.exit_code == 0, result.output
    assert seen == [("telegram", "Ada", "be brief")]


@pytest.mark.parametrize("root", [
    "a: &x {k: 1}\nb: *x\n",
    "a:\n  k: |\n    text\n\n# end\n",
    "a:\n- 1\n- k: v  # c\n# tail\n",
    "a:\r\n  k: v\r\n",
    "{a: {k: 1}}\n",
    "a:\n",
    "a: {}\nb: 1",
])
def test_splice_produces_the_requested_document(root):
    from praisonai_bot.gateway._layered_edit import _changes, _splice

    before = yaml.safe_load(root)
    after = {**before, "new": {"deep": [1, {"x": "é: #"}]}, "z": None}
    assert yaml.safe_load(_splice(root, _changes(before, after))) == after


@pytest.mark.parametrize("header", ["|", ">+", "|2", "|- # note"])
def test_block_text_without_a_final_newline_is_kept(header):
    from praisonai_bot.gateway._layered_edit import _changes, _splice

    root = f"b: 1\na:\n  k: {header}\n    Be kind"
    before = yaml.safe_load(root)
    for change in ({"b": 2}, {"c": 1}, {"a": {**before["a"], "z": 1}}):
        after = {**before, **change}
        assert yaml.safe_load(_splice(root, _changes(before, after))) == after


@pytest.mark.parametrize("root, after, expected", [
    ("m: {a: 1, b: 2, c: 3} # x\n", {"m": {"b": 2, "c": 3}}, "m: {b: 2, c: 3} # x\n"),
    ("m: {a: 1, b: 2, c: 3}\n", {"m": {"a": 1}}, "m: {a: 1}\n"),
    ("m: {a: 1, b: 2, c: 3}\n", {"m": {"b": 2, "d": 4}}, "m: {b: 2, d: 4}\n"),
    ("m: {a: 1, b: 2}\n", {"m": {"c": 3}}, "m: {c: 3}\n"),
    ("m:\n  k: |\n    text\n  # note\n  z: 1\n", {"m": {"k": "new", "z": 1}}, "m:\n  k: new\n  # note\n  z: 1\n"),
    ("m:\n  k: |\n    text\nz: 1\n", {"m": {}, "z": 1}, "m:\n  {}\nz: 1\n"),
])
def test_splice_edits_only_the_changed_entry(root, after, expected):
    from praisonai_bot.gateway._layered_edit import _changes, _splice

    assert _splice(root, _changes(yaml.safe_load(root), after)) == expected


def test_aliased_section_is_edited_once(make):
    path = make("$include: shared.yaml\nx-base:\n  jobs: &jobs\n    own: {agent: default, prompt: hi, every: 1h}\n"
                "schedules: *jobs\n", "# shared by every deployment\nagents: {default: {instructions: hi}}\n")
    assert _handler("schedules", path, "add", name="weekly", agent="default", prompt="hi", every="1h") == 0
    assert path.read_text().count("weekly:") == 1
    assert "weekly" in load_composed_yaml(str(path))["schedules"]


def test_doctor_prints_why_a_repair_was_refused(make, monkeypatch):
    from praisonai_bot.cli.commands import gateway

    async def skip_probe(channels):
        return {}

    monkeypatch.setattr(gateway, "_probe_channels", skip_probe)
    path = make("$include: shared.yaml\nx-token: &t changeme\ngateway:\n  auth_token: *t\n",
                "# shared by every deployment\ngateway: {host: 0.0.0.0}\n")
    result = CliRunner().invoke(app, ["doctor", "--fix", "--config", str(path)])
    assert result.exit_code == 1
    assert "cannot change gateway.auth_token" in result.output.replace("\n", "")


def test_include_through_a_symlinked_folder_can_be_edited(make, tmp_path):
    from praisonai_bot.gateway._layered_edit import files_defining

    path = make(root="$include: current/shared.yaml\nschedules:\n  own: {agent: default}\n")
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1" / "shared.yaml").write_text(SHARED, encoding="utf-8")
    try:
        (tmp_path / "current").symlink_to("v1", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")
    assert files_defining(str(path), ("schedules",)) == [
        str(path.resolve()), str((tmp_path / "v1" / "shared.yaml").resolve())
    ]


def test_weak_token_in_the_root_is_replaced_in_place(make):
    path = make(ROOT + "gateway:\n  auth_token: changeme  # rotate\n")
    admin._repair_gateway_secret(config_path=str(path))
    token = os.environ["GATEWAY_AUTH_TOKEN"]
    assert path.read_text() == ROOT + f"gateway:\n  auth_token: {token}  # rotate\n"


def test_flow_entries_after_an_alias_can_be_edited(make):
    head = "$include: []\nx-base: &base {platform: local}\n"
    path = make(head + "channels: {one: *base, two: {platform: local}}\n")
    admin.edit_gateway_channel(str(path), "two", remove=True)
    assert path.read_text() == head + "channels: {one: *base}\n"
    admin.edit_gateway_channel(str(path), "three", {"platform": "local"})
    assert path.read_text() == head + "channels: {one: *base, three: {platform: local}}\n"


def test_an_included_file_is_not_replaced_by_the_backup(make):
    path = make("$include: gateway.yaml.bak\n")
    included = path.parent / "gateway.yaml.bak"
    included.write_text(SHARED, encoding="utf-8")
    with pytest.raises(ValueError, match="where its backup is saved"):
        admin.edit_gateway_channel(str(path), "local", {"enabled": False})
    assert included.read_text(encoding="utf-8") == SHARED
    assert path.read_text() == "$include: gateway.yaml.bak\n"
