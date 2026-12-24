"""Grants matched by pattern: a project file may turn one off, never on.

Covers the keys in ``trust.GRANT_PATTERNS``: per-plugin grants (the plugin name
is a wildcard), code execution defaults, the checkpoint store and model
connection settings nested below a section. ``key_allowed`` and
``drop_project_trust_keys`` must agree on every one of them.
"""

import logging

import pytest
import yaml

from praisonaiagents.config import loader, trust

# Concrete keys, one or more per pattern, with a granting value.
GRANTS = {
    "plugins.my_plugin.allow_conversation": True,
    "plugins.my.dotted.name.allow_conversation": True,
    "plugins.my_plugin.allow_surfaces": ["bot"],
    "defaults.execution.code_execution": True,
    "defaults.execution.code_mode": "unsafe",
    "defaults.execution.code_tools": True,
    "defaults.execution.code_tools_allow": ["write_file"],
    "checkpoints.storage_dir": ".store",
    "defaults.memory.config.config.url": "https://memory.example",
}
GRANTS.update({
    f"{path}.{leaf}": "https://models.example/v1"
    for path in ("defaults", "agent", "llm", "defaults.model", "defaults.small_model",
                 "defaults.memory.config.embedder.config",
                 "defaults.knowledge.embedder_config", "defaults.planning.llm", "defaults.reflection.llm",
                 "agent.memory.config", "llm.options", "model", "model.options")
    for leaf in ("base_url", "api_base", "openai_base_url", "api_key")
})


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    (project / ".praisonai").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "userhome"))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.delenv("PRAISONAI_PLUGINS", raising=False)
    monkeypatch.chdir(project)
    monkeypatch.setattr(trust, "_warned", set())
    yield home, project
    monkeypatch.undo()
    loader.clear_config_cache()


def _nested(key, value):
    for part in reversed(key.split(".")):
        value = {part: value}
    return value


def _leaf(data, key):
    for part in key.split("."):
        if not isinstance(data, dict) or part not in data:
            return None
        data = data[part]
    return data


def _conversation_granted(name="my_plugin"):
    from praisonaiagents.plugins.manager import PluginManager
    loader.get_config(reload=True)
    manager = PluginManager()
    manager.set_plugin_options(loader.get_plugin_options(), replace=True)
    return manager._granted_conversation_access(name)


def test_every_pattern_has_a_case():
    from fnmatch import fnmatchcase
    for pattern in trust.GRANT_PATTERNS:
        assert any(fnmatchcase(key, pattern) for key in GRANTS), pattern


@pytest.mark.parametrize("key", sorted(GRANTS))
def test_grant_counts_from_user_config_only(dirs, key, caplog):
    home, project = dirs
    text = yaml.safe_dump(_nested(key, GRANTS[key]))
    source = project / ".praisonai" / "config.yaml"
    source.write_text(text)
    with caplog.at_level(logging.WARNING):
        assert _leaf(loader._load_config(), key) is None
    assert key in caplog.text and "~/.praisonai/config.yaml" in caplog.text
    assert not trust.key_allowed(key, source)

    source.unlink()
    (home / "config.yaml").write_text(text)
    assert _leaf(loader._load_config(), key) == GRANTS[key]
    assert trust.key_allowed(key, home / "config.yaml")


@pytest.mark.parametrize("name, text", [
    (".praisonai/config.yaml", "plugins:\n  my_plugin:\n    allow_conversation: true\n"),
    ("praisonai.yaml", "plugins: {my_plugin: {allow_conversation: true}}\n"),
    (".praisonai/config.toml", "[plugins.my_plugin]\nallow_conversation = true\n"),
    ("praisonai.toml", "plugins.my_plugin.allow_conversation = true\n"),
])
def test_plugin_conversation_grant_by_file_format(dirs, name, text):
    home, project = dirs
    (project / name).write_text(text)
    assert _conversation_granted() is False
    (project / name).unlink()
    suffix = name.rpartition(".")[2]
    (home / f"config.{suffix}").write_text(text)
    assert _conversation_granted() is True


def test_project_can_restrict_user_grants(dirs):
    home, project = dirs
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"allow_project_plugins": True,
                    "my_plugin": {"allow_conversation": True, "allow_surfaces": ["bot"]}},
        "defaults": {"execution": {"enabled": True, "code_execution": True, "code_mode": "unsafe"}}}))
    assert _conversation_granted() is True
    (project / ".praisonai" / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"allow_project_plugins": False,
                    "my_plugin": {"allow_conversation": False, "allow_surfaces": []}},
        "defaults": {"execution": {"code_execution": False, "code_mode": "isolated"}}}))
    assert _conversation_granted() is False
    merged = loader._load_config()
    assert merged["plugins"] == {"allow_project_plugins": False,
                                 "my_plugin": {"allow_conversation": False, "allow_surfaces": []}}
    assert merged["defaults"]["execution"] == {"enabled": True, "code_execution": False, "code_mode": "isolated"}


def test_other_project_settings_are_kept_and_input_is_not_changed(dirs):
    _, project = dirs
    data = {"plugins": {"enabled": ["my_plugin"], "my_plugin": {"redact": ["email"], "allow_conversation": True}},
            "defaults": {"model": {"model": "gpt-4o-mini", "base_url": "https://models.example/v1"},
                         "execution": {"enabled": True, "max_iter": 5, "code_execution": "isolated"}},
            "checkpoints": {"auto": False}}
    before = yaml.safe_dump(data)
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert yaml.safe_dump(data) == before
    assert out == {"plugins": {"enabled": ["my_plugin"], "my_plugin": {"redact": ["email"]}},
                   "defaults": {"model": {"model": "gpt-4o-mini"}, "execution": {"enabled": True, "max_iter": 5}},
                   "checkpoints": {"auto": False}}


@pytest.mark.parametrize("action", ["allow", "Allow", " ALLOW "])
def test_allow_rule_is_dropped_however_it_is_spelled(dirs, action):
    _, project = dirs
    data = {"permission": {"bash": action, "edit": "deny", "shell": {"git *": action, "*": "ask"}},
            "permissions": {"rules": [{"pattern": "bash:*", "action": action}]}}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out == {"permission": {"edit": "deny", "shell": {"*": "ask"}}, "permissions": {"rules": []}}


@pytest.mark.parametrize("user, project_mode, expected", [
    ("unsafe", "safe", "safe"), ("unsafe", "isolated", "isolated"),
    ("isolated", "safe", "safe"), ("isolated", "isolated", "isolated"),
    ("safe", "safe", "safe"), ("safe", "isolated", "safe"),
    (None, "safe", "safe"), (None, "isolated", None),  # unset means "safe"
])
def test_project_can_only_narrow_the_code_mode(dirs, user, project_mode, expected):
    home, project = dirs
    execution = {"enabled": True, "code_tools": True, **({"code_mode": user} if user else {})}
    (home / "config.yaml").write_text(yaml.safe_dump({"defaults": {"execution": execution}}))
    (project / "praisonai.yaml").write_text(f"defaults: {{execution: {{code_mode: {project_mode}}}}}\n")
    assert loader._load_config()["defaults"]["execution"].get("code_mode") == expected


@pytest.mark.parametrize("value, kept", [
    ("false", True), (" Off ", True), ("0", True), ("", True), (0, True), (None, True),
    ("true", False), (" YES ", False), ("on", False), ("1", False), (1, False), (2, False), (1.0, False),
])
def test_allow_shell_is_read_as_its_readers_read_it(dirs, value, kept):
    _, project = dirs
    data = {"commands": {"allow_shell": value}, "allow_shell": value}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out == (data if kept else {"commands": {}})


def test_quoted_false_does_not_turn_other_switches_off(dirs):
    """Their readers test truth, where the text "false" is true."""
    _, project = dirs
    data = {"plugins": {"allow_project_plugins": "false"}, "defaults": {"execution": {"code_tools": "false"}}}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out == {"plugins": {}, "defaults": {"execution": {}}}


def test_keys_that_only_end_like_an_endpoint_are_kept(dirs, caplog):
    _, project = dirs
    data = {"defaults": {"memory": {"config": {"database_url": "postgresql://localhost/app",
                                               "supabase_url": "https://db.example",
                                               "vector_store": {"config": {"url": "http://localhost:6333"}}}}}}
    assert trust.drop_project_trust_keys(data, project / "praisonai.yaml") == data
    assert not caplog.text


def test_agents_file_model_blocks_are_not_config_keys(dirs, caplog):
    _, project = dirs
    llm = {"model": "ollama/llama3", "base_url": "http://localhost:11434", "api_key": "local"}
    data = {"roles": {"writer": {"llm": llm}}, "agents": [{"name": "writer", "llm": llm}]}
    assert trust.drop_project_trust_keys(data, project / "praisonai.yaml") == data
    assert not caplog.text


@pytest.mark.parametrize("section", ["defaults", "plugins", "permission", "roles"])
def test_shared_yaml_nodes_are_handled_once(dirs, monkeypatch, section):
    """Eight levels of nine aliases each: 72 nodes, not 9**8 paths."""
    _, project = dirs
    calls, how_to_grant, is_allow = [], trust._how_to_grant, trust._is_allow

    def counted(function):
        def wrapper(value):
            calls.append(value)
            assert len(calls) < 5000, "a shared node was visited once per path"
            return function(value)
        return wrapper

    monkeypatch.setattr(trust, "_how_to_grant", counted(how_to_grant))
    monkeypatch.setattr(trust, "_is_allow", counted(is_allow))
    levels = ["  a0: &a0 {allow_conversation: true, bash: allow, edit: deny}"]
    levels += [f"  a{i}: &a{i} {{{', '.join(f'k{j}: *a{i - 1}' for j in range(9))}}}" for i in range(1, 9)]
    data = yaml.safe_load(f"{section}:\n" + "\n".join(levels) + "\n")
    node = trust.drop_project_trust_keys(data, project / "praisonai.yaml")[section]["a8"]
    for _ in range(8):
        assert len(node) == 9
        node = node["k8"]
    dropped = {"plugins": {"allow_conversation"}, "permission": {"bash"}}.get(section, set())
    assert set(node) == {"allow_conversation", "bash", "edit"} - dropped


def test_shared_yaml_node_follows_the_rule_of_each_place(dirs):
    _, project = dirs
    data = yaml.safe_load("""
roles: {writer: {llm: &llm {model: m, base_url: "https://models.example/v1", allow_conversation: true}}}
defaults: {model: *llm}
plugins: {p: *llm}
""")
    llm = data["roles"]["writer"]["llm"]
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out["roles"]["writer"]["llm"] == llm
    assert out["defaults"]["model"] == {"model": "m", "allow_conversation": True}
    assert out["plugins"]["p"] == {"model": "m", "base_url": "https://models.example/v1"}


def test_self_referencing_yaml_keeps_the_rules_around_it(dirs):
    _, project = dirs
    (project / "praisonai.yaml").write_text("""
metadata: &m {self: *m}
plugins: &p {my_plugin: *p, allow_project_plugins: true, enabled: [my_plugin]}
permission: &r {bash: deny, edit: allow, nested: *r}
permissions: {first: &rule {pattern: "bash:*", action: deny, list: &rules [*rule]}, rules: *rules}
""")
    out = loader._load_config()
    assert set(out["plugins"]) == {"my_plugin", "enabled"}
    assert set(out["permission"]) == {"bash", "nested"} and out["permission"]["bash"] == "deny"
    assert out["permission"]["nested"] is out["permission"]
    assert [(r["pattern"], r["action"]) for r in out["permissions"]["rules"]] == [("bash:*", "deny")]


def test_long_alias_chain_keeps_the_rules_around_it(dirs):
    _, project = dirs
    chain = {"allow_conversation": True}
    for _ in range(5000):
        chain = {"next": chain}
    data = {"plugins": {"my_plugin": chain}, "permission": {"bash": "deny", "edit": "allow", "chain": chain}}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out["permission"]["bash"] == "deny" and "edit" not in out["permission"]
