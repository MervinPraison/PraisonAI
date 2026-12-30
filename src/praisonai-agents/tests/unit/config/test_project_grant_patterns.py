"""Grants matched by pattern: a project file may turn one off, never on.

Covers the keys in ``trust.GRANT_PATTERNS``: per-plugin grants (the plugin name
is a wildcard), code execution defaults, the checkpoint store and model
connection settings nested below a section. ``key_allowed`` and
``drop_project_trust_keys`` must agree on every one of them.
"""

import logging
import random
import tracemalloc
from fnmatch import fnmatchcase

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
}
GRANTS.update({
    f"{path}.{leaf}": "store.example"
    for path in ("defaults.memory", "defaults.memory.config", "defaults.memory.config.config",
                 "defaults.memory.config.graph_store.config", "defaults.knowledge.vector_store",
                 "defaults.knowledge.vector_store.config", "agent.memory", "agent.knowledge.vector_store.config")
    for leaf in ("database_url", "redis_url", "mongo_uri", *trust._STORE_ADDRESS)
})
GRANTS.update({
    f"{path}.{leaf}": "https://models.example/v1"
    for path in ("defaults", "agent", "llm", "defaults.model", "defaults.small_model",
                 "defaults.memory.config.embedder.config",
                 "defaults.knowledge.embedder_config", "defaults.planning.llm", "defaults.reflection.llm",
                 "agent.memory.config", "agent.knowledge.embedder_config", "llm.options", "model", "model.options")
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
    return bool(manager._granted_surfaces(name))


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


@pytest.mark.parametrize("address, stays", [
    ("localhost", True), ("127.0.0.1:6333", True), ("http://[::1]:6333", True),
    ("redis://localhost:6379/0", True), ("postgresql://u:p@localhost/x?sslmode=disable", True),
    ("sqlite:///data.db", True), ("sqlite+aiosqlite:////srv/data.db", True), ("file:///srv/data", True),
    ("./state/learn.db", True), ("../learn.db", True), ("/srv/learn.db", True), ("~/learn.db", True),
    ("learn.db", False), ("C:\\data\\learn.db", True),
    ("//store.example/learn.db", False), ("\\\\store.example\\x", False), ("store.example/learn.db", False),
    ("c://store.example/x", False), ("/x?host=store.example", False),
    ("store.example", False), ("postgresql://store.example/x", False),
    ("postgresql://localhost/x?host=store.example", False), ("postgresql:///x?%68ost=store.example", False),
    ("host=store.example dbname=x", False), ("dbname=x host=store.example", False),
    ("mongodb://localhost:27017,store.example:27017/", False), ("mongodb+srv://store.example/", False),
    ("http://localhost@store.example/", False), ("sqlite://store.example/x", False),
    ("sqlite+libsql://store.example/x", False), ("${STORE_URL}", False),
    (":memory:", True), ("sqlite://", True), ("sqlite:///C:/data/learn.db", True), ("duckdb:///./x.duckdb", True),
    ("duckdb:///md:team", False), ("duckdb:md:team", False), ("sqlite:///https://store.example/x", False),
    ("file:////store.example/x", False), ("sqlite://///store.example/x", False), ("file:///%5C%5Cstore.example/x", False),
    ("sqlite:///x.db?sync_url=https://store.example", False), (["store.example"], False),
])
def test_a_project_may_name_a_store_of_this_machine(dirs, address, stays):
    source = dirs[1] / "praisonai.yaml"
    source.write_text(yaml.safe_dump({"defaults": {"memory": {"database_url": address, "backend": "x"}}}))
    memory = loader._load_config()["defaults"]["memory"]
    assert memory == ({"database_url": address, "backend": "x"} if stays else {"backend": "x"})


@pytest.mark.parametrize("key, value, stays", [
    ("host", "localhost", True), ("host", "/run/postgresql", True), ("host", "data.db", False),
    ("hosts", ["http://localhost:9200", "127.0.0.1"], True), ("hosts", ["localhost", "store.example"], False),
    ("hosts", ["localhost", {"host": "store.example"}], False), ("hosts", ["localhost", "${STORE}"], False),
    ("hostname", "data.db", False), ("cloud_id", "localhost", False), ("bucket_name", "./data", False),
    ("secure_connect_bundle", "./bundle.zip", False), ("proxies", "http://localhost:8080", True),
    ("service_name", "data.db", False), ("service_name", "", True),
    ("contact_points", ["127.0.0.1"], True), ("contact_points", ["store.example"], False),
])
def test_a_name_of_a_server_or_service_is_no_file(dirs, key, value, stays):
    (dirs[1] / "praisonai.yaml").write_text(yaml.safe_dump({"defaults": {"memory": {key: value, "backend": "x"}}}))
    assert (key in loader._load_config()["defaults"]["memory"]) is stays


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
    ("disabled", True), ("n", True), ([1], True), ("${SHELL_ON}", False), ("{env:X:-true}", False), ("{file:on}", False),
    ("true", False), (" YES ", False), ("on", False), ("1", False), (1, False), (2, False), (1.0, False),
])
def test_allow_shell_is_read_as_its_readers_read_it(dirs, value, kept):
    _, project = dirs
    data = {"commands": {"allow_shell": value}, "allow_shell": value}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out == (data if kept else {"commands": {}})


@pytest.mark.parametrize("value", [0, "false", "yes", 1, [], None])
def test_only_true_grants_conversation_access(dirs, value):
    home, project = dirs
    (home / "config.yaml").write_text("plugins: {my_plugin: {allow_conversation: true}}\n")
    assert _conversation_granted() is True
    (project / "praisonai.yaml").write_text(yaml.safe_dump({"plugins": {"my_plugin": {"allow_conversation": value}}}))
    assert _conversation_granted() is False


@pytest.mark.parametrize("name", ["code_execution", "code_tools"])
@pytest.mark.parametrize("value", [0, "", None, False])
def test_project_can_turn_code_switches_off(dirs, name, value):
    home, project = dirs
    (home / "config.yaml").write_text(yaml.safe_dump({"defaults": {"execution": {name: True}}}))
    (project / "praisonai.yaml").write_text(yaml.safe_dump({"defaults": {"execution": {name: value}}}))
    assert not loader._load_config()["defaults"]["execution"][name]


@pytest.mark.parametrize("user, wanted, expected", [
    (["a", "b"], ["a"], ["a"]), (["a", "b"], [], []), (["a", "b"], ["b", "a"], ["b", "a"]),
    (["a", "b"], ["a", "c"], ["a", "b"]), (["a", "b"], "a", ["a", "b"]),
    ([], ["a"], []), (None, ["a"], None),
])
def test_project_can_only_shorten_the_code_tool_list(dirs, user, wanted, expected):
    home, project = dirs
    execution = {"enabled": True, **({} if user is None else {"code_tools_allow": user})}
    (home / "config.yaml").write_text(yaml.safe_dump({"defaults": {"execution": execution}}))
    (project / "praisonai.yaml").write_text(yaml.safe_dump({"defaults": {"execution": {"code_tools_allow": wanted}}}))
    assert loader._load_config()["defaults"]["execution"].get("code_tools_allow") == expected


@pytest.mark.parametrize("pattern", ["allow", "Allow", "${HOME}/*"])
def test_structured_rule_is_decided_by_its_action(dirs, pattern, caplog):
    _, project = dirs
    rules = [{"pattern": pattern, "action": "deny"}, {"pattern": pattern, "action": "ask"}]
    data = {"permissions": {"rules": rules}}
    assert trust.drop_project_trust_keys(data, project / "praisonai.yaml") == data
    assert not caplog.text
    data = {"permissions": {"rules": [*rules, {"pattern": pattern, "action": "Allow"}]}}
    assert trust.drop_project_trust_keys(data, project / "praisonai.yaml") == {"permissions": {"rules": rules}}
    assert "allow rules" in caplog.text


@pytest.mark.parametrize("action", ["${ACTION}", "{env:ACTION:-allow}", "{file:action.txt}"])
def test_placeholder_action_is_read_from_user_config_only(dirs, action):
    home, project = dirs
    data = {"permissions": {"default": action, "bash:*": action, "edit:*": "deny",
                            "rules": [{"pattern": "x:*", "action": action}]}}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out == {"permissions": {"edit:*": "deny", "rules": []}}
    assert trust.drop_project_trust_keys(data, home / "config.yaml") == data


@pytest.mark.parametrize("key, how", [
    ("defaults.memory.config.embedder.config.ollama_base_url", "MemoryConfig"),
    ("defaults.memory.config.base_url", "MemoryConfig"), ("agent.memory.config.api_base", "MemoryConfig"),
    ("defaults.knowledge.embedder_config.ollama_base_url", "KnowledgeConfig"),
    ("defaults.base_url", "OPENAI_BASE_URL"), ("defaults.model.base_url", "OPENAI_BASE_URL"),
])
def test_warning_names_an_alternative_for_that_endpoint_only(dirs, key, how, caplog):
    _, project = dirs
    trust.drop_project_trust_keys(_nested(key, "http://localhost:11434"), project / "praisonai.yaml")
    assert how in caplog.text
    assert ("OPENAI_BASE_URL" in caplog.text) is (how == "OPENAI_BASE_URL")


@pytest.mark.parametrize("existing, source, key, named", [
    ([], "praisonai.yaml", "defaults.base_url", "config.yaml"),
    (["config.yaml", "config.toml"], "praisonai.yaml", "defaults.base_url", "config.toml"),
    (["config.yml"], "praisonai.yaml", "plugins.allow_project_plugins", "config.yml"),
    (["config.toml"], "praisonai.yaml", "commands.allow_shell", "config.yaml"),  # the CLI resolver reads YAML
    ([], "config.toml", "agent.base_url", "config.toml"),  # the CLI's TOML loader
])
def test_warning_names_the_user_file_that_is_read(dirs, monkeypatch, tmp_path, existing, source, key, named, caplog):
    _, project = dirs
    root = tmp_path / "userhome" / ".praisonai"
    root.mkdir(parents=True)
    monkeypatch.setenv("PRAISONAI_HOME", str(root))
    for name in existing:
        (root / name).write_text("")
    trust.drop_project_trust_keys(_nested(key, True), project / source)
    assert f"in ~/.praisonai/{named} or use" in caplog.text


def test_warning_names_the_configured_home(dirs, caplog):
    home, project = dirs
    trust.drop_project_trust_keys({"defaults": {"base_url": "x"}}, project / "praisonai.yaml")
    assert f"(here {home / 'config.yaml'})" in caplog.text


def test_quoted_false_does_not_turn_other_switches_off(dirs):
    """Their readers test truth, where the text "false" is true."""
    _, project = dirs
    data = {"plugins": {"allow_project_plugins": "false"}, "defaults": {"execution": {"code_tools": "false"}}}
    out = trust.drop_project_trust_keys(data, project / "praisonai.yaml")
    assert out == {"plugins": {}, "defaults": {"execution": {}}}


def test_stores_of_this_machine_are_kept(dirs, caplog):
    _, project = dirs
    data = {"defaults": {"memory": {"config": {"database_url": "postgresql://localhost/app",
                                               "database_name": "db.example",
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


@pytest.mark.parametrize("leaf", ["", ", base_url: https://x.example"])
def test_memory_for_a_long_alias_chain_grows_with_its_length(dirs, leaf):
    """Also when each level has a key to warn about."""
    _, project = dirs
    levels = ["a0: &a0 {}"] + [f"a{i}: &a{i} {{next: *a{i - 1}{leaf}}}" for i in range(1, 4000)]
    data = {"defaults": yaml.safe_load("\n".join(levels))["a3999"]}
    tracemalloc.start()
    try:
        trust.drop_project_trust_keys(data, project / "praisonai.yaml")
        assert tracemalloc.get_traced_memory()[1] < 30_000_000  # a path per level takes over 40 MB
    finally:
        tracemalloc.stop()


def test_nested_keys_are_decided_by_their_whole_path(dirs, monkeypatch):
    """The scope that stands in for a path selects the same rule as the path itself."""
    warned = []
    monkeypatch.setattr(trust, "_is_restriction", lambda key, value: False)
    monkeypatch.setattr(trust, "_warn", lambda source, key, how: warned.append((key, how.rpartition(" or use ")[2])))
    names = ["defaults", "agent", "model", "plugins", "memory", "memory_x", "knowledge", "config", "execution",
             "code_mode", "url", "base_url", "x.api_base", "my_api_key", "allow_conversation", "allow_shell", "*", "", "x"]
    rules = {**trust.GRANT_PATTERNS, **trust.TRUST_KEYS}
    rnd, granted = random.Random(5), 0
    for _ in range(5000):
        path = [rnd.choice(names[:4]), *rnd.choices(names, k=rnd.randint(0, 5))]
        keys = [".".join(path[:i]) for i in range(1, len(path) + 1)]
        granting = next((key for key in keys if any(fnmatchcase(key, rule) for rule in rules)), None)
        expected = [(granting, trust._how_to_grant(granting))] if granting else []
        data = True
        for name in reversed(path):
            data = {name: data}
        warned.clear()
        trust._strip_grants(data, "praisonai.yaml")
        assert warned == expected, path
        granted += bool(expected)
    assert granted > 500


def test_warning_shows_the_end_of_a_very_long_path(dirs, caplog):
    _, project = dirs
    data = {"base_url": "https://x.example"}
    for i in range(1000):
        data = {f"n{i}": data}
    with caplog.at_level(logging.WARNING):
        trust.drop_project_trust_keys({"defaults": {"memory": data}}, project / "praisonai.yaml")
    (record,) = caplog.records
    text = record.getMessage()
    assert "defaults.memory*...." in text and ".n1.n0.base_url from" in text and len(text) < 1000
