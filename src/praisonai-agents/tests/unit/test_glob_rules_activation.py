"""Tests for path-scoped (activation: glob) rule activation during runs.

Covers issue #3134: glob rules must fire when the agent touches matching
files, be deduplicated against always rules, and cost nothing when absent.
"""

import textwrap

import pytest

from praisonaiagents.memory.rules_manager import Rule, RulesManager


def _write_rule(rules_dir, name, activation, body, globs=None):
    frontmatter = ["---", f"activation: {activation}"]
    if globs:
        globs_str = ", ".join(f'"{g}"' for g in globs)
        frontmatter.append(f"globs: [{globs_str}]")
    frontmatter.append("---")
    (rules_dir / f"{name}.md").write_text(
        "\n".join(frontmatter) + "\n\n" + body, encoding="utf-8"
    )


class TestMatchesFile:
    def test_bare_filename_matches_recursive_glob(self):
        rule = Rule(name="python", content="x", activation="glob", globs=["**/*.py"])
        assert rule.matches_file("foo.py")
        assert rule.matches_file("src/main.py")
        assert rule.matches_file("a/b/c.py")

    def test_directory_scoped_glob_ignores_other_directories(self):
        rule = Rule(name="src", content="x", activation="glob", globs=["src/**/*.py"])
        assert not rule.matches_file("tests/test_x.py")
        assert not rule.matches_file("docs/conf.py")
        assert not rule.matches_file("lib/src_utils.py")
        assert not rule.matches_file("docs/src/example.py")

    def test_directory_scoped_glob_matches_its_directory(self):
        rule = Rule(name="src", content="x", activation="glob", globs=["src/**/*.py"])
        assert rule.matches_file("src/main.py")
        assert rule.matches_file("src/a/b/c.py")
        assert rule.matches_file("/repo/src/main.py")
        assert rule.matches_file("src\\pkg\\mod.py")
        # Path-less references keep activating recursive globs.
        assert rule.matches_file("main.py")

    def test_recursive_glob_keeps_character_classes(self):
        rule = Rule(name="ab", content="x", activation="glob", globs=["src/**/[ab].py"])
        assert rule.matches_file("src/a.py")
        assert rule.matches_file("src/x/b.py")
        assert not rule.matches_file("src/c.py")
        assert not rule.matches_file("tests/a.py")
        neg = Rule(name="not-ab", content="x", activation="glob", globs=["src/**/[!ab].py"])
        assert neg.matches_file("src/c.py")
        assert not neg.matches_file("src/a.py")

    def test_recursive_glob_with_reversed_range_does_not_raise(self):
        empty = Rule(name="empty", content="x", activation="glob", globs=["src/**/[z-a].py"])
        assert not empty.matches_file("src/a.py")
        assert not empty.matches_file("tests/a.py")
        anything = Rule(name="any", content="x", activation="glob", globs=["src/**/[!z-a].py"])
        assert anything.matches_file("src/a.py")
        assert not anything.matches_file("tests/a.py")

    def test_recursive_glob_star_stays_within_a_segment(self):
        rule = Rule(name="tests", content="x", activation="glob", globs=["src/**/test_*.py"])
        assert rule.matches_file("src/a/test_x.py")
        assert not rule.matches_file("src/a/test_x/y.py")

    def test_recursive_glob_folds_case_where_fnmatch_does(self, monkeypatch):
        import praisonaiagents.memory.rules_manager as rules_manager

        # Windows' normcase folds case, so fnmatch matches case-insensitively.
        monkeypatch.setattr(rules_manager.os.path, "normcase", lambda p: p.lower())
        rule = Rule(name="src", content="x", activation="glob", globs=["src/**/*.py"])
        assert rule.matches_file("C:/repo/SRC/main.PY")
        assert not rule.matches_file("C:/repo/TESTS/main.PY")

    def test_recursive_glob_with_windows_separators(self):
        rule = Rule(name="src", content="x", activation="glob", globs=[r"src\**\*.py"])
        assert rule.matches_file(r"src\pkg\mod.py")
        assert rule.matches_file("src/pkg/mod.py")
        assert not rule.matches_file(r"tests\mod.py")

    def test_recursive_glob_classes_match_any_character_but_slash(self):
        rule = Rule(name="any", content="x", activation="glob", globs=["src/**/[!z-a].py"])
        assert rule.matches_file("src/pkg/\n.py")
        assert not rule.matches_file("src/pkg//.py")

    def test_recursive_glob_keeps_slashes_inside_classes(self):
        rule = Rule(name="cls", content="x", activation="glob", globs=["src/**/[!/]foo.py"])
        assert rule.matches_file("src/afoo.py")
        assert rule.matches_file("src/pkg/afoo.py")
        assert not rule.matches_file("tests/afoo.py")
        other = Rule(name="cls", content="x", activation="glob", globs=["src/**/[a/b].py"])
        assert other.matches_file("src/pkg/a.py")
        assert not other.matches_file("src/pkg/c.py")

    def test_double_star_inside_a_segment_keeps_fnmatch_matching(self):
        rule = Rule(name="py", content="x", activation="glob", globs=["src/**.py"])
        assert rule.matches_file("src/pkg/main.py")
        assert not rule.matches_file("tests/main.py")
        affix = Rule(name="affix", content="x", activation="glob", globs=["src/prefix**suffix.py"])
        assert affix.matches_file("src/prefix/a/suffix.py")
        mixed = Rule(name="mixed", content="x", activation="glob", globs=["src/**/test_**.py"])
        assert mixed.matches_file("src/test_a.py")
        assert mixed.matches_file("/repo/src/pkg/test_a.py")
        assert not mixed.matches_file("tests/test_a.py")

    def test_repeated_recursive_segments_stay_linear(self):
        deep = "/".join(["d"] * 40) + "/other.py"
        for pattern in ("**/" * 8 + "missing.py", "**/a/" * 8 + "missing.py"):
            rule = Rule(name="deep", content="x", activation="glob", globs=[pattern])
            assert not rule.matches_file(deep)
            assert not rule.matches_file("a/" * 40 + "other.py")
        rule = Rule(name="deep", content="x", activation="glob", globs=["**/a/" * 3 + "x.py"])
        assert rule.matches_file("a/a/a/x.py")
        assert rule.matches_file("q/a/r/a/a/x.py")
        assert not rule.matches_file("a/a/x.py")

    def test_non_matching_extension(self):
        rule = Rule(name="python", content="x", activation="glob", globs=["**/*.py"])
        assert not rule.matches_file("foo.js")

    def test_always_matches_anything(self):
        rule = Rule(name="root", content="x", activation="always")
        assert rule.matches_file("anything.txt")

    def test_manual_never_matches(self):
        rule = Rule(name="sec", content="x", activation="manual")
        assert not rule.matches_file("foo.py")


class TestGlobRulesForPaths:
    def _manager(self, tmp_path):
        rules_dir = tmp_path / ".praisonai" / "rules"
        rules_dir.mkdir(parents=True)
        _write_rule(rules_dir, "python", "glob", "Use type hints.", globs=["**/*.py"])
        _write_rule(rules_dir, "root", "always", "Always follow this.")
        return RulesManager(workspace_path=str(tmp_path))

    def test_glob_rule_selected_only_for_matching_path(self, tmp_path):
        mgr = self._manager(tmp_path)
        matched = mgr.get_glob_rules_for_paths(["foo.py"])
        assert [r.name for r in matched] == ["python"]

        assert mgr.get_glob_rules_for_paths(["foo.js"]) == []

    def test_scoped_globs_know_the_workspace_root(self, tmp_path):
        rules_dir = tmp_path / ".praisonai" / "rules"
        rules_dir.mkdir(parents=True)
        _write_rule(rules_dir, "src", "glob", "Use type hints.", globs=["src/**/*.py"])
        mgr = RulesManager(
            workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global")
        )

        for matching in ("src/main.py", "./src/main.py", str(tmp_path / "src/main.py"), "main.py"):
            assert [r.name for r in mgr.get_glob_rules_for_paths([matching])] == ["src"]
            assert [r.name for r in mgr.get_active_rules(matching)] == ["src"]

        for other in (
            "docs/src/example.py",
            "./main.py",
            str(tmp_path / "main.py"),
            str(tmp_path / "docs/src/example.py"),
            str(tmp_path / "src/../docs/example.py"),
        ):
            assert mgr.get_glob_rules_for_paths([other]) == []
            assert mgr.get_active_rules(other) == []

    def test_exclude_names_dedupes(self, tmp_path):
        mgr = self._manager(tmp_path)
        matched = mgr.get_glob_rules_for_paths(["foo.py"], exclude_names={"python"})
        assert matched == []

    def test_has_glob_rules_gate(self, tmp_path):
        mgr = self._manager(tmp_path)
        assert mgr.has_glob_rules() is True

    def test_has_glob_rules_false_without_glob(self, tmp_path):
        rules_dir = tmp_path / ".praisonai" / "rules"
        rules_dir.mkdir(parents=True)
        _write_rule(rules_dir, "root", "always", "Always follow this.")
        mgr = RulesManager(workspace_path=str(tmp_path))
        assert mgr.has_glob_rules() is False


class TestChatMixinInjection:
    """Verify _build_system_prompt injects glob rules for touched files."""

    def _make_agent(self, tmp_path):
        from praisonaiagents.agent.agent import Agent
        from praisonaiagents.config.feature_configs import RulesConfig

        rules_dir = tmp_path / ".praisonai" / "rules"
        rules_dir.mkdir(parents=True)
        _write_rule(
            rules_dir,
            "python",
            "glob",
            "PYTHON_RULE_MARKER: use type hints.",
            globs=["**/*.py"],
        )
        agent = Agent(
            name="t",
            role="dev",
            goal="help",
            backstory="bg",
            rules=RulesConfig(workspace_path=str(tmp_path)),
            llm="gpt-4o-mini",
        )
        return agent

    def test_glob_rule_absent_without_touched_file(self, tmp_path):
        agent = self._make_agent(tmp_path)
        agent.chat_history = [{"role": "user", "content": "hello there"}]
        prompt = agent._build_system_prompt(tools=None)
        assert "PYTHON_RULE_MARKER" not in prompt

    def test_glob_rule_injected_when_file_touched(self, tmp_path):
        agent = self._make_agent(tmp_path)
        agent.chat_history = [
            {"role": "user", "content": "open foo.py and describe it"}
        ]
        prompt = agent._build_system_prompt(tools=None)
        assert "PYTHON_RULE_MARKER" in prompt

    def test_glob_rule_not_duplicated(self, tmp_path):
        agent = self._make_agent(tmp_path)
        agent.chat_history = [
            {"role": "user", "content": "look at foo.py"},
            {"role": "assistant", "content": "reading src/bar.py now"},
        ]
        prompt = agent._build_system_prompt(tools=None)
        assert prompt.count("PYTHON_RULE_MARKER") == 1

    def test_glob_rule_activates_per_turn_even_when_base_cached(self, tmp_path):
        # First turn touches no file: base prompt is built (and may be cached).
        agent = self._make_agent(tmp_path)
        agent.chat_history = [{"role": "user", "content": "hi"}]
        first = agent._build_system_prompt(tools=None)
        assert "PYTHON_RULE_MARKER" not in first

        # Second turn touches a matching file: the (possibly cached) base prompt
        # must still gain the path-scoped rule dynamically.
        agent.chat_history = [{"role": "user", "content": "open foo.py"}]
        second = agent._build_system_prompt(tools=None)
        assert second.count("PYTHON_RULE_MARKER") == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
