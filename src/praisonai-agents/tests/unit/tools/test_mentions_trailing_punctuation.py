"""Prefixed @file:/@doc:/@rule: mentions ignore trailing sentence punctuation."""

from types import SimpleNamespace

from praisonaiagents.memory.rules_manager import RulesManager
from praisonaiagents.tools.mentions import MentionsParser


def test_file_mention_followed_by_punctuation_inlines_the_file(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)

    for prompt in (
        "Explain @file:app.py.",
        "Explain @file:app.py, then refactor it",
        "Review this (@file:app.py)",
    ):
        context, cleaned = parser.process(prompt)
        assert "print('hi')" in context, prompt
        assert "[File not found]" not in context, prompt
        assert "@file:" not in cleaned, prompt


def test_file_mention_keeps_the_punctuation_in_the_prompt(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)

    _, cleaned = parser.process("Compare @file:app.py, and summarise.")
    assert cleaned == "Compare , and summarise."


def test_file_mention_without_punctuation_is_unchanged(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)

    context, cleaned = parser.process("Explain @file:app.py please")
    assert "# File: app.py" in context
    assert cleaned == "Explain please"


def test_punctuation_only_file_mention_is_not_resolved(tmp_path):
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)

    context, cleaned = parser.process("Done @file:.")
    assert context == ""
    assert cleaned == "Done ."


class _Docs:
    """Stands in for DocsManager and records the names asked for."""

    def __init__(self, names):
        self.names = set(names)
        self.asked = []

    def get_doc(self, name):
        self.asked.append(name)
        if name not in self.names:
            return None
        return SimpleNamespace(name=name, content=f"{name} content")


def test_doc_and_rule_mentions_drop_trailing_punctuation(tmp_path):
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)
    docs = _Docs({"guide"})
    parser._docs_manager = docs
    # Only the name handed to the rule lookup is under test here.
    rule_names = []
    parser._process_rule_mention = lambda name: (
        rule_names.append(name) or f"# Rule: {name}"
    )

    context, cleaned = parser.process("Follow @rule:style, and see @doc:guide.")
    assert docs.asked[-1] == "guide"
    assert rule_names == ["style"]
    assert "guide content" in context and "# Rule: style" in context
    assert cleaned == "Follow , and see ."


def test_file_punctuation_survives_a_following_web_mention(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)
    monkeypatch.setattr(parser, "_process_web_mention", lambda q: f"# Web: {q}")

    _, cleaned = parser.process("Search @web:python @file:a.py.")
    assert cleaned == "Search ."


def test_file_named_with_trailing_punctuation_is_still_read(tmp_path):
    (tmp_path / "report)").write_text("exact\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)

    context, cleaned = parser.process("Summarise @file:report)")
    assert "exact" in context
    assert cleaned == "Summarise"


def test_file_mention_inside_a_url_mention_is_removed_with_it(tmp_path, monkeypatch):
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)
    monkeypatch.setattr(parser, "_process_url_mention", lambda u: f"# URL: {u}")

    _, cleaned = parser.process("Read @url:https://example.com/@file:a.py")
    assert "@url:" not in cleaned and "@file:" not in cleaned
    assert cleaned == "Read"


def test_doc_named_with_trailing_punctuation_is_still_found(tmp_path):
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)
    parser._docs_manager = _Docs({"report)"})

    context, cleaned = parser.process("Summarise @doc:report)")
    assert "report) content" in context
    assert cleaned == "Summarise"


def test_symlink_loop_does_not_stop_the_other_mentions(tmp_path):
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)

    context, cleaned = parser.process("Check @file:loop/app.py. and @file:a.py")
    assert "x = 1" in context
    assert cleaned == "Check . and"


def test_rule_names_with_punctuation_prefer_the_exact_rule(tmp_path):
    parser = MentionsParser(workspace_path=str(tmp_path), max_file_chars=0)
    rules = RulesManager(
        workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global")
    )
    rules.create_rule(name="style", content="Use the plain rule.", activation="manual")
    rules.create_rule(
        name="style)", content="Use the exact rule.", activation="manual"
    )
    parser._rules_manager = rules

    exact_context, exact_cleaned = parser.process("Follow @rule:style)")
    assert "Use the exact rule." in exact_context
    assert exact_cleaned == "Follow"

    plain_context, plain_cleaned = parser.process("Follow @rule:style, please")
    assert "Use the plain rule." in plain_context
    assert plain_cleaned == "Follow , please"
