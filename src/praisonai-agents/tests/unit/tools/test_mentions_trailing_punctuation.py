"""Prefixed @file:/@doc:/@rule: mentions ignore trailing sentence punctuation."""

from praisonaiagents.tools.mentions import MentionsParser


def test_file_mention_followed_by_punctuation_inlines_the_file(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path))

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
    parser = MentionsParser(workspace_path=str(tmp_path))

    _, cleaned = parser.process("Compare @file:app.py, and summarise.")
    assert cleaned == "Compare , and summarise."


def test_file_mention_without_punctuation_is_unchanged(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    parser = MentionsParser(workspace_path=str(tmp_path))

    context, cleaned = parser.process("Explain @file:app.py please")
    assert "# File: app.py" in context
    assert cleaned == "Explain please"


def test_punctuation_only_file_mention_is_not_resolved(tmp_path):
    parser = MentionsParser(workspace_path=str(tmp_path))

    context, cleaned = parser.process("Done @file:.")
    assert context == ""
    assert cleaned == "Done ."


class _Named:
    def __init__(self, name):
        self.name = name
        self.content = f"{name} content"


class _Lookup:
    """Stands in for DocsManager / RulesManager and records the names asked for."""

    def __init__(self):
        self.asked = []

    def _get(self, name):
        self.asked.append(name)
        return _Named(name)

    get_doc = get_rule = get_rule_by_name = _get


def test_doc_and_rule_mentions_drop_trailing_punctuation(tmp_path):
    parser = MentionsParser(workspace_path=str(tmp_path))
    docs, rules = _Lookup(), _Lookup()
    parser._docs_manager = docs
    parser._rules_manager = rules

    context, cleaned = parser.process("Follow @rule:style, and see @doc:guide.")
    assert docs.asked == ["guide"]
    assert rules.asked == ["style"]
    assert "guide content" in context and "style content" in context
    assert cleaned == "Follow , and see ."
