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
