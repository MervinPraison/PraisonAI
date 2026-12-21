"""@rule:name mentions resolve the rule through RulesManager."""

from praisonaiagents.memory.rules_manager import RulesManager
from praisonaiagents.tools.mentions import MentionsParser


def test_rule_mention_inlines_the_named_rule(tmp_path):
    rules = RulesManager(
        workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global")
    )
    rules.create_rule(
        name="style", content="Use four-space indents.", activation="manual"
    )
    parser = MentionsParser(workspace_path=str(tmp_path))
    parser._rules_manager = rules

    context, cleaned = parser.process("Refactor this @rule:style please")

    assert "# Rule: style" in context
    assert "Use four-space indents." in context
    assert cleaned == "Refactor this please"


def test_unknown_rule_mention_reports_not_found(tmp_path):
    rules = RulesManager(
        workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global")
    )
    parser = MentionsParser(workspace_path=str(tmp_path))
    parser._rules_manager = rules

    context, _ = parser.process("Apply @rule:missing")

    assert "# Rule: missing\n[Rule not found]" in context
