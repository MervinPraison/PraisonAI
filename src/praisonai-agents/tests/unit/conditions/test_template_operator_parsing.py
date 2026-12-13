"""Regression tests for issue #7570 §3a/§3b.

The condition operator must come from the template, never from substituted
values, and caller-supplied variables must win over built-in providers.
"""
from unittest.mock import MagicMock

import pytest

from praisonaiagents import Task
from praisonaiagents.conditions.evaluator import evaluate_condition
from praisonaiagents.utils.variables import substitute_variables


@pytest.fixture(autouse=True)
def isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class TestOperatorComesFromTemplate:
    def test_contains_with_in_inside_previous_output(self):
        assert evaluate_condition(
            "{{previous_output}} contains success",
            {},
            previous_output="Task completed in 5 seconds: success",
        ) is True

    def test_contains_with_in_inside_variable(self):
        r = "The draft is approved. Nothing in it needs changes."
        assert evaluate_condition("{{r}} contains approved", {"r": r}) is True
        assert evaluate_condition("{{r}} contains rejected", {"r": r}) is False

    def test_equality_operator_inside_value_is_ignored(self):
        assert evaluate_condition("{{r}} != rejected", {"r": "if x == 1 then rejected"}) is True
        assert evaluate_condition("{{r}} == rejected", {"r": "if x == 1 then rejected"}) is False

    def test_in_check_with_operator_inside_value(self):
        assert evaluate_condition("error in {{m}}", {"m": "a > b caused an error"}) is True

    @pytest.mark.parametrize("condition", ["{{message}} contains {{term}}", "{{term}} in {{message}}"])
    def test_membership_with_missing_operand_is_false(self, condition):
        assert evaluate_condition(condition, {"message": "draft approved"}) is False

    def test_task_when_routes_using_the_previous_step_text(self):
        task = Task(description="Handle approval", when="{{previous_output}} contains approved")
        assert task.evaluate_when({"previous_output": "Draft checked in and approved."}) is True
        assert task.evaluate_when({"previous_output": "Draft checked in for review."}) is False

    def test_literal_and_in_string_equality_is_not_compound(self):
        assert evaluate_condition("{{s}} == salt and pepper", {"s": "salt and pepper"}) is True


    @pytest.mark.parametrize(
        "condition, value",
        [
            ("{{s}} == a >= b", "a >= b"),
            ("{{s}} == apples and price > 5", "apples and price > 5"),
            ("{{s}} contains a > b", "value a > b recorded"),
            ("{{s}} contains checked in today", "agent checked in today"),
        ],
    )
    def test_literal_operators_after_the_delimiter(self, condition, value):
        assert evaluate_condition(condition, {"s": value}) is True


class TestTruthyAndCompound:
    def test_zero_is_falsy(self):
        assert evaluate_condition("{{count}}", {"count": 0}) is False
        assert evaluate_condition("{{count}}", {"count": 0.0}) is False
        assert evaluate_condition("{{count}}", {"count": 3}) is True

    @pytest.mark.parametrize("condition", ["{{a}} > 5 and {{b}} < 3", "{{a}} != x and {{b}} == y"])
    def test_compound_condition_warns_and_fails_safe(self, monkeypatch, condition):
        from praisonaiagents.conditions import evaluator

        warned = MagicMock()
        monkeypatch.setattr(evaluator.logger, "warning", warned)
        assert evaluate_condition(condition, {"a": 9, "b": 1}) is False
        assert warned.called and "Compound" in warned.call_args[0][0]


class TestExplicitVariablesBeatProviders:
    def test_caller_variables_override_builtins(self):
        out = substitute_variables(
            "Report for {{year}}/{{month}} on {{date}} id={{uuid}}",
            {"year": 1999, "month": "March", "date": "1999-03-01", "uuid": "order-42"},
        )
        assert out == "Report for 1999/March on 1999-03-01 id=order-42"

    def test_providers_still_fill_unset_names(self):
        out = substitute_variables("{{uuid}} {{missing}} {{u.name}}", {"u": {"name": "Ann"}})
        assert "{{uuid}}" not in out
        assert out.endswith(" {{missing}} Ann")
