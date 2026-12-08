"""eval_metrics: the pure, dependency-free scoring shared by every eval path."""
import json
import subprocess
import sys

import pytest

from praisonai_train.train import eval_metrics as m


class TestText:

    def test_exact_match_ignores_only_outer_whitespace(self):
        assert m.exact_match(" 42.10\n", "42.10")
        assert not m.exact_match("42.1", "42.10")
        assert not m.exact_match("Paris", "paris")

    def test_normalized_match_drops_case_punctuation_and_spacing(self):
        assert m.normalized_exact_match("The  total is: 42!", "the total is 42")
        assert not m.normalized_exact_match("$42", "42")  # symbols are kept
        assert m.normalized_exact_match("Ünïcode, OK.", "ünïcode ok")
        assert not m.normalized_exact_match("42", "43")

    def test_non_string_values_compare_as_json(self):
        assert m.exact_match({"b": 1, "a": 2}, '{"a": 2, "b": 1}')
        assert m.exact_match(None, "")


class TestEditDistance:

    @pytest.mark.parametrize("a,b,d", [
        ("", "", 0), ("abc", "", 3), ("", "abc", 3), ("kitten", "sitting", 3),
        ("flaw", "lawn", 2), ("same", "same", 0), ("ab", "ba", 2),
    ])
    def test_levenshtein(self, a, b, d):
        assert m.edit_distance(a, b) == d
        assert m.edit_distance(b, a) == d

    def test_cer_single_pair(self):
        assert m.char_error_rate("kitten", "sitting") == pytest.approx(3 / 7)
        assert m.char_error_rate("abc", "abc") == 0.0

    def test_cer_empty_reference_is_bounded(self):
        assert m.char_error_rate("", "") == 0.0
        assert m.char_error_rate("anything", "") == 1.0


class TestJson:

    def test_parse_accepts_a_fence(self):
        assert m.parse_json('```json\n{"a": 1}\n```') == (True, {"a": 1})
        assert m.parse_json("```\n[1, 2]\n```") == (True, [1, 2])
        assert m.parse_json('{"a": 1') == (False, None)
        assert m.parse_json(None) == (False, None)

    def test_flatten_nested_paths(self):
        assert m.flatten_fields({"a": {"b": 1}, "c": [2, {"d": 3}], "e": {}}) == {
            "a.b": 1, "c.0": 2, "c.1.d": 3, "e": {}}
        assert m.flatten_fields(5) == {"$": 5}

    def test_field_matches_is_per_reference_leaf(self):
        hits = m.field_matches({"total": 42.0, "vendor": "ACME", "extra": 1},
                               {"total": 42, "vendor": "Acme", "date": "2026-01-01"})
        assert hits == {"total": True, "vendor": False, "date": False}

    def test_bool_is_not_one(self):
        assert m.field_matches({"x": 1}, {"x": True}) == {"x": False}


class TestCompute:

    def test_text_targets(self):
        out = m.compute_metrics(["Paris", "berlin.", "Rome"], ["Paris", "Berlin", "Madrid"])
        assert out["n"] == 3
        assert out["exact_match"] == pytest.approx(1 / 3, abs=1e-6)
        assert out["normalized_exact_match"] == pytest.approx(2 / 3, abs=1e-6)
        # corpus CER: (0 + 2 + 6) / (5 + 6 + 6)
        assert out["cer"] == pytest.approx(8 / 17, abs=1e-6)
        assert "json_valid" not in out

    def test_json_targets(self):
        refs = ['{"total": 42, "vendor": "ACME"}', '{"total": 7, "vendor": "Bolt"}',
                {"total": 1, "vendor": "Cog"}]
        preds = ['```json\n{"total": 42, "vendor": "ACME"}\n```',
                 '{"total": 8, "vendor": "Bolt"}', "not json"]
        out = m.compute_metrics(preds, refs)
        assert out["json_valid"] == pytest.approx(2 / 3, abs=1e-6)
        assert out["json_exact"] == pytest.approx(1 / 3, abs=1e-6)
        assert out["per_field"] == {"total": pytest.approx(1 / 3, abs=1e-6),
                                    "vendor": pytest.approx(2 / 3, abs=1e-6)}
        assert out["field_accuracy"] == pytest.approx(3 / 6, abs=1e-6)

    def test_mixed_targets_are_not_json(self):
        out = m.compute_metrics(["{}", "x"], ['{"a": 1}', "plain"])
        assert "json_valid" not in out

    def test_empty_and_mismatched(self):
        assert m.compute_metrics([], []) == {"n": 0}
        with pytest.raises(ValueError):
            m.compute_metrics(["a"], [])

    def test_all_empty_references(self):
        out = m.compute_metrics(["", "x"], ["", ""])
        assert out["cer"] == pytest.approx(0.5)

    def test_compare_and_report(self):
        base = m.compute_metrics(["x", "y"], ["a", "b"])
        tuned = m.compute_metrics(["a", "b"], ["a", "b"])
        delta = m.compare_metrics(base, tuned)
        assert delta["exact_match"] == 1.0 and delta["cer"] == -1.0
        text = m.format_report(tuned, base)
        assert "exact_match" in text and "+1.0000" in text and "base" in text
        assert "base" not in m.format_report(tuned).splitlines()[1]
        json.dumps(tuned)  # serialisable for eval.json


def test_module_imports_nothing_heavy():
    """Reusable by the text-LLM eval command on a box without the ML stack."""
    code = ("import sys, praisonai_train.train.eval_metrics; "
            "bad = [n for n in ('torch', 'transformers', 'unsloth', 'numpy') if n in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
