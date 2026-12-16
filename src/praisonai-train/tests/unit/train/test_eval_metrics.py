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


class TestTokenF1:

    def test_edges(self):
        assert m.token_f1("", "") == 1.0
        assert m.token_f1("a", "") == 0.0
        assert m.token_f1("", "a") == 0.0
        assert m.token_f1("The cat sat.", "the cat SAT") == 1.0

    def test_partial_and_repeats(self):
        # 2 shared of 3 predicted and 4 reference words: P=2/3, R=1/2.
        assert m.token_f1("cat sat down", "the cat sat here") == pytest.approx(4 / 7)
        assert m.token_f1("a a a", "a") == pytest.approx(0.5)

    def test_unicode_words(self):
        assert m.token_f1("வணக்கம் உலகம்", "வணக்கம் நண்பா") == pytest.approx(0.5)


class TestJson:

    def test_parse_accepts_a_fence(self):
        assert m.parse_json('```json\n{"a": 1}\n```') == (True, {"a": 1})
        assert m.parse_json("```\n[1, 2]\n```") == (True, [1, 2])
        assert m.parse_json('{"a": 1') == (False, None)
        assert m.parse_json(None) == (False, None)

    def test_strict_mode_rejects_a_fence(self):
        assert m.parse_json('```json\n{"a": 1}\n```', allow_fence=False) == (False, None)
        assert m.parse_json(' {"a": 1} ', allow_fence=False) == (True, {"a": 1})

    def test_flatten_nested_paths(self):
        assert m.flatten_fields({"a": {"b": 1}, "c": [2, {"d": 3}], "e": {}}) == {
            "a.b": 1, "c.0": 2, "c.1.d": 3, "e": {}}
        assert m.flatten_fields(5) == {"$": 5}

    def test_flatten_preserves_literal_keys_and_nested_paths(self):
        assert m.flatten_fields({"a.b": 1, "a": {"b": 2}, r"a\b": 3, "$": 4}) == {
            r"a\.b": 1, "a.b": 2, r"a\\b": 3, r"\$": 4,
        }

    @pytest.mark.parametrize(("prediction", "reference", "path"), [
        ({"a.b": 1}, {"a": {"b": 1}}, "a.b"),
        ({"items": {"0": 1}}, {"items": [1]}, "items.0"),
        ({"$": []}, [], "$"),
    ])
    def test_field_matches_does_not_score_different_structures(self, prediction, reference, path):
        assert m.field_matches(prediction, reference) == {path: False}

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

    @pytest.mark.parametrize(("prediction", "reference", "expected"), [
        ('{"flag": 1}', '{"flag": true}', 0.0),
        ('[{"flag": false}]', '[{"flag": 0}]', 0.0),
        ('{"values": [1.0, true]}', '{"values": [1, true]}', 1.0),
        ('{"a": 1, "b": []}', '{"b": [], "a": 1}', 1.0),
        ('[1, 2]', '[2, 1]', 0.0),
        ('{"a": 1, "b": 2}', '{"a": 1}', 0.0),
    ])
    def test_json_exact_uses_json_value_equality(self, prediction, reference, expected):
        out = m.compute_metrics([prediction], [reference])
        assert out["json_valid"] == 1.0
        assert out["json_exact"] == expected

    def test_mixed_targets_are_not_json(self):
        out = m.compute_metrics(["{}", "x"], ['{"a": 1}', "plain"])
        assert "json_valid" not in out

    def test_json_subset_scores_the_json_rows_of_a_mixed_set(self):
        out = m.compute_metrics(['{"a": 1}', "x", "{}"], ['{"a": 1}', "plain", '{"a": 2}'],
                                json_subset=True)
        assert out["json_rows"] == 2 and out["json_valid"] == 1.0
        assert out["json_exact"] == 0.5 and out["per_field"] == {"a": 0.5}

    def test_strict_fence_option_reaches_compute(self):
        preds, refs = ['```json\n{"a": 1}\n```'], ['{"a": 1}']
        assert m.compute_metrics(preds, refs)["json_valid"] == 1.0
        out = m.compute_metrics(preds, refs, allow_fence=False)
        assert out["json_valid"] == 0.0 and out["field_accuracy"] == 0.0

    def test_group_list_items_pools_positions(self):
        refs = ['{"items": [{"n": "a"}, {"n": "b"}], "t": 1}', '{"items": [{"n": "c"}], "t": 2}']
        preds = ['{"items": [{"n": "a"}, {"n": "x"}], "t": 1}', '{"items": [{"n": "c"}], "t": 3}']
        assert m.compute_metrics(preds, refs)["per_field"] == {
            "items.0.n": 1.0, "items.1.n": 0.0, "t": 0.5}
        assert m.compute_metrics(preds, refs, group_list_items=True)["per_field"] == {
            "items.*.n": pytest.approx(2 / 3, abs=1e-6), "t": 0.5}

    def test_group_list_items_distinguishes_literal_wildcard_keys(self):
        refs = [{"items": [1, 2]}, {"items": {"*": 3}}]
        preds = [{"items": [1, 2]}, {"items": {"*": 9}}]

        out = m.compute_metrics(preds, refs, group_list_items=True)

        assert out["per_field"] == {"items.*": 1.0, r"items.\*": 0.0}

    def test_token_f1_is_reported(self):
        out = m.compute_metrics(["cat sat down", "x"], ["the cat sat here", "x"])
        assert out["token_f1"] == pytest.approx((4 / 7 + 1) / 2, abs=1e-6)

    def test_empty_and_mismatched(self):
        assert m.compute_metrics([], []) == {"n": 0}
        with pytest.raises(ValueError):
            m.compute_metrics(["a"], [])

    def test_all_empty_references(self):
        out = m.compute_metrics(["", "x"], ["", ""])
        assert out["cer"] == pytest.approx(0.5)

    def test_edit_distance_is_shared_between_cer_aggregates(self, monkeypatch):
        calls = []
        edit_distance = m.edit_distance

        def track_distance(prediction, reference):
            calls.append((prediction, reference))
            return edit_distance(prediction, reference)

        monkeypatch.setattr(m, "edit_distance", track_distance)

        out = m.compute_metrics([" kitten ", "x", ""], ["sitting", "", ""])

        assert out["cer"] == pytest.approx(4 / 7, abs=1e-6)
        assert out["mean_cer"] == pytest.approx((3 / 7 + 1) / 3, abs=1e-6)
        assert calls == [("kitten", "sitting"), ("x", ""), ("", "")]

    def test_compare_and_report(self):
        base = m.compute_metrics(["x", "y"], ["a", "b"])
        tuned = m.compute_metrics(["a", "b"], ["a", "b"])
        delta = m.compare_metrics(base, tuned)
        assert delta["exact_match"] == 1.0 and delta["cer"] == -1.0
        text = m.format_report(tuned, base)
        assert "exact_match" in text and "+1.0000" in text and "base" in text
        assert "base" not in m.format_report(tuned).splitlines()[1]
        assert "token_f1" in text
        json.dumps(tuned)  # serialisable for eval.json


def test_report_lists_per_field_scores():
    refs = ['{"total": 1, "vendor": "A"}']
    base = m.compute_metrics(['{"total": 2, "vendor": "A"}'], refs)
    tuned = m.compute_metrics(['{"total": 1, "vendor": "A"}'], refs)
    lines = m.format_report(tuned, base).splitlines()
    total = next(l for l in lines if l.strip().startswith("total"))
    assert total.split()[1:] == ["0.0000", "1.0000", "+1.0000"]


def test_module_imports_nothing_heavy():
    """Reusable by the text-LLM eval command on a box without the ML stack."""
    code = ("import sys, praisonai_train.train.eval_metrics; "
            "bad = [n for n in ('torch', 'transformers', 'unsloth', 'numpy') if n in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.parametrize("prediction", [
    '{"total": NaN}',
    '```json\n{"total": Infinity}\n```',
    '{"total": -Infinity}',
    {"total": [float("inf")]},
])
def test_nonfinite_numbers_do_not_count_as_valid_json(prediction):
    result = m.compute_metrics([prediction], ['{"total": 1}'])
    assert result["json_valid"] == 0
    assert result["json_exact"] == 0
    assert result["field_accuracy"] == 0


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "1e999"])
def test_duplicate_key_cannot_hide_nonfinite_number(literal):
    assert m.parse_json('{"total": ' + literal + ', "total": 1}') == (False, None)


def test_deeply_nested_finite_json_remains_valid():
    depth = 500
    parsed, value = m.parse_json("[" * depth + "1.0" + "]" * depth)
    assert parsed
    assert m.parse_json(value)[0]
