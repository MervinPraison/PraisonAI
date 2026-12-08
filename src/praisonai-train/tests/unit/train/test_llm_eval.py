"""`praisonai-train eval`: base vs tuned quality on held-out rows, no GPU."""

import json

import pytest

from praisonai_train.train.llm import eval as ev


# --- metrics -----------------------------------------------------------------
def test_exact_and_normalised_match():
    assert ev.exact_match(" Paris \n", "Paris") == 1.0
    assert ev.exact_match("paris", "Paris") == 0.0
    assert ev.normalised_exact_match("paris!!", "  Paris.") == 1.0
    assert ev.normalised_exact_match("", "") == 1.0
    # NFKC + casefold: full-width letters and German sharp s match.
    assert ev.normalised_exact_match("ＳＴＲＡＳＳＥ", "straße") == 1.0


def test_char_error_rate_edges():
    assert ev.char_error_rate("", "") == 0.0
    assert ev.char_error_rate("x", "") == 1.0
    assert ev.char_error_rate("", "abcd") == 1.0
    assert ev.char_error_rate("abcd", "abcd") == 0.0
    assert ev.char_error_rate("abXd", "abcd") == pytest.approx(0.25)
    # Unicode counts per character, not per byte: one Tamil letter swapped.
    assert ev.char_error_rate("வணக்கம்", "வணக்கம") == pytest.approx(1 / 6)
    # Longer than the reference: can exceed 1.
    assert ev.char_error_rate("abcdef", "ab") == pytest.approx(2.0)


def test_edit_distance():
    assert ev.edit_distance("kitten", "sitting") == 3
    assert ev.edit_distance("", "abc") == 3
    assert ev.edit_distance("abc", "") == 3


def test_token_f1():
    assert ev.token_f1("", "") == 1.0
    assert ev.token_f1("a", "") == 0.0
    assert ev.token_f1("", "a") == 0.0
    assert ev.token_f1("The cat sat.", "the cat SAT") == 1.0
    # 2 shared of 3 predicted and 4 reference tokens: P=2/3, R=1/2.
    assert ev.token_f1("cat sat down", "the cat sat here") == pytest.approx(4 / 7)
    # Repeats only count as often as the reference has them.
    assert ev.token_f1("a a a", "a") == pytest.approx(0.5)


def test_json_scores_nested_and_invalid():
    ref = json.dumps({"intent": "refund", "slots": {"order": "A1", "items": [1, 2]}})
    good = json.dumps({"slots": {"items": [1, 2], "order": "A1"}, "intent": "refund"})
    partial = json.dumps({"intent": "refund", "slots": {"order": "B9", "items": [1]}})
    s = ev.json_scores(good, ref)
    assert s["json_valid"] == 1.0 and s["json_exact"] == 1.0 and all(s["fields"].values())
    s = ev.json_scores(partial, ref)
    assert s["json_valid"] == 1.0 and s["json_exact"] == 0.0
    assert s["fields"] == {"intent": True, "slots.order": False,
                           "slots.items[0]": True, "slots.items[1]": False}
    s = ev.json_scores('```json\n{"intent": "refund"}\n```', ref)
    assert s["json_valid"] == 0.0 and not any(s["fields"].values())
    # Not a JSON reference: no JSON scores at all.
    assert ev.json_scores("{}", "plain text") is None
    assert ev.json_scores("1", "42") is None
    assert ev.flatten_json({"a": {}, "b": []}) == {"a": {}, "b": []}


def test_aggregate_field_table_and_empty():
    assert ev.aggregate([])["exact_match"] is None
    ref = json.dumps({"label": "x", "tags": ["a", "b"]})
    rows = [ev.score_row(ref, ref),
            ev.score_row(json.dumps({"label": "y", "tags": ["a", "c"]}), ref),
            ev.score_row("hello", "hello")]
    agg = ev.aggregate(rows)
    assert agg["n"] == 3 and agg["json_rows"] == 2
    assert agg["json_valid"] == 1.0 and agg["json_exact"] == 0.5
    assert agg["fields"]["label"] == {"correct": 1, "total": 2, "accuracy": 0.5}
    assert agg["fields"]["tags[]"] == {"correct": 3, "total": 4, "accuracy": 0.75}
    assert agg["field_accuracy"] == pytest.approx(4 / 6)
    assert agg["exact_match"] == pytest.approx(2 / 3)


# --- rows -> prompt / reference -----------------------------------------------
def test_split_messages_row_uses_last_assistant_turn():
    row = {"messages": [{"role": "system", "content": "S"},
                        {"role": "user", "content": "q1"},
                        {"role": "assistant", "content": "a1"},
                        {"role": "user", "content": "q2"},
                        {"role": "assistant", "content": "a2"}]}
    ex = ev.split_example(row, system="ignored: row has one")
    assert ex["reference"] == "a2"
    assert [t["content"] for t in ex["messages"]] == ["S", "q1", "a1", "q2"]


def test_split_sharegpt_alpaca_and_prompt_response_rows():
    share = {"conversations": [{"from": "human", "value": "hi"},
                               {"from": "gpt", "value": "hello"}]}
    assert ev.split_example(share) == {
        "messages": [{"role": "user", "content": "hi"}], "reference": "hello"}
    alpaca = {"instruction": "Add", "input": "2 2", "output": "4"}
    assert ev.split_example(alpaca, system="S") == {
        "messages": [{"role": "system", "content": "S"},
                     {"role": "user", "content": "Add\nInput: 2 2"}], "reference": "4"}
    for key in ("response", "completion"):
        ex = ev.split_example({"prompt": "Q", key: "A"})
        assert ex == {"messages": [{"role": "user", "content": "Q"}], "reference": "A"}
    assert ev.split_example({"prompt": "Q"}) is None
    assert ev.split_example({"messages": [{"role": "assistant", "content": "x"}]}) is None
    assert ev.split_example({"text": "raw corpus"}) is None


def test_trainer_formats_alpaca_through_the_shared_helper():
    from praisonai_train.train.llm.trainer import formatting_prompts_func

    seen = []

    class Tok:
        def apply_chat_template(self, convo, **kw):
            seen.append(convo)
            return "x"

    formatting_prompts_func({"instruction": ["Add"], "input": [""], "output": ["4"]}, Tok())
    assert seen[0] == ev.split_example({"instruction": "Add", "input": "", "output": "4"})[
        "messages"] + [{"role": "assistant", "content": "4"}]


# --- held-out selection -------------------------------------------------------
def test_select_rows_tail_sample_and_split_are_deterministic():
    rows = list(range(20))
    assert ev.select_rows(rows, 3)[0] == [17, 18, 19]
    assert ev.select_rows(rows, 3, tail=False)[0] == [0, 1, 2]
    a = ev.select_rows(rows, 5, sample=True, seed=1)[0]
    assert a == ev.select_rows(rows, 5, sample=True, seed=1)[0] and a == sorted(a)
    assert a != ev.select_rows(rows, 5, sample=True, seed=2)[0]
    held = ev.select_rows(rows, 50, val_split_ratio=0.2, seed=3407)[0]
    # Pinned from datasets 5.2: Dataset.train_test_split(test_size=0.2, seed=3407)
    # on 20 rows puts these in "test", in this order.
    assert held == [4, 13, 5, 0]
    with pytest.raises(ValueError):
        ev.heldout_indices(3, 3, 1)


def test_heldout_indices_match_datasets_train_test_split():
    datasets = pytest.importorskip("datasets")
    ds = datasets.Dataset.from_dict({"i": list(range(37))})
    want = ds.train_test_split(test_size=0.15, seed=3407)["test"]["i"]
    assert ev.heldout_indices(37, 0.15, 3407) == want
    assert ev._permutation(37, 7) == ds.shuffle(seed=7)["i"]


def test_eval_examples_reads_config_like_training(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"q": f"q{i}", "a": f"a{i}"}) for i in range(10)))
    cfg = {"dataset": [{"name": str(data), "rename": {"q": "prompt", "a": "response"},
                        "num_samples": 8}]}
    ex, source, warnings = ev.eval_examples(cfg, n=2)
    assert [e["reference"] for e in ex] == ["a6", "a7"]
    assert "TRAINING data" in warnings[0] and "last 2" in source
    cfg["val_split_ratio"] = 0.25
    ex, source, warnings = ev.eval_examples(cfg, n=10)
    assert len(ex) == 2 and not warnings and "held-out split" in source
    ex, _, _ = ev.eval_examples({}, n=3, data=str(data), reader=lambda name, **k: [
        {"prompt": "p", "response": "r"}, {"prompt": "p"}, {"prompt": "p2", "response": "r2"}])
    assert [e["reference"] for e in ex] == ["r", "r2"]


def test_read_rows_json_list_and_jsonl(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([{"x": 1}, {"x": 2}]))
    (tmp_path / "b.jsonl").write_text('{"x": 1}\n\n{"x": 2}\n')
    (tmp_path / "c.json").write_text('{"x": 1}\n{"x": 2}\n')
    for name in ("a.json", "b.jsonl", "c.json"):
        assert ev.read_rows(str(tmp_path / name)) == [{"x": 1}, {"x": 2}]


# --- running and reporting ----------------------------------------------------
def test_evaluate_with_a_fake_generator_and_errors():
    examples = [{"messages": [{"role": "user", "content": "q"}], "reference": "yes"},
                {"messages": [{"role": "user", "content": "boom"}], "reference": "no"}]
    budgets = []

    def gen(messages, max_new_tokens):
        budgets.append(max_new_tokens)
        if messages[-1]["content"] == "boom":
            raise RuntimeError("too long")
        return "yes"

    res = ev.evaluate(examples, gen, count_tokens=lambda t: 10)
    assert budgets == [36, 36]
    assert res["aggregate"]["exact_match"] == 0.5 and res["aggregate"]["errors"] == 1
    assert res["errors"][0]["row"] == 1 and "too long" in res["errors"][0]["error"]
    ev.evaluate(examples[:1], gen, max_new_tokens=7)
    assert budgets[-1] == 7


def test_base_vs_tuned_report():
    examples = [{"messages": [{"role": "user", "content": "q" * 900}],
                 "reference": '{"label": "a"}'}]
    results = {"base": ev.evaluate(examples, lambda m, k: "not json"),
               "tuned": ev.evaluate(examples, lambda m, k: '{"label": "a"}')}
    report = ev.build_report(examples, results, source="s")
    assert report["models"]["base"]["json_valid"] == 0.0
    assert report["models"]["tuned"]["json_valid"] == 1.0
    row = report["rows"][0]
    assert row["prompt"].endswith("[+400 chars]") and row["tuned"]["exact_match"] == 1.0
    text = ev.format_report(report["models"])
    assert "base ->  tuned" in text
    line = next(l for l in text.splitlines() if "valid JSON" in l)
    assert "0.000 ->  1.000" in line and "+1.000  better" in line
    cer = next(l for l in text.splitlines() if "char error rate" in l)
    assert "better" in cer and "-" in cer.split("(")[-1]
    assert "label" in text and "0/1 0.00 -> 1/1 1.00" in text


# --- CLI ----------------------------------------------------------------------
class FakeTM:
    loads = []
    templated = []
    answers = {}

    @classmethod
    def for_export(cls, cfg):
        tm = cls()
        tm.config = dict(cfg)
        return tm

    def load_model(self):
        FakeTM.loads.append(dict(self.config))
        return "model", "tok"

    def attach_loaded(self, model, tok):
        class Tok:
            def encode(self, text, add_special_tokens=False):
                return list(text)
        self.model, self.hf_tokenizer = model, Tok()
        return self

    def prepare_for_inference(self):
        return self

    def use_training_template(self):
        FakeTM.templated.append(self.config["final_model_dir"])
        return self

    def generate_text(self, messages, max_new_tokens=256, temperature=0.7):
        assert temperature == 0.0
        FakeTM.loads[-1].setdefault("budgets", []).append(max_new_tokens)
        return FakeTM.answers[self.config["final_model_dir"]]


def test_eval_cli_runs_base_then_tuned_and_writes_json(tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner
    from praisonai_train.cli.app import app
    import praisonai_train.train.llm.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "TrainModel", FakeTM)
    FakeTM.loads, FakeTM.answers, FakeTM.templated = [], {}, []
    data = tmp_path / "held.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [
        {"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "Paris"}]})
        for i in range(5)))
    tuned = tmp_path / "lora"
    tuned.mkdir()
    FakeTM.answers = {"org/base": "London", str(tuned): "paris."}
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "org/base", "load_in_8bit": True,
                                   "dataset": [{"name": "unused"}]}))
    out = tmp_path / "eval.json"
    res = CliRunner().invoke(app, ["eval", "-c", str(cfg), "-d", str(tuned), "--base",
                                   "--data", str(data), "-n", "3", "--system", "Be brief",
                                   "--max-new-tokens", "9", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert [l["final_model_dir"] for l in FakeTM.loads] == ["org/base", str(tuned)]
    # Only the base gets the training chat template put on; the tuned folder has it.
    assert FakeTM.templated == ["org/base"]
    assert FakeTM.loads[0]["load_in_8bit"] is True and "load_in_4bit" not in FakeTM.loads[0]
    assert all(l["budgets"] == [9, 9, 9] for l in FakeTM.loads)
    report = json.loads(out.read_text())
    assert report["n"] == 3 and report["base_model"] == "org/base"
    assert report["models"]["base"]["normalised_exact_match"] == 0.0
    assert report["models"]["tuned"]["normalised_exact_match"] == 1.0
    assert report["rows"][0]["tuned"]["output"] == "paris."
    assert "normalised exact match" in res.output and "better" in res.output


def test_eval_cli_tuned_only_defaults_and_options(tmp_path, monkeypatch):
    import yaml
    import typer
    from typer.testing import CliRunner
    from praisonai_train.cli.commands.train import app
    import praisonai_train.train.llm.trainer as trainer_mod
    import praisonai_train.cli.commands.evaluate  # noqa: F401  registers eval

    cmd = typer.main.get_command(app).commands["eval"]
    opts = {o for p in cmd.params for o in getattr(p, "opts", [])}
    assert {"-c", "-d", "--base", "--data", "--split", "-n", "--system", "--out",
            "--sample", "--seed", "--max-new-tokens"} <= opts

    monkeypatch.setattr(trainer_mod, "TrainModel", FakeTM)
    FakeTM.loads, FakeTM.templated = [], []
    tuned = tmp_path / "out_model"
    tuned.mkdir()
    FakeTM.answers = {str(tuned): "4"}
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"instruction": f"{i}+0", "output": str(i)})
                              for i in range(6)))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "org/base", "final_model_dir": str(tuned),
                                   "dataset": [{"name": str(data)}]}))
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["eval", "-c", str(cfg), "-n", "2"])
    assert res.exit_code == 0, res.output
    assert len(FakeTM.loads) == 1 and FakeTM.loads[0]["final_model_dir"] == str(tuned)
    assert FakeTM.templated == []
    # Budget from the reference: 1 token -> floor 32.
    assert FakeTM.loads[0]["budgets"] == [32, 32]
    report = json.loads((tmp_path / "eval.json").read_text())
    assert list(report["models"]) == ["tuned"] and report["models"]["tuned"]["exact_match"] == 0.5
    assert "TRAINING data" in res.output


def test_eval_cli_missing_model_dir_fails(tmp_path):
    import yaml
    from typer.testing import CliRunner
    from praisonai_train.cli.app import app
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "x"}))
    res = CliRunner().invoke(app, ["eval", "-c", str(cfg), "-d", str(tmp_path / "nope")])
    assert res.exit_code == 1
