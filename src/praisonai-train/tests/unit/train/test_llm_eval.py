"""`praisonai-train eval`: base vs tuned quality on held-out rows, no GPU."""

import json

import pytest

from praisonai_train.train.llm import eval as ev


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
    with pytest.raises(ValueError):
        ev.heldout_indices(3, 1.0, 1)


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
    cfg["val_split_ratio"] = "0.25"  # The trainer accepts a quoted fraction.
    ex, source, warnings = ev.eval_examples(cfg, n=10)
    assert len(ex) == 2 and "candidate validation split" in source
    assert "unverified" in warnings[0]
    ex, _, _ = ev.eval_examples({}, n=3, data=str(data), reader=lambda name, **k: [
        {"prompt": "p", "response": "r"}, {"prompt": "p"}, {"prompt": "p2", "response": "r2"}])
    assert [e["reference"] for e in ex] == ["r", "r2"]


def test_eval_seed_does_not_replace_training_split_seed():
    rows = [{"prompt": f"q{i}", "response": f"a{i}"} for i in range(10)]
    config = {"dataset": [{"name": "fixture"}], "val_split_ratio": 0.2, "seed": 3407}

    examples, source, warnings = ev.eval_examples(config, seed=1, reader=lambda *a, **kw: rows)

    assert [row["reference"] for row in examples] == ["a5", "a8"]
    assert "seed=3407" in source and "candidate validation split" in source
    assert "unverified" in warnings[0]


def test_eval_uses_training_rows_when_validation_ratio_is_quoted_zero():
    rows = [{"prompt": "q", "response": "a"}]
    config = {"dataset": [{"name": "fixture"}], "val_split_ratio": "0"}

    examples, source, warnings = ev.eval_examples(config, reader=lambda *a, **kw: rows)

    assert examples[0]["reference"] == "a"
    assert "last 1" in source and "No val_split_ratio" in warnings[0]


@pytest.mark.parametrize("data", [None, "external"])
def test_eval_reports_training_overlap_for_explicit_split(data):
    config = {"dataset": [{"name": "fixture"}], "val_split_ratio": 0.2}

    def read_fixture(name, *, split, **kwargs):
        assert split == "train"
        return [{"prompt": "q", "response": "a"}]

    examples, source, warnings = ev.eval_examples(config, data=data, split="train", reader=read_fixture)

    assert examples[0]["reference"] == "a"
    assert "train" in source and "unverified" in warnings[0]


@pytest.mark.parametrize("limit", [0, 1])
def test_read_rows_streams_capped_local_jsonl(tmp_path, monkeypatch, limit):
    import io

    path = tmp_path / "records.jsonl"
    path.touch()

    class CappedJSONL(io.StringIO):
        yielded = 0

        def read(self, *args, **kwargs):
            raise AssertionError("A line-oriented dataset must be streamed")

        def __next__(self):
            if self.yielded >= (2 if limit else 0):
                raise AssertionError("Read beyond the requested nonblank rows")
            self.yielded += 1
            return super().__next__()

    stream = CappedJSONL('\n{"x": 1}\n{"x": 2}\n')
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: stream)

    assert ev.read_rows(path, limit=limit) == [{"x": 1}][:limit]
    assert stream.closed


def test_read_rows_keeps_legacy_array_in_jsonl(tmp_path):
    path = tmp_path / "legacy.jsonl"
    path.write_text('\n[\n{"x": 1},\n{"x": 2}\n]\n')

    assert ev.read_rows(path, limit=1) == [{"x": 1}]


def test_read_rows_json_list_and_jsonl(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([{"x": 1}, {"x": 2}]))
    (tmp_path / "b.jsonl").write_text('{"x": 1}\n\n{"x": 2}\n')
    (tmp_path / "c.json").write_text('{"x": 1}\n{"x": 2}\n')
    for name in ("a.json", "b.jsonl", "c.json"):
        assert ev.read_rows(str(tmp_path / name)) == [{"x": 1}, {"x": 2}]


@pytest.mark.parametrize("data", [{"id": 1}, "context", None, [], [{"id": 1}]])
def test_single_json_record_can_contain_a_data_field(tmp_path, data):
    row = {"instruction": "Describe the data", "output": "answer", "data": data}
    path = tmp_path / "record.json"
    path.write_text(json.dumps(row))

    assert ev.read_rows(path) == [row]


def test_eval_examples_preserves_renamed_record_with_list_metadata(tmp_path):
    path = tmp_path / "renamed.json"
    path.write_text(json.dumps({"q": "Question", "a": "Answer", "data": [{"id": 1}]}))
    config = {"dataset": [{"name": str(path), "rename": {"q": "prompt", "a": "response"}}]}

    examples, _, _ = ev.eval_examples(config)

    assert examples == [{"messages": [{"role": "user", "content": "Question"}],
                         "reference": "Answer"}]


def test_json_data_list_wrapper_is_preserved(tmp_path):
    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps({"data": [{"x": 1}, {"x": 2}], "source": "fixture"}))

    assert ev.read_rows(path, limit=1) == [{"x": 1}]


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
    assert res["scores"][1]["exact_match"] == 0.0 and res["scores"][0]["token_f1"] == 1.0
    ev.evaluate(examples[:1], gen, max_new_tokens=7)
    assert budgets[-1] == 7


def test_text_eval_scores_json_rows_of_a_mixed_set_and_pools_list_items():
    ref = json.dumps({"label": "x", "tags": ["a", "b"]})
    examples = [{"messages": [{"role": "user", "content": "q"}], "reference": r}
                for r in (ref, ref, "hello")]
    outs = iter([ref, json.dumps({"label": "y", "tags": ["a", "c"]}), "hello"])
    agg = ev.evaluate(examples, lambda m, k: next(outs))["aggregate"]
    assert agg["json_rows"] == 2 and agg["json_valid"] == 1.0 and agg["json_exact"] == 0.5
    assert agg["per_field"] == {"label": 0.5, "tags.*": 0.75}
    assert agg["exact_match"] == pytest.approx(2 / 3, abs=1e-6)


def test_strict_json_counts_a_fenced_answer_as_invalid():
    examples = [{"messages": [{"role": "user", "content": "q"}], "reference": '{"a": 1}'}]
    fenced = lambda m, k: '```json\n{"a": 1}\n```'  # noqa: E731
    assert ev.evaluate(examples, fenced)["aggregate"]["json_valid"] == 1.0
    assert ev.evaluate(examples, fenced, allow_fence=False)["aggregate"]["json_valid"] == 0.0


def test_base_vs_tuned_report():
    examples = [{"messages": [{"role": "user", "content": "q" * 900}],
                 "reference": '{"label": "a"}'}]
    results = {"base": ev.evaluate(examples, lambda m, k: "not json"),
               "tuned": ev.evaluate(examples, lambda m, k: '{"label": "a"}')}
    report = ev.build_report(examples, results, source="s")
    assert report["models"]["base"]["json_valid"] == 0.0
    assert report["models"]["tuned"]["json_valid"] == 1.0
    assert report["change"]["json_valid"] == 1.0 and report["change"]["cer"] < 0
    row = report["rows"][0]
    assert row["prompt"].endswith("[+400 chars]") and row["tuned"]["exact_match"] == 1.0
    json.dumps(report)
    text = ev.format_report(report["models"])
    assert "base" in text.splitlines()[1]
    line = next(l for l in text.splitlines() if l.startswith("json_valid"))
    assert line.split()[1:] == ["0.0000", "1.0000", "+1.0000"]
    field = next(l for l in text.splitlines() if l.strip().startswith("label"))
    assert field.split()[1:] == ["0.0000", "1.0000", "+1.0000"]
    assert "base" not in ev.format_report({"tuned": report["models"]["tuned"]}).splitlines()[1]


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


@pytest.mark.parametrize("base_source", ["config", "adapter"])
def test_eval_cli_runs_base_then_tuned_and_writes_json(tmp_path, monkeypatch, base_source):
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
    config = {"load_in_8bit": True, "dataset": [{"name": "unused"}]}
    if base_source == "config":
        config["model_name"] = "org/base"
    else:
        (tuned / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}))
    cfg.write_text(yaml.safe_dump(config))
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
    assert report["models"]["base"]["normalized_exact_match"] == 0.0
    assert report["models"]["tuned"]["normalized_exact_match"] == 1.0
    assert report["rows"][0]["tuned"]["output"] == "paris."
    assert "unverified" in report["warnings"][0] and "unverified" in res.output
    assert "Eval on 3 rows" in res.output
    assert "normalized_exact_match" in res.output and "+1.0000" in res.output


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
            "--sample", "--seed", "--max-new-tokens", "--strict-json"} <= opts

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


@pytest.mark.parametrize("base_source", ["inferred", "path_alias"])
def test_eval_cli_rejects_tuned_model_as_base(tmp_path, monkeypatch, base_source):
    import yaml
    from typer.testing import CliRunner
    from praisonai_train.cli.app import app
    from praisonai_train.cli.commands import evaluate

    tuned = tmp_path / "merged"
    tuned.mkdir()
    (tuned / "config.json").write_text("{}")
    config = {}
    if base_source == "path_alias":
        config["model_name"] = str(tuned / ".." / tuned.name)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps({"prompt": "q", "response": "a"}))
    loads = []

    def load_generator(config, weights, *, base):
        loads.append(weights)
        return lambda messages, budget: "a", lambda text: 1, lambda: None

    monkeypatch.setattr(evaluate, "load_generator", load_generator)
    out = tmp_path / "eval.json"
    result = CliRunner().invoke(app, ["eval", "--base", "-c", str(cfg), "-d", str(tuned),
                                     "--data", str(data), "--out", str(out)])

    assert result.exit_code == 1, result.output
    assert "distinct from the tuned model" in result.output
    assert not loads and not out.exists()


def test_eval_cli_strict_json_flag(tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner
    from praisonai_train.cli.app import app
    import praisonai_train.train.llm.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "TrainModel", FakeTM)
    tuned = tmp_path / "m"
    tuned.mkdir()
    FakeTM.loads, FakeTM.templated = [], []
    FakeTM.answers = {str(tuned): '```json\n{"a": 1}\n```'}
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"prompt": "q", "response": '{"a": 1}'}))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "org/base"}))
    valid = {}
    for flag in ([], ["--strict-json"]):
        out = tmp_path / f"e{len(flag)}.json"
        res = CliRunner().invoke(app, ["eval", "-c", str(cfg), "-d", str(tuned), "--data",
                                       str(data), "--out", str(out), *flag])
        assert res.exit_code == 0, res.output
        valid[bool(flag)] = json.loads(out.read_text())["models"]["tuned"]["json_valid"]
    assert valid == {False: 1.0, True: 0.0}
