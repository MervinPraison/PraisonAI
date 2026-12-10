"""task: decision (unsloth FastDecisionModel + DecisionTrainer): row checks, routing, run flow on fakes."""
import json
import sys
import types

import pytest

from praisonai_train.train import tasks
from praisonai_train.train.decision import trainer as dec
from praisonai_train.train.llm.launch import trainer_invocation

QUESTIONS = {
    "team": {"type": "choice", "instructions": "Which team?",
             "criteria": {"billing": "money", "technical": "bugs"}},
    "refund": {"type": "noul", "instructions": "Asks for a refund?"},
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]},
}


def row(**over):
    base = {"state": "Charged twice, refund please.", "questions": QUESTIONS,
            "gold": {"team": "billing", "refund": True, "urgency": 2}}
    base.update(over)
    return base


def test_task_routes_to_decision_trainer():
    for name in ("decision", "decisions", "decision-model"):
        spec = tasks.spec_for(name)
        assert spec.trainer == "praisonai_train.train.decision.trainer"
        assert spec.needs_unsloth
    assert trainer_invocation({"task": "decision", "model_name": "m"}) == [
        "-m", "praisonai_train.train.decision.trainer", "train"]


class TestRows:
    def test_good_row_kept(self):
        out = dec.check_rows([row()])
        assert out[0]["gold"] == {"team": "billing", "refund": True, "urgency": 2}

    def test_json_string_questions_and_gold_are_parsed(self):
        out = dec.check_rows([row(questions=json.dumps(QUESTIONS),
                                  gold=json.dumps({"team": "technical", "refund": False, "urgency": 0}))])
        assert out[0]["questions"]["team"]["type"] == "choice"
        assert out[0]["gold"]["refund"] is False

    def test_noul_gold_text_true_false_accepted(self):
        out = dec.check_rows([row(gold={"team": "billing", "refund": "true", "urgency": 1})])
        assert out[0]["gold"]["refund"] is True

    def test_choice_gold_must_be_a_criteria_key(self):
        with pytest.raises(ValueError, match=r"row 1.*team.*sales"):
            dec.check_rows([row(gold={"team": "sales", "refund": True, "urgency": 1})])

    def test_score_gold_out_of_range(self):
        with pytest.raises(ValueError, match=r"row 1.*urgency.*3"):
            dec.check_rows([row(gold={"team": "billing", "refund": True, "urgency": 3})])

    def test_score_gold_bool_is_not_a_level(self):
        with pytest.raises(ValueError, match="urgency"):
            dec.check_rows([row(gold={"team": "billing", "refund": True, "urgency": True})])

    def test_missing_gold_for_a_question(self):
        with pytest.raises(ValueError, match=r"row 2.*refund.*no gold"):
            dec.check_rows([row(), row(gold={"team": "billing", "urgency": 1})])

    def test_unknown_question_type(self):
        q = {"x": {"type": "rank", "instructions": "?"}}
        with pytest.raises(ValueError, match="rank"):
            dec.check_rows([{"state": "s", "questions": q, "gold": {"x": 1}}])

    def test_choice_needs_criteria(self):
        q = {"x": {"type": "choice", "instructions": "?"}}
        with pytest.raises(ValueError, match="criteria"):
            dec.check_rows([{"state": "s", "questions": q, "gold": {"x": "a"}}])

    def test_empty_state_refused(self):
        with pytest.raises(ValueError, match="state"):
            dec.check_rows([row(state="  ")])

    def test_shared_questions_from_config_fill_rows_without_them(self):
        r = {"state": "s", "gold": {"team": "billing", "refund": False, "urgency": 0}}
        out = dec.check_rows([r], shared_questions=QUESTIONS)
        assert set(out[0]["questions"]) == {"team", "refund", "urgency"}

    def test_row_without_questions_and_no_shared_set(self):
        with pytest.raises(ValueError, match="questions"):
            dec.check_rows([{"state": "s", "gold": {}}])

    def test_no_rows(self):
        with pytest.raises(ValueError, match="no rows"):
            dec.check_rows([])


class TestConfig:
    def _cfg(self, **over):
        return {"model_name": "unsloth/Qwen3.5-0.8B", "dataset": "d.jsonl", **over}

    def test_defaults(self, tmp_path):
        t = dec.DecisionTaskTrainer(config=self._cfg(output_dir=str(tmp_path)))
        assert t.config["lora_r"] == 16 and t.config["save_method"] == "lora"

    def test_8bit_refused(self, tmp_path):
        with pytest.raises(ValueError, match="load_in_8bit"):
            dec.DecisionTaskTrainer(config=self._cfg(load_in_8bit=True, output_dir=str(tmp_path)))

    def test_bad_save_method(self, tmp_path):
        with pytest.raises(ValueError, match="save_method"):
            dec.DecisionTaskTrainer(config=self._cfg(save_method="gguf", output_dir=str(tmp_path)))

    def test_eval_size_bounds(self, tmp_path):
        with pytest.raises(ValueError, match="eval_size"):
            dec.DecisionTaskTrainer(config=self._cfg(eval_size=1.5, output_dir=str(tmp_path)))

    def test_bad_shared_questions_refused_at_load(self, tmp_path):
        with pytest.raises(ValueError, match="criteria"):
            dec.DecisionTaskTrainer(config=self._cfg(
                questions={"x": {"type": "choice"}}, output_dir=str(tmp_path)))


# -- the run, on a fake unsloth ---------------------------------------------------

class FakeModel:
    def __init__(self, log):
        self.log = log
        self.decision_config = {}

    def save_pretrained(self, path):
        self.log.append(("save", path))

    def save_pretrained_merged(self, path):
        self.log.append(("save_merged", path))


def fake_unsloth(monkeypatch, log, cap):
    class FastDecisionModel:
        @staticmethod
        def from_pretrained(**kw):
            cap["load"] = kw
            return FakeModel(log), "tok"

        @staticmethod
        def get_peft_model(model, **kw):
            cap["peft"] = kw
            return model

        @staticmethod
        def build_dataset(rows, tok, model):
            cap["built"] = list(rows)
            items = [{"row": i, "labels": [0]} for i, _ in enumerate(cap["built"])]
            return items, {"total": len(items), "skipped": 0}

        @staticmethod
        def split_holdout(items, seed=3407, fraction=0.1, **kw):
            cap["fraction"] = fraction
            n = max(1, int(len(items) * fraction))
            return items[n:], items[:n]

        @staticmethod
        def calibrate(model, tok, items):
            log.append("calibrate")
            return {"accuracy": 0.9, "ece": 0.05}

        @staticmethod
        def evaluate(model, tok, items):
            log.append("evaluate")
            return {"accuracy": 0.5 if "trained" not in log else 0.9}

    class DecisionTrainer:
        def __init__(self, **kw):
            cap["trainer"] = kw

        def train(self, **kw):
            log.append("trained")
            self.state = types.SimpleNamespace(global_step=3)

    mod = types.SimpleNamespace(FastDecisionModel=FastDecisionModel, DecisionTrainer=DecisionTrainer,
                                is_bfloat16_supported=lambda: False)
    monkeypatch.setitem(sys.modules, "unsloth", mod)

    class TrainingArguments:  # transformers itself is not needed to see what is passed
        def __init__(self, **kw):
            self.__dict__.update(kw)

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(TrainingArguments=TrainingArguments, PreTrainedTokenizerBase=type("T", (), {})))
    return mod


def test_run_trains_calibrates_on_heldout_saves(tmp_path, monkeypatch):
    pytest.importorskip("datasets")
    log, cap = [], {}
    fake_unsloth(monkeypatch, log, cap)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(row()) for _ in range(10)))
    t = dec.DecisionTaskTrainer(config={
        "model_name": "unsloth/Qwen3.5-0.8B", "dataset": str(data), "output_dir": str(tmp_path / "o"),
        "final_model_dir": str(tmp_path / "f"), "max_steps": 3, "eval_size": 0.2,
        "head_learning_rate": 1e-4, "lora_r": 8})
    t.train()
    assert cap["peft"]["r"] == 8
    assert cap["trainer"]["head_learning_rate"] == 1e-4
    assert cap["trainer"]["args"].max_steps == 3
    assert len(cap["trainer"]["eval_dataset"]) == 2
    i_train, i_cal, i_save = log.index("trained"), log.index("calibrate"), log.index(("save", str(tmp_path / "f")))
    assert i_train < i_cal < i_save
    report = json.loads((tmp_path / "f" / "eval.json").read_text())
    assert report["base"]["accuracy"] == 0.5 and report["tuned"]["accuracy"] == 0.9
    assert report["calibration"]["ece"] == 0.05


def test_bad_row_stops_before_the_model_loads(tmp_path, monkeypatch):
    pytest.importorskip("datasets")
    log, cap = [], {}
    fake_unsloth(monkeypatch, log, cap)
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(row(gold={"team": "nope", "refund": True, "urgency": 1})))
    t = dec.DecisionTaskTrainer(config={"model_name": "m", "dataset": str(data),
                                        "output_dir": str(tmp_path / "o")})
    with pytest.raises(ValueError, match="team"):
        t.train()
    assert "load" not in cap


def test_merged_save(tmp_path, monkeypatch):
    pytest.importorskip("datasets")
    log, cap = [], {}
    fake_unsloth(monkeypatch, log, cap)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(row()) for _ in range(6)))
    t = dec.DecisionTaskTrainer(config={
        "model_name": "m", "dataset": str(data), "output_dir": str(tmp_path / "o"),
        "final_model_dir": str(tmp_path / "f"), "max_steps": 1, "save_method": "merged"})
    t.train()
    assert ("save_merged", str(tmp_path / "f")) in log
