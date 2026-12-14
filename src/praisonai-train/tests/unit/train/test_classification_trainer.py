"""task: classification: column/label mapping, metrics, routing, and one tiny
real training run (skipped without torch/transformers/peft)."""
import json

import pytest

from praisonai_train.train import tasks
from praisonai_train.train.classification import trainer as clf
from praisonai_train.train.eval_metrics import classification_metrics, prf
from praisonai_train.train.llm.launch import trainer_invocation


def test_task_names_route_to_the_classification_trainer():
    for name in ("classification", "classifier", "text_classification",
                 "Sequence-Classification"):
        assert tasks.spec_for(name).trainer == "praisonai_train.train.classification.trainer"
    assert not tasks.spec_for("classifier").needs_unsloth
    assert tasks.spec_for("classifier").extra == "classification"
    assert trainer_invocation({"task": "classification", "model_name": "m"}) == [
        "-m", "praisonai_train.train.classification.trainer", "train"]


def test_columns_found_by_alias_or_named():
    assert clf.resolve_columns(["sentence", "class"]) == {"text": "sentence", "label": "class"}
    assert clf.resolve_columns(["sentence1", "sentence2", "label"]) == {
        "text": "sentence1", "text_pair": "sentence2", "label": "label"}
    assert clf.resolve_columns(["body", "y"], {"text_column": "body", "label_column": "y"}) == {
        "text": "body", "label": "y"}
    with pytest.raises(ValueError, match="label"):
        clf.resolve_columns(["text", "score"])


def test_string_labels_sorted_and_encoded():
    names = clf.label_names(["pos", "neg", "pos", "neutral"])
    assert names == ["neg", "neutral", "pos"]
    assert clf.encode_labels(["pos", "neg"], names) == [2, 0]
    assert clf.label_names([2, 10, 1]) == ["1", "2", "10"]  # numbers sort as numbers
    assert clf.label_names(["a", "b"], given=["b", "a"]) == ["b", "a"]
    with pytest.raises(ValueError, match="not one of the labels"):
        clf.encode_labels(["x"], ["a", "b"])
    with pytest.raises(ValueError, match="multi_label"):
        clf.label_names([["a"], ["b"]])
    with pytest.raises(ValueError, match="no label"):
        clf.label_names(["a", None])


def test_multi_label_names_and_multi_hot():
    names = clf.label_names([["sports", "news"], ["tech"], []], multi_label=True)
    assert names == ["news", "sports", "tech"]
    assert clf.encode_labels([["sports", "news"], ["tech"], []], names, True) == [
        [1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    hot = [[0, 1, 1], [1, 0, 0]]
    assert clf.label_names(hot, multi_label=True) == ["0", "1", "2"]
    assert clf.encode_labels(hot, ["a", "b", "c"], True) == [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="positions"):
        clf.encode_labels(hot, ["a", "b"], True)


def test_decode_argmax_and_threshold():
    assert clf.decode([[0.1, 2.0], [3.0, -1.0]], ["a", "b"]) == ["b", "a"]
    assert clf.decode([[0.1, -0.1, -1000.0]], ["a", "b", "c"], True, 0.5) == [["a"]]
    assert clf.decode([[0.1, -0.1]], ["a", "b"], True, 0.6) == [[]]
    assert clf.targets([[1.0, 0.0, 1.0]], ["a", "b", "c"], True) == [["a", "c"]]


def test_config_defaults_and_validation():
    t = clf.ClassificationTrainer(config={"model": "m", "dataset": "d"})
    assert t.config["model_name"] == "m" and t.config["multi_label"] is False
    assert t.config["threshold"] == 0.5 and t.config["save_method"] == "merged"
    with pytest.raises(ValueError, match="threshold"):
        clf.ClassificationTrainer(config={"model_name": "m", "dataset": "d", "threshold": 1})
    with pytest.raises(ValueError, match="save_method"):
        clf.ClassificationTrainer(config={"model_name": "m", "dataset": "d",
                                          "save_method": "gguf"})
    with pytest.raises(ValueError, match="load_dataset first"):
        t.load_model()


def test_prf_and_classification_metrics():
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)
    assert prf(2, 1, 1) == pytest.approx((2 / 3, 2 / 3, 2 / 3))
    m = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["a"] == {"precision": 0.5, "recall": 1.0,
                                   "f1": pytest.approx(0.666667), "support": 1}
    assert m["per_class"]["b"]["f1"] == pytest.approx(0.8)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2, abs=1e-6)
    # a class never predicted nor present still counts in the macro average
    m = classification_metrics(["a"], ["a"], labels=["a", "b"])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 0.5
    # multi-label: exact-set accuracy, per-class over each label decision
    m = classification_metrics([["x", "y"], ["x"]], [["x", "y"], ["y"]])
    assert m["accuracy"] == 0.5 and m["per_class"]["y"]["recall"] == 0.5
    with pytest.raises(ValueError):
        classification_metrics(["a"], [])


# --- one tiny real run: random 2-layer BERT built locally (no network) --------

def _tiny_bert(tmp_path, transformers):
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = [f"w{i}" for i in range(40)]
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64)
    base = tmp_path / "base"
    transformers.BertModel(cfg).save_pretrained(base)
    fast.save_pretrained(base)
    return base


def _separable_rows(n=120):
    """Class from the words used: w0-w9 'red', w10-w19 'green', w20-w29 'blue'."""
    import random
    rng = random.Random(0)
    names = ["red", "green", "blue"]
    rows = []
    for i in range(n):
        c = i % 3
        rows.append({"sentence": " ".join(f"w{c * 10 + rng.randrange(10)}" for _ in range(5)),
                     "category": names[c]})
    return rows


@pytest.mark.parametrize("lora_r", [0, 4])
def test_tiny_real_training_run_learns_and_reloads(tmp_path, monkeypatch, lora_r):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    if lora_r:
        pytest.importorskip("peft")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base = _tiny_bert(tmp_path, transformers)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _separable_rows()))
    out = tmp_path / "out"
    t = clf.ClassificationTrainer(config={
        "model_name": str(base), "dataset": str(data), "use_unsloth": False,
        "num_train_epochs": 15, "per_device_train_batch_size": 16, "eval_size": 0.25,
        "learning_rate": 1e-2 if lora_r else 3e-3, "warmup_ratio": 0.0, "max_seq_length": 16,
        "output_dir": str(out), "lora_r": lora_r, "logging_steps": 50})
    report = t.train()
    assert report["labels"] == ["blue", "green", "red"]
    assert report["train_rows"] == 90 and report["eval_rows"] == 30
    assert set(report["base"]["per_class"]) == {"blue", "green", "red"}
    assert report["tuned"]["accuracy"] >= 0.9, report["tuned"]
    assert report["tuned"]["macro_f1"] > report["base"]["macro_f1"]
    saved = json.loads((out / "final" / "eval.json").read_text())
    assert saved["tuned"]["accuracy"] == report["tuned"]["accuracy"]
    # The saved folder is a plain classifier with the label names in its config.
    model = transformers.AutoModelForSequenceClassification.from_pretrained(out / "final")
    assert model.config.id2label == {0: "blue", 1: "green", 2: "red"}
    pipe = transformers.pipeline("text-classification", model=str(out / "final"),
                                 tokenizer=str(out / "final"))
    probes = ["w3 w5 w1 w2 w7", "w13 w15 w11 w12 w17", "w23 w25 w21 w22 w27"]
    reloaded = [p["label"] for p in pipe(probes)]
    assert reloaded == t.predict(probes)  # saved (merged) model == the trained one
    assert reloaded == ["red", "green", "blue"]


def test_tiny_real_multi_label_pair_run(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base = _tiny_bert(tmp_path, transformers)
    rows = [{"text": f"w{i % 10}", "text_pair": f"w{10 + i % 10}",
             "labels": [int(i % 10 < 5), int(i % 2 == 0)]} for i in range(80)]
    data = tmp_path / "m.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    t = clf.ClassificationTrainer(config={
        "model_name": str(base), "dataset": str(data), "use_unsloth": False,
        "multi_label": True, "labels": ["low", "even"], "max_steps": 3,
        "per_device_train_batch_size": 8, "eval_size": 0.25, "max_seq_length": 16,
        "output_dir": str(tmp_path / "out")})
    report = t.train()
    assert report["multi_label"] and report["labels"] == ["low", "even"]
    assert {"accuracy", "macro_f1", "micro_f1"} <= set(report["tuned"])
    cfg = json.loads((tmp_path / "out" / "final" / "config.json").read_text())
    assert cfg["problem_type"] == "multi_label_classification"
    assert isinstance(t.predict(["w1"], ["w11"])[0], list)


def test_tiny_decoder_llm_without_pad_token_gets_one(tmp_path, monkeypatch):
    """A decoder LLM (random tiny Llama) with no pad token: set to EOS, and the
    config's pad_token_id too, so batched scoring picks each row's last token."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    vocab = {t: i for i, t in enumerate(["<unk>", "</s>"] + [f"w{i}" for i in range(40)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",
                                                eos_token="</s>")
    assert fast.pad_token is None
    base = tmp_path / "llm"
    transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        eos_token_id=1)).save_pretrained(base)
    fast.save_pretrained(base)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _separable_rows(60)))
    t = clf.ClassificationTrainer(config={
        "model_name": str(base), "dataset": str(data), "use_unsloth": False,
        "max_steps": 2, "per_device_train_batch_size": 8, "eval_size": 0.2,
        "max_seq_length": 16, "lora_r": 4, "output_dir": str(tmp_path / "out")})
    report = t.train()
    assert t.tokenizer.pad_token == "</s>" and t.model.config.pad_token_id == 1
    assert "accuracy" in report["base"] and "accuracy" in report["tuned"]
    assert t.predict(["w1 w2", "w21"])[0] in ("red", "green", "blue")


def test_killed_mid_training_resumes_from_its_checkpoint(tmp_path, monkeypatch, capsys):
    """A crash at step 5 of 8 (checkpoints every 2): the rerun of the same config
    does not repeat the base eval, resumes training from checkpoint-4, and a run
    that already finished only returns its report."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base = _tiny_bert(tmp_path, transformers)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _separable_rows()))
    out = tmp_path / "out"
    cfg = {"model_name": str(base), "dataset": str(data), "use_unsloth": False,
           "max_steps": 8, "save_steps": 2, "per_device_train_batch_size": 8,
           "eval_size": 0.25, "max_seq_length": 16, "output_dir": str(out)}
    evals, steps = [], []
    real_eval, real_step = clf.ClassificationTrainer.evaluate, transformers.Trainer.training_step
    monkeypatch.setattr(clf.ClassificationTrainer, "evaluate",
                        lambda self, ds: evals.append(1) or real_eval(self, ds))

    def crashing_step(self, *a, **kw):
        steps.append(1)
        if len(steps) == 5:
            raise KeyboardInterrupt("killed")
        return real_step(self, *a, **kw)

    monkeypatch.setattr(transformers.Trainer, "training_step", crashing_step)
    with pytest.raises(KeyboardInterrupt):
        clf.ClassificationTrainer(config=cfg).train()
    assert len(evals) == 1  # the base eval
    state = json.loads((out / "timeline.json").read_text())
    assert state["stages"]["train"]["status"] == "failed"

    monkeypatch.setattr(transformers.Trainer, "training_step", real_step)
    steps.clear()
    capsys.readouterr()
    report = clf.ClassificationTrainer(config=cfg).train()
    assert "checkpoint-4" in capsys.readouterr().out
    assert report["train"]["global_step"] == 8
    assert len(evals) == 2  # only the tuned eval was added
    assert report["base"] == state["stages"]["base_eval"]["result"]
    assert (out / "final" / "eval.json").exists()

    evals.clear()
    assert clf.ClassificationTrainer(config=cfg).train() == report and not evals


@pytest.mark.parametrize("was_training", [True, False])
def test_predict_logits_restores_model_mode_after_error(monkeypatch, was_training):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))

    class Model:
        training = was_training

        def parameters(self):
            yield SimpleNamespace(device="cpu")

        def eval(self):
            self.training = False

        def train(self, mode):
            self.training = mode

    def failing_tokenizer(*args, **kwargs):
        raise RuntimeError("tokenizer failed")

    trainer = clf.ClassificationTrainer(config={"model": "m", "dataset": "d"})
    trainer.model, trainer.tokenizer = Model(), failing_tokenizer
    with pytest.raises(RuntimeError, match="tokenizer failed"):
        trainer.predict_logits(["a sentence"])
    assert trainer.model.training == was_training


def test_predict_logits_rejects_unaligned_text_pairs():
    trainer = clf.ClassificationTrainer(config={"model": "m", "dataset": "d"})
    with pytest.raises(ValueError, match="same number"):
        trainer.predict_logits(["first", "second"], ["only one pair"])


@pytest.mark.parametrize("logits", [[0.0], [1.0, 2.0, 0.0]])
@pytest.mark.parametrize("multi_label", [False, True])
def test_decode_refuses_inconsistent_label_and_output_dimensions(logits, multi_label):
    with pytest.raises(ValueError, match="row 1.*expected 2"):
        clf.decode([logits], ["negative", "positive"], multi_label=multi_label)
