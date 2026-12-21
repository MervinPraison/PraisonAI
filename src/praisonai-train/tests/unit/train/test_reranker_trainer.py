"""task: reranker — column mapping, pair -> labelled rows, negatives, routing,
config errors, and (when sentence-transformers is installed) real tiny runs."""
import json
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest

from praisonai_train.train.llm import launch as launch_mod
from praisonai_train.train.llm.launch import trainer_invocation
from praisonai_train.train.reranker import trainer as rr


def test_columns_found_by_alias_for_labelled_rows_and_pairs():
    assert rr.resolve_columns(["query", "passage", "label"]) == {
        "query": "query", "passage": "passage", "label": "label"}
    assert rr.resolve_columns(["anchor", "positive", "negative"]) == {
        "query": "anchor", "passage": "positive", "negative": "negative"}
    assert rr.resolve_columns(["question", "answer", "id"]) == {
        "query": "question", "passage": "answer"}


def test_explicit_column_wins_and_missing_passage_is_refused():
    assert rr.resolve_columns(["q", "document"], {"query_column": "q"})["query"] == "q"
    with pytest.raises(ValueError, match="passage.*Columns: query, id"):
        rr.resolve_columns(["query", "id"])


def test_pairs_become_positive_and_negative_rows():
    rows = rr.to_labelled_rows([
        {"query": "q1", "passage": "p1", "negative": "n1"},
        {"query": "q2", "passage": "p2", "negative": ["n2", "n3"]},
        {"query": "q3", "passage": "p3"},
    ])
    assert rows == [
        {"query": "q1", "passage": "p1", "label": 1.0},
        {"query": "q1", "passage": "n1", "label": 0.0},
        {"query": "q2", "passage": "p2", "label": 1.0},
        {"query": "q2", "passage": "n2", "label": 0.0},
        {"query": "q2", "passage": "n3", "label": 0.0},
        {"query": "q3", "passage": "p3", "label": 1.0},
    ]


def test_explicit_labels_are_kept():
    rows = rr.to_labelled_rows([{"query": "q", "passage": "p", "label": 0},
                                {"query": "q", "passage": "r", "label": "0.5"}])
    assert [r["label"] for r in rows] == [0.0, 0.5]


@pytest.mark.parametrize("label", ["invalid", "nan", "inf", -0.5, 1.5])
def test_bce_rejects_invalid_labels(label):
    with pytest.raises(ValueError, match="Invalid label on row 1.*between 0 and 1"):
        rr.to_labelled_rows([{"query": "q", "passage": "p", "label": label}])


def test_listwise_keeps_finite_nonnegative_grades():
    rows = [{"query": "q", "passage": "p", "label": "3"}]
    assert rr.to_labelled_rows(rows, loss="lambda")[0]["label"] == 3.0
    rows[0]["label"] = -1
    with pytest.raises(ValueError, match="Invalid label on row 1.*nonnegative"):
        rr.to_labelled_rows(rows, loss="listnet")


def test_random_negatives_never_reuse_a_passage_of_the_same_query():
    src = [{"query": f"q{i}", "passage": f"p{i}"} for i in range(6)]
    src.append({"query": "q0", "passage": "p1"})  # q0 already pairs with p1
    rows = rr.to_labelled_rows(src, negatives_per_query=3, seed=1)
    negs = {}
    for r in rows:
        if r["label"] == 0.0:
            negs.setdefault(r["query"], []).append(r["passage"])
    assert set(negs) == {f"q{i}" for i in range(6)}
    assert all(len(v) == 3 and len(set(v)) == 3 for v in negs.values())
    assert not {"p0", "p1"} & set(negs["q0"])
    assert all(f"p{i}" not in negs[f"q{i}"] for i in range(6))
    # Deterministic for a seed; capped by what is available.
    assert rr.to_labelled_rows(src, negatives_per_query=3, seed=1) == rows
    few = rr.to_labelled_rows(src[:2], negatives_per_query=5)
    assert sum(r["label"] == 0.0 for r in few) == 2


def test_eval_samples_and_listwise_rows_group_by_query():
    src = [{"query": "a", "passage": "x", "negative": "z"},
           {"query": "b", "passage": "y"},
           {"query": "c", "passage": "w", "label": 0}]
    samples = rr.eval_samples(src, eval_negatives=0, seed=0)
    assert samples == [{"query": "a", "positive": ["x"], "negative": ["z"]},
                       {"query": "b", "positive": ["y"], "negative": []}]
    lw = rr.listwise_rows(rr.to_labelled_rows(src[:1]))
    assert lw == [{"query": "a", "docs": ["x", "z"], "labels": [1.0, 0.0]}]


def test_load_dataset_splits_whole_queries_before_sampling(monkeypatch):
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"query": f"q{i}", "passage": f"q{i}:p{label}", "label": label}
            for i in range(8) for label in (0, 1)]
    monkeypatch.setattr(rr.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    trainer = rr.RerankerTrainer(config={
        "model_name": "m", "dataset": "d", "eval_size": 0.25,
        "negatives_per_query": 1, "eval_negatives": 1,
    })

    train, evaluation = trainer.load_dataset()

    train_queries = set(train["query"])
    eval_queries = {row["query"] for row in evaluation}
    assert len(train_queries) == 6 and len(eval_queries) == 2
    assert train_queries.isdisjoint(eval_queries)
    assert all(row["passage"].split(":")[0] in train_queries for row in train)
    assert all(doc.split(":")[0] in eval_queries for row in evaluation
               for doc in row["positive"] + row["negative"])


def test_load_dataset_keeps_unlabelled_positives_in_mixed_data(monkeypatch):
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"query": "q", "passage": "p", "label": None},
            {"query": "q", "passage": "n", "label": 0}]
    monkeypatch.setattr(rr.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    trainer = rr.RerankerTrainer(config={"model_name": "m", "dataset": "d", "eval_size": 0})

    train, evaluation = trainer.load_dataset()

    assert list(train["label"]) == [1.0, 0.0]
    assert evaluation is None


def test_load_dataset_skips_held_out_queries_without_negatives(monkeypatch):
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"query": f"q{i}", "passage": f"p{i}"} for i in range(3)]
    monkeypatch.setattr(rr.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    trainer = rr.RerankerTrainer(config={
        "model_name": "m", "dataset": "d", "eval_size": 1, "negatives_per_query": 1,
    })

    train, evaluation = trainer.load_dataset()

    assert len(train) == 4
    assert evaluation is None


@pytest.mark.parametrize("loss", ["bce", "listnet"])
def test_load_dataset_rejects_positive_only_training(monkeypatch, loss):
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"query": "q1", "passage": "p1"}, {"query": "q2", "passage": "p2"}]
    monkeypatch.setattr(rr.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    trainer = rr.RerankerTrainer(config={
        "model_name": "m", "dataset": "d", "eval_size": 0, "loss": loss,
    })

    with pytest.raises(ValueError, match="negatives_per_query"):
        trainer.load_dataset()


def test_config_errors():
    with pytest.raises(ValueError, match="model_name"):
        rr.RerankerTrainer(config={"dataset": "d"})
    with pytest.raises(ValueError, match="dataset"):
        rr.RerankerTrainer(config={"model": "m"})
    with pytest.raises(ValueError, match="loss 'triplet'"):
        rr.RerankerTrainer(config={"model": "m", "dataset": "d", "loss": "triplet"})
    with pytest.raises(ValueError, match="negatives_per_query must be 0 or more"):
        rr.RerankerTrainer(config={"model": "m", "dataset": "d", "negatives_per_query": -1})
    t = rr.RerankerTrainer(config={"model": "m", "dataset": "d", "loss": "ListNet",
                                   "lora_r": 8})
    assert t.config["model_name"] == "m" and t.config["loss"] == "listnet"
    assert t._lora_kwargs() == {"r": 8, "lora_alpha": 8, "lora_dropout": 0.0}


def test_lora_keeps_the_scoring_head_trainable():
    torch = pytest.importorskip("torch")

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.query, self.value = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
            self.classifier = torch.nn.Linear(4, 1)

    t = rr.RerankerTrainer(config={"model": "m", "dataset": "d", "lora_r": 4})
    kw = t._lora_kwargs(M())
    assert kw["target_modules"] == ["query", "value"]
    assert kw["modules_to_save"] == ["classifier"]


def test_qwen3_reranker_is_flagged_as_not_supported(caplog):
    with caplog.at_level("WARNING", logger=rr.__name__):
        rr.RerankerTrainer(config={"model": "Qwen/Qwen3-Reranker-0.6B", "dataset": "d"})
    assert "not supported yet" in caplog.text


@pytest.mark.parametrize("task", ["reranker", "Rerank", "cross-encoder", " reranker "])
def test_task_reranker_routes_to_the_reranker_trainer(task):
    assert trainer_invocation({"task": task, "model_name": "BAAI/bge-reranker-base"}) == [
        "-m", "praisonai_train.train.reranker.trainer", "train"]


def test_embedding_routing_is_unchanged():
    assert trainer_invocation({"task": "embedding", "model_name": "m"})[1] == \
        "praisonai_train.train.embedding.trainer"
    assert trainer_invocation({"model_name": "Qwen/Qwen3-0.6B", "vision": False})[1] == \
        "praisonai_train.train.llm.trainer"


def test_reranker_launch_does_not_need_unsloth(monkeypatch):
    """The reranker trains on sentence-transformers alone; the unsloth gate
    refused it with TrainingDepsMissing."""
    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(launch_mod, "_conda_env_has_unsloth", lambda: False)
    calls = []
    monkeypatch.setattr(launch_mod, "_stream", lambda cmd, env: calls.append(cmd))
    launch_mod.launch({"task": "reranker", "model_name": "m"})
    assert calls == [[sys.executable, "-u", "-m",
                      "praisonai_train.train.reranker.trainer", "train"]]


@pytest.mark.parametrize(("device", "mode", "n_gpu", "expected_n_gpu"), [
    ("cuda", "not_distributed", 2, 1),
    ("cuda", "distributed", 2, 2),
    ("cuda", "not_parallel", 1, 1),
    ("cpu", "not_parallel", 0, 0),
    ("mps", "not_parallel", 1, 1),
])
def test_reranker_avoids_implicit_cuda_data_parallel(
    tmp_path, monkeypatch, device, mode, n_gpu, expected_n_gpu,
):
    args = SimpleNamespace(device=SimpleNamespace(type=device), parallel_mode=mode, _n_gpu=n_gpu)
    monkeypatch.setitem(sys.modules, "transformers.training_args", SimpleNamespace(
        ParallelMode=SimpleNamespace(NOT_DISTRIBUTED="not_distributed"),
    ))

    def build_trainer(**kwargs):
        assert kwargs["args"] is args
        assert args._n_gpu == expected_n_gpu
        return object()

    monkeypatch.setitem(sys.modules, "sentence_transformers.cross_encoder", SimpleNamespace(
        CrossEncoderTrainingArguments=lambda **kwargs: args,
        CrossEncoderTrainer=build_trainer,
    ))
    monkeypatch.setattr(rr.common, "run_stages", lambda *a, **kw: None)
    reranker = rr.RerankerTrainer(config={
        "model_name": "m", "dataset": "d", "output_dir": str(tmp_path),
    })
    reranker.model = SimpleNamespace(save_pretrained=lambda *a: None)
    monkeypatch.setattr(reranker, "load_dataset", lambda: ([{}], None))
    monkeypatch.setattr(reranker, "build_loss", lambda model: object())

    reranker.train()


def _tiny_bert(tmp_path):
    transformers = pytest.importorskip("transformers")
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
    data = tmp_path / "pairs.jsonl"
    rows = [{"anchor": f"w{i} w{i+1}", "positive": f"w{i+1} w{i+2} w{i}",
             "negative": f"w{(i + 20) % 40}"} for i in range(30)]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    return base, data


def test_reranker_keeps_model_unwrapped_with_real_training_arguments(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("sentence_transformers")
    from transformers.training_args import ParallelMode

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base, data = _tiny_bert(tmp_path)
    args_class = st.cross_encoder.CrossEncoderTrainingArguments
    trainer_class = st.cross_encoder.CrossEncoderTrainer
    wrap_checks = []

    def simulate_two_cuda_devices(**kwargs):
        args = args_class(**kwargs, use_cpu=True)
        args._setup_devices = torch.device("cuda:0")
        args._n_gpu = 2
        assert args.parallel_mode == ParallelMode.NOT_DISTRIBUTED
        return args

    def check_wrap(*, model, args, **kwargs):
        # Only GPU discovery is simulated. Construct the real trainer on CPU.
        args._setup_devices = torch.device("cpu")
        trainer = trainer_class(model=model, args=args, **kwargs)
        assert trainer._wrap_model(model) is model
        assert args.train_batch_size == args.per_device_train_batch_size

        with monkeypatch.context() as patch:
            patch.setattr(args, "_n_gpu", 2)
            wrapped = trainer._wrap_model(model)
        assert isinstance(wrapped, torch.nn.DataParallel)
        assert not hasattr(wrapped, "device")
        wrap_checks.append(wrapped)
        return trainer

    # Run the real DataParallel branch without allocating GPU tensors.
    monkeypatch.setattr(import_module("torch.nn.parallel.data_parallel"),
                        "_get_available_device_type", lambda: None)
    monkeypatch.setattr(st.cross_encoder, "CrossEncoderTrainingArguments", simulate_two_cuda_devices)
    monkeypatch.setattr(st.cross_encoder, "CrossEncoderTrainer", check_wrap)
    monkeypatch.setattr(rr.common, "run_stages", lambda *args, **kwargs: None)
    reranker = rr.RerankerTrainer(config={
        "model_name": str(base), "model_kwargs": {"device": "cpu"}, "dataset": str(data),
        "eval_size": 0, "output_dir": str(tmp_path / "out"),
    })

    reranker.train()

    assert len(wrap_checks) == 1


@pytest.mark.parametrize("extra", [{}, {"loss": "listnet"}, {"lora_r": 4}],
                         ids=["bce", "listnet", "lora"])
def test_tiny_real_training_run_writes_model_and_eval(tmp_path, monkeypatch, extra):
    """A 2-layer random BERT built locally (no network) trains end to end."""
    st = pytest.importorskip("sentence_transformers")
    if extra.get("lora_r"):
        pytest.importorskip("peft")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def unexpected_push(*args, **kwargs):
        pytest.fail("push_to_hub=False must keep the model local")

    monkeypatch.setattr(st.CrossEncoder, "push_to_hub", unexpected_push)
    base, data = _tiny_bert(tmp_path)
    out = tmp_path / "out"
    t = rr.RerankerTrainer(config={
        "model_name": str(base), "dataset": str(data), "max_steps": 3,
        "per_device_train_batch_size": 8, "eval_size": 0.2, "output_dir": str(out),
        "max_seq_length": 16, "negatives_per_query": 2, "eval_negatives": 4,
        "hf_model_name": "test/local-only", "push_to_hub": False, **extra})
    report = t.train()
    # 24 train pairs: 24 positives + 24 hard + 48 random negatives (or 24 lists).
    assert report["train_rows"] == (24 if extra.get("loss") else 96)
    assert report["eval_queries"] == 6
    assert any("ndcg@10" in k for k in report["tuned"]) and report["base"]
    saved = json.loads((out / "final" / "eval.json").read_text())
    assert saved["tuned"] == pytest.approx(report["tuned"])
    scores = st.CrossEncoder(str(out / "final")).predict([("w1 w2", "w2 w3 w1")])
    assert len(scores) == 1


# -- real rerank eval: eval_queries + eval_corpus + eval_retriever ------------
def _eval_files(tmp_path):
    corpus = [{"id": "a", "text": "cats purr"}, {"id": "b", "text": "dogs bark"},
              {"id": "c", "text": "cats sleep all day"}, {"id": "d", "text": "fish swim"}]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus))
    (tmp_path / "q.jsonl").write_text(json.dumps({"query": "cats", "relevant": ["a", "c"]}))
    return {"eval_queries": str(tmp_path / "q.jsonl"), "eval_corpus": str(tmp_path / "corpus.jsonl"),
            "eval_retriever": "fake", "eval_top_k": 2}


class _WordRetriever:
    """Embeds by word overlap with a fixed vocabulary: 'cats' finds a and c."""
    VOCAB = ["cats", "purr", "dogs", "bark", "sleep", "fish"]

    def __init__(self, name):
        pass

    def encode(self, texts, convert_to_tensor=True):
        import torch
        return torch.tensor([[float(w in t.split()) for w in self.VOCAB] for t in texts])


class _Scorer:
    """A cross-encoder that scores by a fixed table."""
    def __init__(self, scores):
        import types
        self.scores = scores
        self.model_card_data = types.SimpleNamespace(set_evaluation_metrics=lambda *a: None)

    def predict(self, pairs, **kw):
        import numpy as np
        return np.array([self.scores.get(p, 0.0) for _, p in pairs])


def test_retrieved_samples_rank_top_k_and_a_missed_positive_counts_as_a_miss(tmp_path, monkeypatch):
    st = pytest.importorskip("sentence_transformers")
    monkeypatch.setattr(st, "SentenceTransformer", _WordRetriever)
    cfg = {**rr.DEFAULTS, **_eval_files(tmp_path)}
    samples = rr.retrieved_samples(cfg)
    assert samples[0]["positive"] == ["cats purr", "cats sleep all day"]
    assert len(samples[0]["documents"]) == 2 and "fish swim" not in samples[0]["documents"]
    ev = rr.RerankerTrainer.build_evaluator(samples)
    perfect = {"cats purr": 2.0, "cats sleep all day": 1.0}
    assert ev(_Scorer(perfect))["eval_ndcg@10"] == pytest.approx(1.0)
    cfg["eval_top_k"] = 1  # the retriever now misses one relevant passage
    ev = rr.RerankerTrainer.build_evaluator(rr.retrieved_samples(cfg))
    assert ev(_Scorer(perfect))["eval_ndcg@10"] < 1.0


def test_external_eval_trains_on_every_row(tmp_path, monkeypatch):
    Dataset = pytest.importorskip("datasets").Dataset
    st = pytest.importorskip("sentence_transformers")
    monkeypatch.setattr(st, "SentenceTransformer", _WordRetriever)
    rows = [{"query": f"q{i}", "passage": f"p{i}", "negative": f"n{i}"} for i in range(10)]
    monkeypatch.setattr(rr.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    t = rr.RerankerTrainer(config={"model_name": "m", "dataset": "x", **_eval_files(tmp_path)})
    train, samples = t.load_dataset()
    assert len(train) == 20 and len(samples) == 1 and "documents" in samples[0]


def test_external_eval_needs_corpus_and_retriever(tmp_path):
    cfg = {**rr.DEFAULTS, **_eval_files(tmp_path)}
    for drop in ("eval_corpus", "eval_retriever"):
        with pytest.raises(ValueError, match="eval_retriever"):
            rr.retrieved_samples({**cfg, drop: None})


def test_random_negative_eval_warns_that_it_is_not_a_real_rerank(monkeypatch, caplog):
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"query": f"q{i % 5}", "passage": f"p{i}", "negative": f"n{i}"} for i in range(20)]
    monkeypatch.setattr(rr.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    t = rr.RerankerTrainer(config={"model_name": "m", "dataset": "x", "eval_size": 2})
    with caplog.at_level("WARNING"):
        t.load_dataset()
    text = caplog.text
    assert "not a real rerank score" in text and "several relevant passages" in text


def test_automatic_query_does_not_take_explicit_passage_column():
    assert rr.resolve_columns(
        ["query", "anchor", "label"], {"passage_column": "query"}
    ) == {"query": "anchor", "passage": "query", "label": "label"}
