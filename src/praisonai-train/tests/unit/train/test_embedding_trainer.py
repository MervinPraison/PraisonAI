"""task: embedding — column mapping, Matryoshka dims, IR eval inputs, routing,
and (when sentence-transformers is installed) a real tiny training run."""
import json

import pytest

from praisonai_train.train.embedding import trainer as emb
from praisonai_train.train.llm.launch import trainer_invocation


def test_columns_found_by_alias():
    assert emb.resolve_columns(["query", "pos", "neg"]) == {
        "anchor": "query", "positive": "pos", "negative": "neg"}
    assert emb.resolve_columns(["question", "answer", "id"]) == {
        "anchor": "question", "positive": "answer"}


def test_explicit_column_wins_and_is_checked():
    assert emb.resolve_columns(["q", "document"], {"anchor_column": "q"})["anchor"] == "q"
    with pytest.raises(ValueError, match="not in the dataset"):
        emb.resolve_columns(["q", "document"], {"anchor_column": "missing"})


def test_missing_positive_is_refused_with_the_columns():
    with pytest.raises(ValueError, match="positive.*Columns: query, id"):
        emb.resolve_columns(["query", "id"])


def test_matryoshka_dims_sorted_full_size_first_and_bounded():
    assert emb.matryoshka_dims({"matryoshka_dims": [64, 256]}, 768) == [768, 256, 64]
    assert emb.matryoshka_dims({}, 768) == []
    with pytest.raises(ValueError, match="between 1"):
        emb.matryoshka_dims({"matryoshka_dims": [1024]}, 768)


def test_ir_inputs_share_ids_for_duplicate_passages():
    q, c, rel = emb.ir_eval_inputs(["a", "b", "c"], ["x", "y", "x"])
    assert len(c) == 2
    assert rel["q0"] == rel["q2"] != rel["q1"]
    assert c[next(iter(rel["q0"]))] == "x" and q["q1"] == "b"


def test_config_requires_model_and_dataset():
    with pytest.raises(ValueError, match="model_name"):
        emb.EmbeddingTrainer(config={"dataset": "d"})
    with pytest.raises(ValueError, match="dataset"):
        emb.EmbeddingTrainer(config={"model": "m"})
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d", "lora_r": 8})
    assert t.config["model_name"] == "m"
    assert t._lora_kwargs() == {"r": 8, "lora_alpha": 8, "lora_dropout": 0.0}


def test_lora_targets_come_from_the_model_not_bert_names():
    """DGX smoke: unsloth's default targets (query/key/value/dense) do not exist
    in Qwen3-Embedding, so LoRA failed before any step."""
    torch = pytest.importorskip("torch")

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.o_proj = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Attn()])
            self.lm_head = torch.nn.Linear(4, 8)

    assert emb.linear_layer_names(M()) == ["o_proj", "q_proj"]
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d", "lora_r": 4})
    assert t._lora_kwargs(M())["target_modules"] == ["o_proj", "q_proj"]
    t.config["lora_target_modules"] = ["q_proj"]
    assert t._lora_kwargs(M())["target_modules"] == ["q_proj"]


def test_unsloth_can_be_turned_off():
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d", "use_unsloth": False})
    assert t._use_unsloth() is False


@pytest.mark.parametrize("task", ["embedding", "Embeddings", "sentence-embedding"])
def test_task_embedding_routes_to_the_embedding_trainer(task):
    assert trainer_invocation({"task": task, "model_name": "BAAI/bge-small-en-v1.5"}) == [
        "-m", "praisonai_train.train.embedding.trainer", "train"]


def test_other_tasks_still_route_to_the_llm_trainer():
    assert trainer_invocation({"model_name": "Qwen/Qwen3-0.6B", "vision": False})[1] == \
        "praisonai_train.train.llm.trainer"


def _tiny_bert(tmp_path, transformers):
    """A 2-layer random BERT saved locally (no network)."""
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


def test_tiny_real_training_run_writes_model_and_eval(tmp_path, monkeypatch):
    """A 2-layer random BERT built locally (no network) trains end to end."""
    st = pytest.importorskip("sentence_transformers")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base = _tiny_bert(tmp_path, transformers)

    rows = [{"query": f"w{i} w{i+1}", "pos": f"w{i+1} w{i+2} w{i}"} for i in range(30)]
    data = tmp_path / "pairs.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "out"
    t = emb.EmbeddingTrainer(config={
        "model_name": str(base), "dataset": str(data), "use_unsloth": False,
        "max_steps": 3, "per_device_train_batch_size": 8, "eval_size": 0.2,
        "output_dir": str(out), "matryoshka_dims": [16], "max_seq_length": 16,
        "prompts": {"anchor": "query: ", "positive": "passage: "}})
    report = t.train()
    assert report["train_rows"] == 24 and report["eval_rows"] == 6
    assert any("ndcg@10" in k for k in report["tuned"]) and report["base"]
    assert report["prompts"] == {"anchor": "query: ", "positive": "passage: "}
    saved = json.loads((out / "final" / "eval.json").read_text())
    assert saved["tuned"] == pytest.approx(report["tuned"])
    assert st.SentenceTransformer(str(out / "final")).encode(["w1"]).shape == (1, 32)


# --- prompts: the model's own query/document prompts, for training and both evals --

QWEN3_PROMPTS = {"query": "Instruct: Given a web search query, retrieve relevant passages\nQuery:",
                 "document": ""}
GEMMA_PROMPTS = {"query": "task: search result | query: ", "document": "title: none | text: ",
                 "Retrieval-query": "task: search result | query: "}


def test_model_prompts_used_by_default():
    """modalities-ft (DGX, BioASQ): base scored without Qwen3-Embedding's prompt
    was 0.523 NDCG@10, with it 0.586; the 'tuned' 0.589 was no real gain."""
    assert emb.resolve_prompts({}, QWEN3_PROMPTS) == {"anchor": QWEN3_PROMPTS["query"]}
    assert emb.resolve_prompts({}, GEMMA_PROMPTS) == {
        "anchor": "task: search result | query: ", "positive": "title: none | text: ",
        "negative": "title: none | text: "}
    assert emb.resolve_prompts({}, GEMMA_PROMPTS, ["anchor", "positive"]) == {
        "anchor": "task: search result | query: ", "positive": "title: none | text: "}
    assert emb.resolve_prompts({}, None) == {}


def test_prompts_config_overrides_by_name_or_text_and_false_disables():
    cfg = {"prompts": {"query": "Retrieval-query", "positive": "passage: "}}
    assert emb.resolve_prompts(cfg, GEMMA_PROMPTS) == {
        "anchor": "task: search result | query: ", "positive": "passage: "}
    assert emb.resolve_prompts({"prompts": False}, GEMMA_PROMPTS) == {}
    legacy = {"training_kwargs": {"prompts": {"anchor": "q: "}}}
    assert emb.resolve_prompts(legacy, GEMMA_PROMPTS) == {"anchor": "q: "}


def test_evaluator_gets_the_same_prompts_for_base_and_tuned():
    pytest.importorskip("sentence_transformers")
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d"})
    ev = t.build_evaluator({"anchor": ["a"], "positive": ["p"]},
                           {"anchor": "query: ", "positive": "doc: "})
    assert ev.query_prompt == "query: " and ev.corpus_prompt == "doc: "


# --- eval_corpus / eval_queries: a fair pool, every relevant passage counted --

def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return str(path)


def test_load_dataset_holds_out_complete_anchors(monkeypatch):
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"query": f"q{i}", "pos": f"p{i}-{j}", "neg": f"n{i}-{j}"}
            for i in range(8) for j in range(3)]
    monkeypatch.setattr(emb.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    trainer = emb.EmbeddingTrainer(config={
        "model_name": "m", "dataset": "d", "eval_size": 0.25,
    })

    train, evaluation = trainer.load_dataset()

    assert len(train) == 18
    assert len(evaluation) == 6
    assert set(train["anchor"]).isdisjoint(evaluation["anchor"])
    assert set(train["positive"]) | set(evaluation["positive"]) == {row["pos"] for row in rows}
    assert {(a, p, n) for a, p, n in zip(evaluation["anchor"], evaluation["positive"], evaluation["negative"])} == {
        (row["query"], row["pos"], row["neg"]) for row in rows if row["query"] in set(evaluation["anchor"])
    }
    assert trainer.load_dataset()[1]["anchor"][:] == evaluation["anchor"][:]


@pytest.mark.parametrize(("anchors", "eval_size"), [
    (["q", "q"], 0.5),
    (["q", "q", "r"], 2),
    (["q", "q", "r"], 0.9),
])
def test_load_dataset_leaves_no_viable_anchor_split_unsplit(tmp_path, monkeypatch, anchors, eval_size):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Dataset = pytest.importorskip("datasets").Dataset
    rows = [{"anchor": anchor, "positive": str(i)} for i, anchor in enumerate(anchors)]
    monkeypatch.setattr(emb.common, "load_raw_dataset", lambda config: Dataset.from_list(rows))
    trainer = emb.EmbeddingTrainer(config={"model_name": "m", "dataset": "d", "eval_size": eval_size})

    train, evaluation = trainer.load_dataset()

    assert list(train) == rows
    assert evaluation is None


@pytest.mark.parametrize("external_corpus", [False, True])
def test_heldout_retrieval_preserves_all_positives_for_repeated_anchor(external_corpus):
    anchors = ["a", "b", "a", "a"]
    positives = ["x", "z", "y", "x"]
    if external_corpus:
        queries, corpus, relevant = emb.ir_eval_with_corpus(anchors, positives, {"given": "x"})
    else:
        queries, corpus, relevant = emb.ir_eval_inputs(anchors, positives)

    assert queries == {"q0": "a", "q1": "b"}
    assert {corpus[doc_id] for doc_id in relevant["q0"]} == {"x", "y"}
    assert {corpus[doc_id] for doc_id in relevant["q1"]} == {"z"}
    assert len(corpus) == 3
    if external_corpus:
        assert "given" in relevant["q0"]


def test_eval_queries_keep_every_relevant_id_and_drop_unknown(tmp_path, caplog):
    """modalities-ft: BioASQ questions have several relevant passages each."""
    corpus = emb.load_eval_corpus(_jsonl(tmp_path / "c.jsonl", [
        {"_id": "d1", "title": "T", "text": "one"}, {"id": "d2", "passage": "two"},
        {"id": 3, "text": "three"}]))
    assert corpus == {"d1": "T. one", "d2": "two", "3": "three"}
    q, rel = emb.load_eval_queries(_jsonl(tmp_path / "q.jsonl", [
        {"id": "a", "question": "q a", "relevant": ["d1", "d2", "gone"]},
        {"query": "q b", "relevant_ids": 3},
        {"query": "q c", "relevant": ["gone"]}]), corpus)
    assert q == {"a": "q a", "q1": "q b"}
    assert rel == {"a": {"d1", "d2"}, "q1": {"3"}}
    assert "1 queries skipped" in caplog.text


def test_eval_queries_need_a_corpus_and_a_scorable_query(tmp_path):
    q = _jsonl(tmp_path / "q.jsonl", [{"query": "x", "relevant": ["d9"]}])
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d", "eval_queries": q})
    with pytest.raises(ValueError, match="needs eval_corpus"):
        t.eval_inputs(None)
    t.config["eval_corpus"] = _jsonl(tmp_path / "c.jsonl", [{"id": "d1", "text": "t"}])
    with pytest.raises(ValueError, match="no query has a relevant id"):
        t.eval_inputs(None)
    with pytest.raises(ValueError, match="no text field"):
        emb.load_eval_corpus(_jsonl(tmp_path / "bad.jsonl", [{"id": "d1", "body": "t"}]))


def test_eval_corpus_alone_searches_held_out_pairs_in_the_bigger_pool(tmp_path):
    c = _jsonl(tmp_path / "c.jsonl", [{"id": "d1", "text": "x"}, {"id": "d2", "text": "z"}])
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d", "eval_corpus": c})
    q, pool, rel = t.eval_inputs({"anchor": ["a", "b"], "positive": ["x", "y"]})
    assert rel["q0"] == {"d1"}                    # matched to the corpus passage
    assert pool[next(iter(rel["q1"]))] == "y"     # added so the answer is in the pool
    assert len(pool) == 3 and q == {"q0": "a", "q1": "b"}


def test_without_eval_files_the_held_out_pairs_are_the_corpus():
    t = emb.EmbeddingTrainer(config={"model": "m", "dataset": "d"})
    assert t.eval_inputs(None) is None
    q, c, rel = t.eval_inputs({"anchor": ["a"], "positive": ["x"]})
    assert c == {"d0": "x"}


def test_summary_prints_accuracy_at_1(capsys):
    emb.EmbeddingTrainer._print_report({
        "base": {"eval_cosine_accuracy@1": 0.712, "eval_cosine_ndcg@10": 0.586},
        "tuned": {"eval_cosine_accuracy@1": 0.686, "eval_cosine_ndcg@10": 0.594,
                  "eval_cosine_precision@1": 0.686}})
    out = capsys.readouterr().out
    assert "eval_cosine_accuracy@1: 0.7120 -> 0.6860" in out
    assert "precision" not in out


def test_tiny_run_with_eval_files_trains_on_every_row(tmp_path, monkeypatch):
    pytest.importorskip("sentence_transformers")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base = _tiny_bert(tmp_path, transformers)
    rows = [{"query": f"w{i}", "pos": f"w{i+1} w{i}"} for i in range(20)]
    corpus = [{"id": f"p{i}", "text": f"w{i+1} w{i}"} for i in range(30)]
    queries = [{"query": f"w{i}", "relevant": [f"p{i}", f"p{i+1}"]} for i in range(5)]
    out = tmp_path / "out"
    report = emb.EmbeddingTrainer(config={
        "model_name": str(base), "dataset": _jsonl(tmp_path / "d.jsonl", rows),
        "use_unsloth": False, "max_steps": 2, "per_device_train_batch_size": 4,
        "output_dir": str(out), "eval_corpus": _jsonl(tmp_path / "c.jsonl", corpus),
        "eval_queries": _jsonl(tmp_path / "q.jsonl", queries), "prompts": False}).train()
    assert report["train_rows"] == 20 and report["eval_rows"] == 0
    assert report["eval_queries"] == 5 and report["eval_corpus"] == 30
    assert "eval_cosine_accuracy@1" in report["tuned"]


def test_eval_corpus_rejects_duplicate_normalized_ids(tmp_path):
    path = _jsonl(tmp_path / "corpus.jsonl", [
        {"id": 1, "text": "First document"},
        {"id": "1", "text": "Second document"},
    ])
    with pytest.raises(ValueError, match="duplicate.*1"):
        emb.load_eval_corpus(path)


def test_eval_queries_rejects_duplicate_explicit_ids(tmp_path):
    path = _jsonl(tmp_path / "queries.jsonl", [
        {"id": 1, "query": "First query", "relevant": ["a"]},
        {"id": "1", "query": "Second query", "relevant": ["a"]},
    ])
    with pytest.raises(ValueError, match="duplicate.*1"):
        emb.load_eval_queries(path, {"a": "answer"})


def test_implicit_query_ids_cannot_overwrite_explicit_ids(tmp_path):
    path = _jsonl(tmp_path / "queries.jsonl", [
        {"query": "First query", "relevant": ["a"]},
        {"id": "q0", "query": "Second query", "relevant": ["b"]},
    ])
    queries, relevant = emb.load_eval_queries(path, {"a": "first", "b": "second"})
    assert queries["q0"] == "Second query"
    assert {query: relevant[qid] for qid, query in queries.items()} == {
        "First query": {"a"}, "Second query": {"b"},
    }
