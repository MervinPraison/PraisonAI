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


def test_tiny_real_training_run_writes_model_and_eval(tmp_path, monkeypatch):
    """A 2-layer random BERT built locally (no network) trains end to end."""
    st = pytest.importorskip("sentence_transformers")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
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
