"""Embedding-model fine-tuning (``task: embedding``)."""

TASK = {
    "names": ("embedding", "embeddings", "sentence-embedding"),
    "trainer": "praisonai_train.train.embedding.trainer",
    "needs_unsloth": False,  # sentence-transformers; uses unsloth when present
    "extra": "embedding",
    "summary": "sentence-embedding models for retrieval (MNRL, Matryoshka)",
}
