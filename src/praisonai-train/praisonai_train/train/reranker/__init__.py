"""Reranker (cross-encoder) fine-tuning (``task: reranker``)."""

TASK = {
    "names": ("reranker", "rerank", "cross-encoder", "crossencoder"),
    "trainer": "praisonai_train.train.reranker.trainer",
    "needs_unsloth": False,
    "extra": "reranker",
    "imports": ("sentence_transformers.cross_encoder.CrossEncoderTrainer",),
    "summary": "cross-encoder rerankers scoring (query, passage) pairs",
}
