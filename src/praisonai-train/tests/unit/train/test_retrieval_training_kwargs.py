"""TrainingArguments overrides travel through both retrieval trainers."""
import sys
from types import SimpleNamespace

import pytest

from praisonai_train.train.embedding import trainer as emb
from praisonai_train.train.reranker import trainer as rr


@pytest.mark.parametrize("task", ["embedding", "reranker"])
def test_training_kwargs_can_override_existing_arguments(tmp_path, monkeypatch, task):
    captured = {}

    def build_args(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(device=SimpleNamespace(type="cpu"), parallel_mode="none")

    def build_trainer(**kwargs):
        return object()

    class EmbeddingRows(list):
        column_names = ["anchor", "positive"]

    if task == "embedding":
        monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
            SentenceTransformerTrainer=build_trainer, SentenceTransformerTrainingArguments=build_args,
        ))
        monkeypatch.setitem(sys.modules, "sentence_transformers.training_args", SimpleNamespace(
            BatchSamplers=SimpleNamespace(NO_DUPLICATES="no_duplicates"),
        ))
        trainer_class = emb.EmbeddingTrainer
        train_data = EmbeddingRows([{}])
    else:
        monkeypatch.setitem(sys.modules, "sentence_transformers.cross_encoder", SimpleNamespace(
            CrossEncoderTrainer=build_trainer, CrossEncoderTrainingArguments=build_args,
        ))
        monkeypatch.setitem(sys.modules, "transformers.training_args", SimpleNamespace(
            ParallelMode=SimpleNamespace(NOT_DISTRIBUTED="not_distributed"),
        ))
        trainer_class = rr.RerankerTrainer
        train_data = [{}]

    monkeypatch.setattr(emb.common, "run_stages", lambda *args, **kwargs: None)

    trainer = trainer_class(config={
        "model_name": "m", "dataset": "d", "output_dir": str(tmp_path),
        "learning_rate": 0.001, "training_kwargs": {
            "learning_rate": 0.002, "max_steps": 7, "gradient_accumulation_steps": 3,
        },
    })
    trainer.model = SimpleNamespace(save_pretrained=lambda *args: None)
    monkeypatch.setattr(trainer, "load_dataset", lambda: (train_data, None))
    monkeypatch.setattr(trainer, "build_loss", lambda model: object())

    trainer.train()

    assert captured["learning_rate"] == 0.002
    assert captured["max_steps"] == 7
    assert captured["gradient_accumulation_steps"] == 3
