"""Text classification fine-tuning (``task: classification``)."""

TASK = {
    "names": ("classification", "classifier", "text-classification",
              "sequence-classification"),
    "trainer": "praisonai_train.train.classification.trainer",
    "needs_unsloth": False,  # transformers + peft; uses unsloth FastModel when present
    "extra": "classification",
    "imports": ("transformers.Trainer",),
    "summary": "text / text-pair classifiers, single- or multi-label (BERT, ModernBERT, LLMs)",
}
