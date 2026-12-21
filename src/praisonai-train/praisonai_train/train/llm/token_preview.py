"""Preview the labels already prepared for an SFT run."""

from itertools import groupby


def report_dataset(trainer, tokenizer):
    """Decode masked and trainable spans of one prepared row on the main rank."""
    if not trainer.is_world_process_zero():
        return
    rows = trainer.train_dataset
    columns = getattr(rows, "column_names", None) or ()
    if not {"input_ids", "labels"}.issubset(columns) or not len(rows):
        print("Token preview unavailable: the trainer has no prepared labels.")
        return

    sample = rows[0]
    ids, labels = sample["input_ids"], sample["labels"]
    if not len(ids) or len(ids) != len(labels):
        print("Token preview unavailable: token and label counts differ or the sample is empty.")
        return
    if all(label == -100 for label in labels):
        print("WARNING: every label in the first sample is -100. "
              "Check assistant_only_loss and the chat template or response markers.")

    spans = []
    for masked, group in groupby(zip(ids[:256], labels[:256]), key=lambda pair: pair[1] == -100):
        decoded = tokenizer.decode([int(token) for token, _ in group])
        spans.append(f"[[-100: {decoded}]]" if masked else decoded)
    suffix = " … (first 256 tokens)" if len(ids) > 256 else ""
    print("Token preview (first sample; [[-100: ...]] is masked):\n" + "".join(spans) + suffix)
