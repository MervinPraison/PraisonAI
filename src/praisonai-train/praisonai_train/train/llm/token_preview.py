"""Show one training sample with its masked (label -100) spans marked.

`train_on_responses_only` masks the prompt, and a wrong turn marker masks everything
without an error, so a run trains on nothing. Masked spans print as ``[[-100: text]]``.
"""

import json


def mark_labels(input_ids, labels, decode):
    """The sample as text; spans whose label is -100 are wrapped as [[-100: ...]]."""
    out, run, masked = [], [], None
    for tok, lab in list(zip(input_ids, labels)) + [(None, None)]:
        if run and (tok is None or (lab == -100) != masked):
            out.append(("[[-100: %s]]" if masked else "%s") % decode(run))
            run = []
        masked = lab == -100
        if tok is not None:
            run.append(tok)
    return "".join(out)


def all_masked(label_rows):
    """True when there are rows and every label in them is -100."""
    labels = [lab for row in label_rows for lab in row]
    return bool(labels) and all(lab == -100 for lab in labels)


def report_dataset(rows, decode, show=False):
    """Print the first row's preview when `show`; always warn if every label is -100."""
    rows = list(rows)
    if all_masked([r["labels"] for r in rows if r.get("labels") is not None]):
        print("WARNING: every label is -100 in the first rows, so the loss covers nothing "
              "and training would learn nothing. Check response_markers / chat_template, "
              "or set train_on_responses_only: false.")
    if show and rows and rows[0].get("input_ids") is not None:
        ids = rows[0]["input_ids"]
        print("--- token preview (first sample; [[-100: ...]] is masked) ---\n"
              + mark_labels(ids, rows[0].get("labels") or ids, decode))


def mark_text(text, instruction_part, response_part):
    """Text-level preview of response-only masking: everything up to and including each
    assistant opener is masked (system and user turns), the reply is kept."""
    out, pos, masked = [], 0, True  # a sample starts in the prompt
    while pos < len(text):
        found = text.find(response_part if masked else instruction_part, pos)
        end = len(text) if found == -1 else found + (len(response_part) if masked else 0)
        out.append(("[[-100: %s]]" if masked else "%s") % text[pos:end])
        pos, masked = end, not masked
    return "".join(out)


def _load_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def dry_run_preview(config, local_file):
    """One decoded sample of the local data file, or a one-line reason there is none."""
    from praisonai_train.train.llm.model_compat import chat_template_kwargs
    from praisonai_train.train.llm.trainer import resolve_response_markers, row_conversation
    try:
        with open(local_file) as fh:
            first = fh.readline() if str(local_file).endswith("l") else fh.read()
        row = json.loads(first)
        row = row[0] if isinstance(row, list) else row
        text = row.get("text") if isinstance(row.get("text"), str) else None
        if text is None:
            tok = _load_tokenizer(config["model_name"])
            text = tok.apply_chat_template(row_conversation(row), tokenize=False,
                                           **chat_template_kwargs(config))
    except Exception as exc:  # preview must never block a dry run
        return f"no preview: {type(exc).__name__}: {exc}"
    markers = config.get("response_markers") or resolve_response_markers(
        config.get("chat_template"), config.get("model_name", ""))
    off = str(config.get("train_on_responses_only", config.get("assistant_only_loss", "auto"))
              ).lower() in ("false", "0", "no", "off")
    if markers and not off:
        text = mark_text(text, *markers)
    return text
