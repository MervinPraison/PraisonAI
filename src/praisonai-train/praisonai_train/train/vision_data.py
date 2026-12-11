"""Dataset rows -> the chat format every vision-language trainer here uses.

No torch / transformers / unsloth import: these are plain-data functions, so
they run (and are tested) anywhere.

Two row shapes are accepted.

1. **Columns.** One or more image columns, an optional per-row prompt column
   and an answer column::

       {"image": <img>, "question": "Total?", "answer": "42.10"}

   ``image_column`` (string or list; default ``image``, else an ``images``
   list column), ``prompt_column`` (default: the first of question /
   instruction / query / prompt that the row has) and ``answer_column``
   (``caption_column`` is the old name; default: the first of answer / caption
   / text / output / response). With no prompt column the fixed
   ``instruction`` (``vision_instruction``) is the user text.

2. **Chat** (the HF / TRL vision format)::

       {"messages": [{"role": "user", "content": [{"type": "image"},
                                                  {"type": "text", "text": "Total?"}]},
                     {"role": "assistant", "content": [{"type": "text", "text": "42.10"}]}],
        "images": [<img>]}

   Image placeholders are filled in order from the ``images`` column; an inline
   ``{"type": "image", "image": <path|url|PIL>}`` (or OpenAI-style
   ``image_url``) is kept. String content becomes a text part. Several images
   per row are fine.

The result is always ``{"messages": [...]}`` with every image inline as
``{"type": "image", "image": X}``, the form unsloth's
``UnslothVisionDataCollator`` loads (path, URL, base64 or PIL) and the eval
generator reads. ``system_prompt`` adds a system turn when the row has none.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PROMPT_ALIASES = ("question", "instruction", "query", "prompt")
ANSWER_ALIASES = ("answer", "caption", "text", "output", "response")
IMAGE_ALIASES = ("image", "images")


def _first_present(row: Mapping, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if name in row and row[name] is not None:
            return name
    return None


def _as_list(value) -> List:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def answer_text(value: Any) -> str:
    """An answer cell as the text the model must produce.

    A dict / list (a structured target) is written as JSON so the model learns
    to emit JSON; numbers and other scalars as ``str``.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def _resolve_image(value: Any, image_root: Optional[str]) -> Any:
    """A relative path string joined to ``image_root``; anything else unchanged."""
    if (image_root and isinstance(value, str) and "://" not in value
            and not value.startswith("data:") and not os.path.isabs(value)):
        return os.path.join(image_root, value)
    return value


def _text_part(text: Any) -> Dict[str, Any]:
    return {"type": "text", "text": answer_text(text)}


def _normalize_part(part: Any) -> Dict[str, Any]:
    if isinstance(part, str):
        return _text_part(part)
    if not isinstance(part, Mapping):
        raise TypeError(f"Message content part must be a dict or string, got {type(part).__name__}.")
    kind = part.get("type")
    if kind == "image_url":  # OpenAI style: {"type": "image_url", "image_url": {"url": ...}}
        ref = part.get("image_url")
        url = ref.get("url") if isinstance(ref, Mapping) else ref
        return {"type": "image", "image": url}
    if kind == "image":
        img = part.get("image", part.get("url", part.get("path")))
        return {"type": "image"} if img is None else {"type": "image", "image": img}
    if kind == "text" or (kind is None and "text" in part):
        return {"type": "text", "text": answer_text(part.get("text"))}
    return dict(part)  # video / audio parts pass through for the collator


def _normalize_messages(messages: Sequence) -> List[Dict[str, Any]]:
    out = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, Mapping) or "role" not in msg:
            raise ValueError(f"messages[{i}] must be a dict with 'role' and 'content'.")
        content = msg.get("content")
        if isinstance(content, (list, tuple)):
            parts = [_normalize_part(p) for p in content]
        else:
            parts = [_text_part(content)]
        out.append({"role": str(msg["role"]), "content": parts})
    return out


def _fill_images(messages: List[Dict[str, Any]], images: List[Any]) -> None:
    """Put ``images`` into the empty image placeholders, in order.

    With no placeholders at all, the images go first in the first user turn.
    A count mismatch is an error: a silent misalignment trains on wrong pairs.
    """
    holes = [p for m in messages for p in m["content"]
             if p.get("type") == "image" and "image" not in p]
    if not images:
        if holes:
            raise ValueError(f"Row has {len(holes)} image placeholder(s) but no images "
                             f"(no 'images' column and no inline image).")
        return
    if not holes:
        if any(p.get("type") == "image" for m in messages for p in m["content"]):
            raise ValueError("Row has inline images AND an 'images' column; use one.")
        user = next((m for m in messages if m["role"] == "user"), None)
        if user is None:
            raise ValueError("Row has images but no user turn to put them in.")
        user["content"][:0] = [{"type": "image", "image": img} for img in images]
        return
    if len(holes) != len(images):
        raise ValueError(f"Row has {len(holes)} image placeholder(s) but {len(images)} "
                         f"image(s) in the 'images' column.")
    for part, img in zip(holes, images):
        part["image"] = img


def _with_system(messages: List[Dict[str, Any]], system_prompt: Optional[str]):
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": [_text_part(system_prompt)]})
    return messages


def instruction(config: Mapping, default: str) -> str:
    return config.get("instruction") or config.get("vision_instruction") or default


def to_messages(row: Mapping, config: Mapping, default_instruction: str) -> Dict[str, Any]:
    """One dataset row as ``{"messages": [...]}`` (see the module docstring)."""
    if not isinstance(row, Mapping):
        raise TypeError(f"Dataset row must be a mapping, got {type(row).__name__}.")
    root = config.get("image_root")
    system_prompt = config.get("system_prompt")
    chat = row.get("messages") or row.get("conversations")
    if chat:
        messages = _normalize_messages(chat)
        _fill_images(messages, _as_list(row.get("images")))
        for m in messages:
            for p in m["content"]:
                if p.get("type") == "image" and "image" in p:
                    p["image"] = _resolve_image(p["image"], root)
        return {"messages": _with_system(messages, system_prompt)}

    image_cols = _as_list(config.get("image_column")) or \
        [_first_present(row, IMAGE_ALIASES) or IMAGE_ALIASES[0]]
    answer_col = (config.get("answer_column") or config.get("caption_column")
                  or _first_present(row, ANSWER_ALIASES) or "caption")
    missing = [c for c in (*image_cols, answer_col) if c not in row]
    if missing:
        raise KeyError(
            f"Vision dataset row has no column {missing[0]!r} (columns: {sorted(row)}). "
            f"Set image_column / answer_column (or caption_column) / prompt_column in "
            f"the config, or give the dataset a 'messages' column.")
    prompt_col = config.get("prompt_column")
    if prompt_col and prompt_col not in row:
        raise KeyError(f"Vision dataset row has no prompt_column {prompt_col!r} "
                       f"(columns: {sorted(row)}).")
    if not prompt_col:
        prompt_col = _first_present(
            {k: v for k, v in row.items() if k not in (*image_cols, answer_col)},
            PROMPT_ALIASES)
    prompt = row[prompt_col] if prompt_col else instruction(config, default_instruction)
    images = [_resolve_image(i, root) for c in image_cols for i in _as_list(row[c])]
    if not images:
        raise ValueError(f"Row has no image in column(s) {image_cols}.")
    # Text first, then the image(s): the order the original recipe trained with.
    user = [_text_part(prompt)] + [{"type": "image", "image": img} for img in images]
    messages = [{"role": "user", "content": user},
                {"role": "assistant", "content": [_text_part(row[answer_col])]}]
    return {"messages": _with_system(messages, system_prompt)}


def split_for_generation(messages: Sequence[Mapping]) -> Tuple[List[Mapping], str]:
    """(prompt turns, reference answer): everything before the LAST assistant
    turn, and that turn's text."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            content = messages[i].get("content")
            if isinstance(content, str):
                ref = content
            else:
                ref = "".join(p.get("text", "") for p in content or []
                              if isinstance(p, Mapping) and p.get("type") == "text")
            return list(messages[:i]), ref
    raise ValueError("Eval row has no assistant turn to score against.")


def images_in(messages: Sequence[Mapping]) -> List[Any]:
    return [p["image"] for m in messages for p in (m.get("content") or [])
            if isinstance(p, Mapping) and p.get("type") == "image" and "image" in p]


def holdout_split(rows: Sequence, size, seed: int = 3407):
    """(train, held_out). ``size`` < 1 is a fraction, >= 1 a row count; 0/None off."""
    if not size:
        return list(rows), []
    import random
    size = float(size)
    if size < 0:
        raise ValueError(f"eval_size must be >= 0, got {size}.")
    n = int(round(len(rows) * size)) if size < 1 else int(size)
    n = max(1, n)
    if n >= len(rows):
        raise ValueError(f"eval_size={size} leaves no training rows (dataset has {len(rows)}).")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[n:], shuffled[:n]


def to_rl_row(row: Mapping) -> Dict[str, Any]:
    """A converted ``{"messages": [...]}`` row as a GRPO row.

    ``prompt``: the turns before the last assistant turn, each image reduced to
    a ``{"type": "image"}`` placeholder. ``images``: those images in order (TRL's
    ``images`` column). ``answer``: the last assistant turn's text, which reward
    functions read as ``answer=[...]``.
    """
    prompt, answer = split_for_generation(row["messages"])
    images, turns = [], []
    for msg in prompt:
        parts = []
        for part in msg.get("content") or []:
            if isinstance(part, Mapping) and part.get("type") == "image":
                if "image" in part:
                    images.append(part["image"])
                parts.append({"type": "image"})
            else:
                parts.append(dict(part) if isinstance(part, Mapping) else part)
        turns.append({"role": msg["role"], "content": parts})
    return {"prompt": turns, "images": images, "answer": answer}
