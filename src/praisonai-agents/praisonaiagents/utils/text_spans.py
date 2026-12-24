"""Linear-time removal of tags and tagged spans from text of any size."""

import re


def remove_tag_spans(text: str, name: str, drop_unclosed: bool = False) -> str:
    """Remove every ``<name ...>...</name>`` span, scanning ``text`` once.

    Gives the same result as substituting ``<name[^>]*>.*?</name>``
    (``DOTALL | IGNORECASE``), which rescans the rest of the text for every
    opening tag that has no closing one.

    Args:
        text: The text to clean.
        name: Tag name as a regex, e.g. ``"script"`` or ``r"(?:a|b)\\b"``.
        drop_unclosed: Also drop an opening tag left without a closing one,
            and everything after it.
    """
    opener = re.compile(f"<{name}", re.IGNORECASE)
    closer = re.compile(f"</{name}>", re.IGNORECASE)
    kept, pos = [], 0
    while True:
        start = opener.search(text, pos)
        gt = text.find(">", start.end()) if start else -1
        end = closer.search(text, gt + 1) if gt != -1 else None
        if end is None:  # no later opening tag can be closed either
            break
        kept.append(text[pos:start.start()])
        pos = end.end()
    result = "".join(kept) + text[pos:]
    if drop_unclosed:
        start = opener.search(result)
        if start and result.find(">", start.end()) != -1:
            result = result[:start.start()]
    return result


def remove_tags(html: str) -> str:
    """Replace every ``<...>`` tag with a space."""
    cut = html.rfind(">") + 1  # a "<" after the last ">" never starts a tag
    return re.sub(r"<[^>]+>", " ", html[:cut]) + html[cut:]
