"""Speculative mid-utterance execution policy for low-latency voice control."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import FrozenSet

from .utterance import clean_transcript, is_stop

logger = logging.getLogger(__name__)

# Only read-only / non-destructive verbs may run speculatively mid-sentence.
SAFE_MID_SENTENCE_VERBS: FrozenSet[str] = frozenset(
    {
        "observe",
        "screenshot",
        "snapshot",
        "scroll",
        "move",
        "hover",
        "focus",
        "inspect",
        "zoom",
        "point",
        "annotate",
        "wait",
        "read",
    }
)

_TRAILING_TARGET_WORDS: FrozenSet[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "to",
        "in",
        "on",
        "at",
        "of",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "by",
        "my",
        "this",
        "that",
        "these",
        "those",
        "and",
        "or",
        "but",
        "called",
        "named",
        "titled",
        "labeled",
        "labelled",
        "button",
        "tab",
        "link",
        "menu",
        "icon",
        "field",
        "box",
        "window",
        "app",
        "application",
        "file",
        "folder",
    }
)
_TRAILING_INCOMPLETE_CHARS = frozenset("-/:,@#([{")
_TRAIL_PUNCT_RE = re.compile(r"[.!?]+$")


def levenshtein_similarity(a: str, b: str) -> float:
    """Return normalized Levenshtein similarity in ``[0.0, 1.0]`` (pure stdlib)."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    dist = prev[lb]
    return max(0.0, 1.0 - (dist / float(max(la, lb))))


def _norm_partial(text: str) -> str:
    cleaned = clean_transcript(text)
    if not cleaned:
        return ""
    low = _TRAIL_PUNCT_RE.sub("", cleaned.strip().lower()).strip()
    return " ".join(low.split())


@dataclass
class SpeculationPolicy:
    """Gating rules for starting, keeping, or cancelling mid-utterance speculation."""

    min_words: int = 2
    min_chars: int = 8
    min_similarity: float = 0.9
    risky_countdown_s: float = 3.0

    def is_safe_mid_sentence(self, verb: str) -> bool:
        """Return True iff ``verb`` is safe to execute speculatively before turn end."""
        norm = (verb or "").strip().lower()
        return norm in SAFE_MID_SENTENCE_VERBS

    def ends_inside_target(self, partial: str) -> bool:
        """Return True if ``partial`` appears to end mid-target or mid-phrase."""
        cleaned = clean_transcript(partial)
        if not cleaned:
            return True
        stripped = cleaned.strip()
        # Unclosed quotes or brackets mean target name is still being spoken.
        if stripped.count('"') % 2 == 1:
            return True
        if stripped.count("(") > stripped.count(")") or stripped.count("[") > stripped.count("]"):
            return True
        if stripped[-1] in _TRAILING_INCOMPLETE_CHARS:
            return True
        words = stripped.lower().rstrip(".,;?!").split()
        if not words:
            return True
        last_word = words[-1].strip("\"'")
        # Single-word trailing target nouns ("click the", "open app", "scroll to") wait for completion.
        if last_word in _TRAILING_TARGET_WORDS:
            # Allow complete two-word noun phrases only when the preceding word is NOT a verb/determiner
            # e.g. "click the" -> True, "open the file" -> True ("file" might be followed by filename),
            # while "scroll down" -> False.
            return True
        return False

    def can_start_speculative(self, partial: str) -> bool:
        """Return True when ``partial`` has enough stable signal to start speculating."""
        cleaned = clean_transcript(partial)
        if not cleaned or is_stop(cleaned):
            return False
        if len(cleaned) < self.min_chars:
            return False
        words = cleaned.split()
        # Allow non-space CJK strings once char count meets min_chars.
        if len(words) < self.min_words and cleaned.isascii():
            return False
        if self.ends_inside_target(cleaned):
            return False
        return True

    def should_cancel_on_update(self, prev: str, curr: str) -> bool:
        """Return True if speculative work started on ``prev`` should be cancelled on ``curr``."""
        p = _norm_partial(prev)
        c = _norm_partial(curr)
        if not c or is_stop(curr):
            return True
        if not p:
            return False
        if p == c:
            return False

        # Prefix divergence check: leading intent word or opening prefix changed.
        p_words = p.split()
        c_words = c.split()
        if p_words and c_words and p_words[0] != c_words[0]:
            return True

        sim = levenshtein_similarity(p, c)
        if sim < self.min_similarity:
            return True

        # Check prefix divergence on the overlapping span.
        overlap = min(len(p), len(c))
        if overlap > 0 and levenshtein_similarity(p[:overlap], c[:overlap]) < self.min_similarity:
            return True

        return False


__all__ = [
    "SAFE_MID_SENTENCE_VERBS",
    "levenshtein_similarity",
    "SpeculationPolicy",
]
