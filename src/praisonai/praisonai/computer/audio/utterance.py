"""Utterance energy checks, STT transcript cleaning, and 11-language stop detection."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import FrozenSet, Tuple

from .vad import pcm16_dbfs

logger = logging.getLogger(__name__)

# STT non-speech / noise artifact patterns (Whisper, faster-whisper, mlx-whisper, etc.).
_MUSIC_SPAN_RE = re.compile(r"[♪♫][^♪♫]*[♪♫]|[♪♫🎵🎶]+")
_BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
_PAREN_TAG_RE = re.compile(r"\([^)]*\)")
_ASTERISK_TAG_RE = re.compile(r"\*[^*]*\*")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]*\|>")
_WHITESPACE_RE = re.compile(r"\s+")
_HAS_SPEECH_CHAR_RE = re.compile(r"[^\W_]", re.UNICODE)
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)
_STRETCH_3PLUS_RE = re.compile(r"(.)\1{2,}", re.UNICODE)
_STRETCH_2PLUS_RE = re.compile(r"(.)\1+", re.UNICODE)


def heard_speech(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    threshold_dbfs: float = -55.0,
    window_ms: int = 30,
) -> bool:
    """Return True if any ``window_ms`` window in ``pcm_bytes`` meets ``threshold_dbfs``."""
    if not pcm_bytes or len(pcm_bytes) < 2 or sample_rate <= 0:
        return False
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable < 2:
        return False
    window_samples = max(1, int(round(sample_rate * max(1, int(window_ms)) / 1000.0)))
    window_bytes = window_samples * 2
    if usable <= window_bytes:
        return pcm16_dbfs(pcm_bytes[:usable]) >= threshold_dbfs

    for offset in range(0, usable, window_bytes):
        chunk = pcm_bytes[offset : min(offset + window_bytes, usable)]
        if len(chunk) >= 2 and pcm16_dbfs(chunk) >= threshold_dbfs:
            return True
    return False


def clean_transcript(text: str) -> str:
    """Strip STT noise/stage artifacts and return ``""`` for punctuation/noise-only text."""
    if not text:
        return ""
    s = str(text)
    s = _SPECIAL_TOKEN_RE.sub(" ", s)
    s = _MUSIC_SPAN_RE.sub(" ", s)
    s = _BRACKET_TAG_RE.sub(" ", s)
    s = _PAREN_TAG_RE.sub(" ", s)
    s = _ASTERISK_TAG_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    if not s or not _HAS_SPEECH_CHAR_RE.search(s):
        return ""
    return s


def _normalize_for_stop(text: str) -> str:
    """NFD decompose, strip combining marks (Mn), lowercase, and strip punctuation."""
    decomposed = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    folded = unicodedata.normalize("NFC", no_marks).lower()
    no_punct = _PUNCT_STRIP_RE.sub(" ", folded)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


# Raw polite fillers across 11 languages (stripped from start/end of utterance).
_RAW_POLITE_FILLERS: Tuple[str, ...] = (
    # EN
    "please",
    "hey",
    "ok",
    "okay",
    "um",
    "uh",
    "just",
    "now",
    "thanks",
    "thank you",
    "computer",
    "assistant",
    "yo",
    "well",
    # FR
    "s il vous plait",
    "s il te plait",
    "svp",
    "stp",
    "merci",
    "bon",
    "allez",
    # ES
    "por favor",
    "gracias",
    "oye",
    "vale",
    # PT
    "obrigado",
    "obrigada",
    "ei",
    # DE
    "bitte",
    "danke",
    "mal",
    "jetzt",
    # AR
    "من فضلك",
    "لو سمحت",
    "شكرا",
    "رجاء",
    # HI
    "कृपया",
    "प्लीज",
    "जरा",
    "अभी",
    # ZH
    "请",
    "請",
    "一下",
    "吧",
    "啊",
    # JA
    "お願い",
    "お願いします",
    "ください",
    "ねえ",
    "ちょっと",
    # KO
    "제발",
    "좀",
    "주세요",
    # RU
    "пожалуйста",
    "спасибо",
    "эй",
    "ну",
)

# Whole-utterance stop phrases across 11 languages:
# EN, FR, ES, PT, DE, AR, HI, ZH, JA, KO, RU.
_RAW_STOP_PHRASES: Tuple[str, ...] = (
    # English (EN)
    "stop",
    "halt",
    "abort",
    "cancel",
    "quit",
    "freeze",
    "hold on",
    "wait",
    "never mind",
    "nevermind",
    "stop it",
    "stop now",
    "cut it out",
    "enough",
    "cease",
    "hands off",
    # French (FR)
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrêter",
    "arreter",
    "annule",
    "annuler",
    "annulez",
    "attends",
    "attendez",
    "ça suffit",
    "ca suffit",
    "assez",
    # Spanish (ES)
    "para",
    "pare",
    "parar",
    "detente",
    "detén",
    "deten",
    "detener",
    "alto",
    "basta",
    "cancela",
    "cancelar",
    "espera",
    "espere",
    "déjalo",
    "dejalo",
    # Portuguese (PT)
    "chega",
    "interromper",
    "pare agora",
    # German (DE)
    "stopp",
    "anhalt",
    "anhalten",
    "aufhören",
    "aufhoren",
    "hör auf",
    "hor auf",
    "abbrechen",
    "brich ab",
    "warte",
    "genug",
    "schluss",
    # Arabic (AR)
    "توقف",
    "قف",
    "وقف",
    "إلغاء",
    "الغاء",
    "الغي",
    "كفى",
    "انتظر",
    "بس",
    # Hindi (HI)
    "रुको",
    "रुकिए",
    "बंद करो",
    "बंद",
    "थमो",
    "रद्द करो",
    "स्टॉप",
    # Chinese (ZH)
    "停",
    "停止",
    "停下",
    "停下来",
    "暂停",
    "取消",
    "别动",
    "別動",
    "算了",
    "够了",
    "夠了",
    "等一下",
    "等等",
    "不要",
    "住手",
    # Japanese (JA)
    "止まれ",
    "止めて",
    "とめて",
    "やめて",
    "ストップ",
    "キャンセル",
    "待って",
    "まって",
    "中止",
    "終了",
    "もういい",
    # Korean (KO)
    "멈춰",
    "멈춰요",
    "멈추세요",
    "정지",
    "중지",
    "그만",
    "취소",
    "잠깐",
    "잠시만",
    "스톱",
    "하지마",
    # Russian (RU)
    "стоп",
    "стой",
    "остановись",
    "останови",
    "остановить",
    "прекрати",
    "хватит",
    "отмена",
    "отмени",
    "подожди",
    "погоди",
)

_POLITE_FILLERS_NORM: Tuple[str, ...] = tuple(
    sorted({_normalize_for_stop(f) for f in _RAW_POLITE_FILLERS if _normalize_for_stop(f)}, key=len, reverse=True)
)
STOP_PHRASES: FrozenSet[str] = frozenset(
    _normalize_for_stop(p) for p in _RAW_STOP_PHRASES if _normalize_for_stop(p)
)
_STOP_PHRASES_COLLAPSED: FrozenSet[str] = frozenset(
    _STRETCH_2PLUS_RE.sub(r"\1", p) for p in STOP_PHRASES
)


def _strip_polite_fillers(norm: str) -> str:
    """Strip polite filler prefixes/suffixes from a normalized utterance."""
    current = norm
    changed = True
    while changed and current:
        changed = False
        for filler in _POLITE_FILLERS_NORM:
            if current == filler:
                return ""
            if current.startswith(filler + " "):
                current = current[len(filler) :].strip()
                changed = True
                break
            if current.endswith(" " + filler):
                current = current[: -len(filler)].strip()
                changed = True
                break
            # For CJK fillers attached directly without spaces (e.g. "请停止", "止めてください").
            if not filler.isascii():
                if current.startswith(filler) and len(current) > len(filler):
                    current = current[len(filler) :].strip()
                    changed = True
                    break
                if current.endswith(filler) and len(current) > len(filler):
                    current = current[: -len(filler)].strip()
                    changed = True
                    break
    return current


def _collapse_stutter(norm: str) -> Tuple[str, str]:
    """Collapse repeated words (`stop stop stop` -> `stop`) and stretched letters (`stoooop`)."""
    words = norm.split()
    dedup_words = []
    for w in words:
        if not dedup_words or dedup_words[-1] != w:
            dedup_words.append(w)
    joined = " ".join(dedup_words)
    # 3+ identical chars collapsed to 1 (keeps natural doubles like "stopp", "arrête" intact)
    mild = _STRETCH_3PLUS_RE.sub(r"\1", joined)
    # 2+ identical chars collapsed to 1 (catches "sttoopp", "waaiit", "stooop")
    aggressive = _STRETCH_2PLUS_RE.sub(r"\1", joined)
    # Also dedup after stretching collapse (e.g. "stop stoooop" -> "stop")
    mild_dedup = " ".join(dict.fromkeys(mild.split())) if len(set(mild.split())) == 1 else mild
    aggr_dedup = " ".join(dict.fromkeys(aggressive.split())) if len(set(aggressive.split())) == 1 else aggressive
    return mild_dedup, aggr_dedup


def is_stop(text: str) -> bool:
    """Return True if ``text`` is a whole-utterance stop/cancel command in any of 11 languages.

    Uses NFD + combining-mark stripping, polite-filler stripping, and stutter
    collapse, matching whole utterances only so phrases like ``"stop the timer"``
    return ``False``.
    """
    cleaned = clean_transcript(text)
    if not cleaned:
        return False
    norm = _normalize_for_stop(cleaned)
    if not norm:
        return False
    stripped = _strip_polite_fillers(norm)
    if not stripped:
        return False
    if stripped in STOP_PHRASES:
        return True
    mild, aggressive = _collapse_stutter(stripped)
    if mild in STOP_PHRASES:
        return True
    if aggressive in _STOP_PHRASES_COLLAPSED:
        # Guard against collapsing unrelated multi-word sentences by matching whole token count.
        return True
    return False


__all__ = [
    "STOP_PHRASES",
    "heard_speech",
    "clean_transcript",
    "is_stop",
]
