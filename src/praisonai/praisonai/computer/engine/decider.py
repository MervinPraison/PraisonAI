"""Calibrated 1-token System-1 decision readout with fail-closed safety.

Computes calibrated probabilities over legal symbols ONLY using ``top_logprobs``
(filling absent legal symbols with ``min(table) - 1.0``), applies per-field
temperature scaling, and fails closed whenever logprobs are missing or the
emitted symbol is illegal.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Calibrated temperature tables for System-1 1-token decider models.
# Lookup hierarchy: f"{kind}:{language}" -> kind -> "default" -> default_temperature.
BUILTIN_CALIBRATIONS: Dict[str, Dict[str, float]] = {
    "deem-4b": {
        "default": 1.15,
        "verify": 1.10,
        "verify:en": 1.08,
        "confirm": 1.25,
        "confirm:en": 1.22,
        "route": 1.05,
        "route:en": 1.02,
        "risk": 1.30,
        "risk:en": 1.28,
        "a11y_pick": 1.12,
        "a11y_pick:en": 1.10,
        "stop": 1.05,
    },
    "karar-4b": {
        "default": 1.20,
        "verify": 1.16,
        "verify:tr": 1.12,
        "verify:en": 1.18,
        "confirm": 1.32,
        "confirm:tr": 1.28,
        "confirm:en": 1.35,
        "route": 1.10,
        "route:tr": 1.06,
        "risk": 1.35,
        "risk:tr": 1.30,
        "a11y_pick": 1.15,
        "a11y_pick:tr": 1.12,
        "stop": 1.08,
    },
    "wahler-4b": {
        "default": 1.18,
        "verify": 1.14,
        "verify:de": 1.10,
        "verify:en": 1.16,
        "confirm": 1.28,
        "confirm:de": 1.24,
        "confirm:en": 1.30,
        "route": 1.08,
        "route:de": 1.04,
        "risk": 1.32,
        "risk:de": 1.26,
        "a11y_pick": 1.14,
        "a11y_pick:de": 1.10,
        "stop": 1.06,
    },
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_text(text: str) -> Tuple[str, ...]:
    return tuple(_TOKEN_RE.findall((text or "").lower()))


def _flatten_nodes(nodes: Any) -> List[Any]:
    raw_nodes = getattr(nodes, "nodes", nodes)
    flat: List[Any] = []
    if not raw_nodes:
        return flat
    stack = list(reversed(raw_nodes))
    while stack:
        node = stack.pop()
        flat.append(node)
        children = getattr(node, "children", None)
        if children:
            stack.extend(reversed(children))
    return flat


def rank_a11y_nodes(
    instruction: str,
    nodes: Any,
    *,
    top_k: int = 9,
) -> List[Any]:
    """Rank A11y nodes by token overlap + ``difflib.SequenceMatcher`` + focus boost.

    Returns up to ``top_k`` highest-scoring nodes (descending score, stable
    tie-breaking). Skips ``secure=True`` nodes so password fields are never
    promoted into decision prompts.
    """
    limit = int(top_k)
    if limit <= 0:
        return []
    flat = _flatten_nodes(nodes)
    if not flat:
        return []

    instr_norm = (instruction or "").strip().lower()
    instr_tokens = set(_tokenize_text(instr_norm))

    scored: List[Tuple[float, int, Any]] = []
    for idx, node in enumerate(flat):
        if bool(getattr(node, "secure", False)):
            continue
        name = str(getattr(node, "name", "") or "")
        role = str(getattr(node, "role", "") or "")
        value = str(getattr(node, "value", "") or "")
        ref_id = str(getattr(node, "ref_id", "") or "")

        primary_text = name.strip().lower()
        combined_text = " ".join(p for p in (name, role, value, ref_id) if p).strip().lower()
        node_tokens = set(_tokenize_text(combined_text))

        overlap = 0.0
        if instr_tokens and node_tokens:
            inter = len(instr_tokens & node_tokens)
            union = len(instr_tokens | node_tokens)
            recall = inter / float(len(instr_tokens))
            jaccard = inter / float(union) if union else 0.0
            overlap = 0.65 * recall + 0.35 * jaccard

        seq_target = primary_text or combined_text
        seq_ratio = (
            difflib.SequenceMatcher(None, instr_norm, seq_target).ratio()
            if instr_norm and seq_target
            else 0.0
        )
        if primary_text and instr_norm and (primary_text in instr_norm or instr_norm in primary_text):
            seq_ratio = max(seq_ratio, 0.85)

        focus_boost = 0.25 if bool(getattr(node, "focused", False)) else 0.0
        enabled_mult = 1.0 if bool(getattr(node, "enabled", True)) else 0.25

        score = (0.55 * overlap + 0.45 * seq_ratio + focus_boost) * enabled_mult
        scored.append((score, -idx, node))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:limit]]


class MalformedDecision(Exception):
    """Raised when a System-1 decision response lacks valid logprobs or legal symbols."""


@dataclass(frozen=True)
class DeciderResult:
    """Calibrated single-token decision result."""

    symbol: str
    probability: float
    probs: Dict[str, float] = field(default_factory=dict)
    raw: Any = None
    fail_closed: bool = False


def _coerce_logprob_table(raw_table: Any) -> Dict[str, float]:
    table: Dict[str, float] = {}
    if isinstance(raw_table, Mapping):
        for k, v in raw_table.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                key = str(k).strip()
                val = float(v)
                if key not in table or val > table[key]:
                    table[key] = val
    elif isinstance(raw_table, Sequence) and not isinstance(raw_table, (str, bytes)):
        for item in raw_table:
            if isinstance(item, Mapping) and "token" in item and "logprob" in item:
                lp_val = item["logprob"]
                if isinstance(lp_val, (int, float)) and not isinstance(lp_val, bool):
                    key = str(item["token"]).strip()
                    val = float(lp_val)
                    if math.isfinite(val) and (key not in table or val > table[key]):
                        table[key] = val
            else:
                tok = getattr(item, "token", None)
                lp = getattr(item, "logprob", None)
                if (
                    tok is not None
                    and isinstance(lp, (int, float))
                    and not isinstance(lp, bool)
                    and math.isfinite(float(lp))
                ):
                    key = str(tok).strip()
                    val = float(lp)
                    if key not in table or val > table[key]:
                        table[key] = val
    return table


def _extract_top_logprobs(raw: Any) -> Tuple[Optional[str], Dict[str, float]]:
    """Extract ``(chosen_token, {token: logprob})`` from raw dict, Ollama, or OpenAI response."""
    if raw is None:
        return None, {}

    if (
        isinstance(raw, Mapping)
        and "choices" not in raw
        and "top_logprobs" not in raw
        and "logprobs" not in raw
        and "response" not in raw
        and "message" not in raw
    ):
        if raw and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw.values()
        ):
            return None, {str(k).strip(): float(v) for k, v in raw.items()}

    chosen: Optional[str] = None
    table: Dict[str, float] = {}

    if isinstance(raw, Mapping):
        if "token" in raw and isinstance(raw["token"], str):
            chosen = raw["token"].strip()
        if "top_logprobs" in raw:
            table = _coerce_logprob_table(raw["top_logprobs"])
            if table:
                return chosen, table

        # Ollama v0.12.11+ native /api/generate & /api/chat shape:
        # {"response": " A", "logprobs": [{"token": " A", "logprob": -0.04, "top_logprobs": [...]}]}
        # {"message": {"content": " A"}, "logprobs": [{"token": " A", "logprob": -0.04, "top_logprobs": [...]}]}
        if "choices" not in raw and (
            "logprobs" in raw or "response" in raw or "message" in raw
        ):
            if chosen is None and isinstance(raw.get("response"), str):
                stripped = raw["response"].strip()
                if stripped:
                    chosen = stripped
            if chosen is None and isinstance(raw.get("message"), Mapping):
                msg_content = raw["message"].get("content")
                if isinstance(msg_content, str):
                    stripped = msg_content.strip()
                    if stripped:
                        chosen = stripped

            ollama_lps = raw.get("logprobs")
            if isinstance(ollama_lps, Sequence) and not isinstance(ollama_lps, (str, bytes)) and ollama_lps:
                first_tok = ollama_lps[0]
                if isinstance(first_tok, Mapping):
                    if chosen is None and isinstance(first_tok.get("token"), str):
                        stripped = first_tok["token"].strip()
                        if stripped:
                            chosen = stripped
                    top_lps = first_tok.get("top_logprobs")
                    if top_lps is not None:
                        table = _coerce_logprob_table(top_lps)
                else:
                    tok_val = getattr(first_tok, "token", None)
                    if chosen is None and isinstance(tok_val, str) and tok_val.strip():
                        chosen = tok_val.strip()
                    top_lps = getattr(first_tok, "top_logprobs", None)
                    if top_lps is not None:
                        table = _coerce_logprob_table(top_lps)
            return chosen, table

        choices = raw.get("choices")
        if isinstance(choices, Sequence) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                msg = first.get("message") or {}
                if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                    chosen = msg["content"].strip()
                elif isinstance(first.get("text"), str):
                    chosen = first["text"].strip()
                lp = first.get("logprobs")
                if isinstance(lp, Mapping):
                    content_lps = lp.get("content")
                    if isinstance(content_lps, Sequence) and content_lps:
                        first_tok = content_lps[0]
                        if isinstance(first_tok, Mapping):
                            if chosen is None and isinstance(first_tok.get("token"), str):
                                chosen = first_tok["token"].strip()
                            table = _coerce_logprob_table(first_tok.get("top_logprobs"))
                    elif "top_logprobs" in lp:
                        top_list = lp["top_logprobs"]
                        if isinstance(top_list, Sequence) and top_list:
                            table = _coerce_logprob_table(top_list[0])
                        else:
                            table = _coerce_logprob_table(top_list)
            return chosen, table

    choices_attr = getattr(raw, "choices", None)
    if choices_attr:
        first = choices_attr[0]
        msg = getattr(first, "message", None)
        if msg is not None and isinstance(getattr(msg, "content", None), str):
            chosen = msg.content.strip()
        lp = getattr(first, "logprobs", None)
        if lp is not None:
            content_lps = getattr(lp, "content", None)
            if content_lps:
                tok0 = content_lps[0]
                if chosen is None and isinstance(getattr(tok0, "token", None), str):
                    chosen = tok0.token.strip()
                table = _coerce_logprob_table(getattr(tok0, "top_logprobs", None))
    return chosen, table


class System1Decider:
    """Calibrated 1-token ``top_logprobs`` decider with fail-closed behavior."""

    def __init__(
        self,
        legal_symbols: Sequence[str],
        *,
        temperatures: Optional[Mapping[str, float]] = None,
        default_temperature: float = 1.0,
        language: str = "en",
        min_confidence: float = 0.0,
        raise_on_malformed: bool = True,
        predict_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        cleaned = tuple(dict.fromkeys(str(s).strip() for s in legal_symbols if str(s).strip()))
        if not cleaned:
            raise ValueError("System1Decider requires at least one legal symbol")
        if default_temperature <= 0.0:
            raise ValueError("default_temperature must be > 0")
        self.legal_symbols = cleaned
        self._legal_set = frozenset(cleaned)
        self.temperatures: Dict[str, float] = {
            str(k): float(v) for k, v in (temperatures or {}).items()
        }
        for k, v in self.temperatures.items():
            if v <= 0.0:
                raise ValueError(f"Temperature for field {k!r} must be > 0 (got {v})")
        self.default_temperature = float(default_temperature)
        self.language = str(language or "en").strip().lower() or "en"
        self.min_confidence = float(min_confidence)
        self.raise_on_malformed = bool(raise_on_malformed)
        self._predict_fn = predict_fn

    @classmethod
    def from_calibration(
        cls,
        name: str = "builtin:deem-4b",
        *,
        language: str = "en",
        legal_symbols: Sequence[str] = ("A", "B"),
        predict_fn: Optional[Callable[..., Any]] = None,
        min_confidence: float = 0.0,
        raise_on_malformed: bool = True,
    ) -> "System1Decider":
        """Build a :class:`System1Decider` from a bundled calibration table or JSON file.

        Supports ``"builtin:deem-4b"``, ``"builtin:karar-4b"``, ``"builtin:wahler-4b"``
        (with or without the ``builtin:`` prefix) or a path to a JSON file containing
        a ``{field: temperature}`` mapping (or ``{"temperatures": {...}}``).
        """
        raw_name = str(name or "builtin:deem-4b").strip()
        key = raw_name[len("builtin:") :].strip() if raw_name.startswith("builtin:") else raw_name
        table: Optional[Mapping[str, float]] = None

        if key in BUILTIN_CALIBRATIONS:
            table = BUILTIN_CALIBRATIONS[key]
        elif raw_name.startswith("builtin:"):
            available = ", ".join(sorted(BUILTIN_CALIBRATIONS.keys()))
            raise ValueError(
                f"Unknown builtin calibration {raw_name!r}; available: {available}"
            )
        elif os.path.isfile(raw_name):
            with open(raw_name, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, Mapping) and isinstance(loaded.get("temperatures"), Mapping):
                table = loaded["temperatures"]
            elif isinstance(loaded, Mapping):
                table = loaded
            else:
                raise ValueError(f"Calibration file {raw_name!r} must contain a JSON object")
        else:
            available = ", ".join(sorted(BUILTIN_CALIBRATIONS.keys()))
            raise ValueError(
                f"Unknown calibration {raw_name!r}; expected builtin ({available}) or file path"
            )

        temps = {str(k): float(v) for k, v in table.items()}
        default_temp = temps.get("default", 1.0)
        return cls(
            legal_symbols=legal_symbols,
            temperatures=temps,
            default_temperature=default_temp,
            language=language,
            min_confidence=min_confidence,
            raise_on_malformed=raise_on_malformed,
            predict_fn=predict_fn,
        )

    def temperature_for(
        self,
        field_name: Optional[str] = None,
        *,
        language: Optional[str] = None,
    ) -> float:
        """Resolve calibrated temperature hierarchically: ``f'{kind}:{lang}' -> kind -> 'default'``."""
        lang = str(language or self.language or "en").strip().lower()
        if field_name:
            lang_key = f"{field_name}:{lang}"
            if lang_key in self.temperatures:
                return self.temperatures[lang_key]
            if field_name in self.temperatures:
                return self.temperatures[field_name]
        if "default" in self.temperatures:
            return self.temperatures["default"]
        return self.default_temperature

    def _fail_closed(self, message: str, raw: Any) -> DeciderResult:
        if self.raise_on_malformed:
            raise MalformedDecision(message)
        logger.warning("System1Decider failing closed: %s", message)
        return DeciderResult(
            symbol="",
            probability=0.0,
            probs={},
            raw=raw,
            fail_closed=True,
        )

    def decide_from_logprobs(
        self,
        raw: Any,
        *,
        field_name: Optional[str] = None,
        language: Optional[str] = None,
        chosen_symbol: Optional[str] = None,
    ) -> DeciderResult:
        """Compute calibrated probabilities over legal symbols from ``top_logprobs``."""
        extracted_chosen, table = _extract_top_logprobs(raw)
        chosen = chosen_symbol.strip() if chosen_symbol is not None else extracted_chosen

        if not table:
            return self._fail_closed("Missing or empty top_logprobs in decision response", raw)

        if chosen is not None and chosen != "" and chosen not in self._legal_set:
            return self._fail_closed(
                f"Illegal decision symbol {chosen!r}; expected one of {self.legal_symbols}",
                raw,
            )

        present_legal = [s for s in self.legal_symbols if s in table]
        if not present_legal:
            return self._fail_closed(
                f"No legal symbols {self.legal_symbols} found in top_logprobs {list(table.keys())}",
                raw,
            )

        min_lp = min(table.values())
        absent_fill = min_lp - 1.0
        temp = self.temperature_for(field_name, language=language)

        scaled: Dict[str, float] = {}
        for sym in self.legal_symbols:
            lp = table[sym] if sym in table else absent_fill
            scaled[sym] = lp / temp

        max_logit = max(scaled.values())
        exps = {sym: math.exp(val - max_logit) for sym, val in scaled.items()}
        denom = sum(exps.values())
        probs = {sym: exps[sym] / denom for sym in self.legal_symbols}

        best_sym = max(self.legal_symbols, key=lambda s: probs[s])
        best_prob = probs[best_sym]
        below_floor = best_prob < self.min_confidence

        return DeciderResult(
            symbol=best_sym,
            probability=best_prob,
            probs=probs,
            raw=raw,
            fail_closed=below_floor,
        )

    def decide(
        self,
        prompt: str,
        *,
        field_name: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs: Any,
    ) -> DeciderResult:
        """Invoke ``predict_fn`` and return a calibrated :class:`DeciderResult`."""
        if self._predict_fn is None:
            return self._fail_closed("No predict_fn configured on System1Decider", None)
        raw = self._predict_fn(prompt, **kwargs)
        return self.decide_from_logprobs(raw, field_name=field_name, language=language)

    def decide_via_system_one(
        self,
        *,
        state: Mapping[str, Any],
        question_name: str,
        instructions: str,
        criteria: Mapping[str, str],
        model: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> DeciderResult:
        """Compose ``praisonaiagents.decisions.system_one`` when available."""
        from praisonaiagents.decisions.system_one import choice_question, system_one

        res = system_one(
            state=state,
            questions={question_name: choice_question(instructions, criteria)},
            model=model,
            api_base=api_base,
        )
        choice = res.choice(question_name)
        conf = res.confidence(question_name)
        if not choice or choice not in self._legal_set:
            return self._fail_closed(
                f"system_one returned illegal choice {choice!r}",
                res.raw,
            )
        prob = float(conf) if conf is not None else 1.0
        probs = {
            s: (prob if s == choice else max(0.0, (1.0 - prob) / max(len(self.legal_symbols) - 1, 1)))
            for s in self.legal_symbols
        }
        return DeciderResult(
            symbol=choice,
            probability=prob,
            probs=probs,
            raw=res.raw,
            fail_closed=prob < self.min_confidence,
        )


__all__ = [
    "BUILTIN_CALIBRATIONS",
    "MalformedDecision",
    "DeciderResult",
    "System1Decider",
    "rank_a11y_nodes",
]
