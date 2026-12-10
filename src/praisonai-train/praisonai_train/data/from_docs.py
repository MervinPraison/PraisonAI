"""Documents to training data: PDF / text / Markdown / HTML -> Q&A rows.

The same idea as Unsloth's synthetic-data guide (Meta's synthetic-data-kit:
ingest -> chunk -> generate Q&A with an LLM -> save), as one small built-in
pipeline with no extra install for text, Markdown and HTML (PDF needs
``pypdf``). The model is any OpenAI-compatible chat endpoint: local Ollama by
default (``http://localhost:11434/v1``), or ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``.

Each document is cut into chunks; the model writes question/answer pairs from
one chunk at a time. A pair is kept only when its answer is grounded in the
chunk (most of the answer's words appear in it), and a question is kept once.

Formats (both load directly in ``praisonai-train llm`` SFT):

* ``qa``: Alpaca rows ``{instruction, input, output}``.
* ``sft``: chat rows ``{messages: [system?, user, assistant]}``.
"""
from __future__ import annotations

import html
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from praisonai_train.data._util import norm

TEXT_EXTENSIONS = (".txt", ".md", ".markdown", ".rst", ".text")
HTML_EXTENSIONS = (".html", ".htm")
SUPPORTED = (*TEXT_EXTENSIONS, *HTML_EXTENSIONS, ".pdf")
FORMATS = ("qa", "sft")
DEFAULT_ENDPOINT = "http://localhost:11434/v1"
DEFAULT_MODEL = "llama3.2"

SYSTEM_PROMPT = (
    "You write question and answer pairs for training a model. Use only facts "
    "stated in the text the user gives. Each question must make sense on its own, "
    "without the text in front of the reader. Each answer is one or two full sentences "
    "that restate what was asked and use the text's own facts and numbers. Reply with JSON only.")


def read_document(path: str) -> str:
    """The text of one document (PDF needs ``pypdf``)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{path}: file not found.")
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"{path}: {ext or 'no extension'} is not supported "
                         f"(supported: {', '.join(SUPPORTED)}).")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("Reading a PDF needs pypdf: pip install pypdf") from None
        text = "\n\n".join((page.extract_text() or "") for page in PdfReader(str(p)).pages)
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
        if ext in HTML_EXTENSIONS:
            text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
            text = re.sub(r"(?s)<[^>]+>", " ", text)
            text = re.sub(r"[ \t]+", " ", html.unescape(text))
    if not text.strip():
        raise ValueError(f"{path}: the document has no text (a scanned PDF needs OCR first).")
    return text


def chunk_text(text: str, size: int = 3000, overlap: int = 200) -> List[str]:
    """Pieces of at most ``size`` characters, cut at paragraph, then line, then word
    boundaries; each next piece starts ``overlap`` characters before the cut."""
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be at least 100 and overlap must be smaller than the size "
                         f"(got size={size}, overlap={overlap}).")
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        while 0 < start < len(text) and not text[start - 1].isspace():
            start += 1  # begin on a word, not inside one
    return chunks


def make_chat(model: str = DEFAULT_MODEL, endpoint: Optional[str] = None,
              api_key: Optional[str] = None, timeout: int = 300,
              temperature: float = 0.3) -> Callable[[List[dict]], str]:
    """``chat(messages) -> reply text`` against an OpenAI-compatible endpoint."""
    base = (endpoint or os.environ.get("OPENAI_BASE_URL") or DEFAULT_ENDPOINT).rstrip("/")
    key = api_key or os.environ.get("OPENAI_API_KEY") or "ollama"  # Ollama ignores it

    def chat(messages: List[dict]) -> str:
        for json_mode in (True, False):  # some servers reject response_format
            body = {"model": model, "messages": messages, "temperature": temperature}
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(
                f"{base}/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as exc:
                if json_mode and exc.code == 400:
                    continue
                raise
        return ""

    return chat


def _prompt(chunk: str, n: int) -> List[dict]:
    user = (f"Write {n} different question and answer pairs from the text below. "
            'Reply as JSON: {"pairs": [{"question": "...", "answer": "..."}]}\n\n'
            f"TEXT:\n{chunk}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_pairs(raw: str) -> List[Tuple[str, str]]:
    """(question, answer) pairs from a model reply: an object with ``pairs``, a bare
    list, or either inside a code fence. Entries missing a field are dropped."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    data = None
    for candidate in (text, *(m.group(0) for m in re.finditer(r"\{.*\}|\[.*\]", text, re.S))):
        try:
            data = json.loads(candidate)
            break
        except ValueError:
            continue
    if isinstance(data, dict):
        data = data.get("pairs") or data.get("qa_pairs") or data.get("questions") or []
    out = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict):
            q, a = item.get("question"), item.get("answer")
            if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
                out.append((q.strip(), a.strip()))
    return out


_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def grounded(answer: str, chunk: str, minimum: float = 0.6) -> bool:
    """True when at least ``minimum`` of the answer's content words (4+ letters,
    or any number) appear in the chunk."""
    words = {w.lower() for w in _WORD.findall(answer) if len(w) >= 4 or w.isdigit()}
    if not words:
        return True
    have = {w.lower() for w in _WORD.findall(chunk)}
    return len(words & have) / len(words) >= minimum


def _row(fmt: str, q: str, a: str, system: Optional[str]) -> dict:
    if fmt == "qa":
        return {"instruction": q, "input": "", "output": a}
    turns = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return {"messages": ([{"role": "system", "content": system}] if system else []) + turns}


def build_rows(paths: Sequence[str], *, fmt: str = "qa", chat: Optional[Callable] = None,
               model: str = DEFAULT_MODEL, endpoint: Optional[str] = None,
               pairs_per_chunk: int = 3, chunk_size: int = 3000, overlap: int = 200,
               min_grounded: float = 0.6, max_rows: Optional[int] = None,
               system: Optional[str] = None,
               on_chunk: Optional[Callable[[int, int], None]] = None) -> Tuple[List[dict], Dict]:
    """Rows and run stats for ``paths``. See the module docstring for the formats."""
    if fmt not in FORMATS:
        raise ValueError(f"format must be {' or '.join(FORMATS)}, got {fmt!r}.")
    if pairs_per_chunk < 1:
        raise ValueError("pairs per chunk must be at least 1.")
    docs = [(p, chunk_text(read_document(p), chunk_size, overlap)) for p in paths]  # all read first
    chat = chat or make_chat(model=model, endpoint=endpoint)
    total = sum(len(c) for _, c in docs)
    stats = {"documents": len(docs), "chunks": 0, "rows": 0, "duplicates": 0,
             "ungrounded": 0, "failed_chunks": 0, "format": fmt, "model": model,
             "sources": {}}
    rows: List[dict] = []
    seen, last_error = set(), None
    for path, chunks in docs:
        stats["sources"][path] = 0
        for chunk in chunks:
            if max_rows and len(rows) >= max_rows:
                break
            stats["chunks"] += 1
            if on_chunk:
                on_chunk(stats["chunks"], total)
            try:
                pairs = parse_pairs(chat(_prompt(chunk, pairs_per_chunk)))
            except (OSError, ValueError) as exc:  # URLError and timeouts are OSError
                stats["failed_chunks"] += 1
                last_error = exc
                continue
            for q, a in pairs:
                if max_rows and len(rows) >= max_rows:
                    break
                if not grounded(a, chunk, min_grounded):
                    stats["ungrounded"] += 1
                elif norm(q) in seen:
                    stats["duplicates"] += 1
                else:
                    seen.add(norm(q))
                    rows.append(_row(fmt, q, a, system))
                    stats["sources"][path] += 1
    if stats["chunks"] and stats["failed_chunks"] == stats["chunks"]:
        raise RuntimeError(f"Every model call failed; last error: {last_error}. Is the model "
                           f"server running at {endpoint or os.environ.get('OPENAI_BASE_URL') or DEFAULT_ENDPOINT}?")
    stats["rows"] = len(rows)
    return rows, stats
