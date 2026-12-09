"""No personal information in anything pushed. ``scrub(text)`` removes home /
temp paths, host names and SSH aliases, the OS user, emails, user@host, IPs and
tokens; ``check_folder`` refuses a push naming file and line. Override:
``allow_personal_info: true`` or ``--allow-personal-info`` (logged)."""
from __future__ import annotations

import getpass
import logging
import os
import re
import socket
from typing import Mapping

PATTERNS = (
    ("token", r"\b(?:hf|sk|ghp|gho|ghs|ghu|github_pat)[-_][A-Za-z0-9_-]{16,}"),
    ("path", r"(?:[A-Za-z]:\\Users|(?<![\w.])(?:/Users|/home|/root|/tmp|/private|/var/folders)\b|(?<!\w)~/)[^\s\"'`),\]]*"),
    ("email", r"\b[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b"),
    ("ssh", r"\b[\w.-]+@[\w-]+\b"),
    ("ip", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
)
SCRUB_EXT = (".md", ".json", ".jinja", ".yaml", ".yml")  # cards and configs: pushed as scrubbed copies
TEXT_EXT = SCRUB_EXT + (".txt", ".py", ".cfg", ".toml")  # the rest is scanned; a leak refuses the push
NEVER_PUSHED = ("*training_args.bin",)  # pickled TrainingArguments: output_dir, run_name, hub_token
COMMON = {"ubuntu", "admin", "root", "user", "runner", "localhost", "default", "server", "ec2-user"}
SKIP = ("tokenizer.json", "vocab.json", "merges.txt", "vocab.txt")  # token lists, no run data
PUBLIC_HOSTS = ("github.com", "gitlab.com", "huggingface.co", "hf.co", "bitbucket.org")
SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)


class PersonalInfoError(ValueError):  # a file about to be pushed holds personal information
    """See check_folder."""


def _names() -> list[tuple[str, str]]:  # host names, SSH aliases, the user, secret env values
    host = socket.gethostname()
    out = [("host", h) for h in {host, host.split(".")[0]}]
    ssh = os.path.join(os.path.expanduser("~"), ".ssh", "config")
    if os.path.isfile(ssh):
        with open(ssh) as fh:
            out += [("host", a) for ln in fh if ln.strip().lower().startswith("host ")
                    for a in ln.split()[1:] if len(a) >= 5 and not any(c in a for c in "*?!")
                    and not a.endswith(PUBLIC_HOSTS)]
    out += [("user", getpass.getuser())] + [("token", v) for k, v in os.environ.items() if SECRET_ENV.search(k) and len(v) >= 8]
    return [(k, w) for k, w in out if len(w) >= 3 and w.lower() not in COMMON]


def _rules():  # tokens first, then exact words, then the looser patterns
    words = [(k, r"(?<![\w-])" + re.escape(w) + r"(?![\w-])") for k, w in _names()]
    return [(k, re.compile(p)) for k, p in list(PATTERNS[:1]) + words + list(PATTERNS[1:])]


def scrub(text: str) -> str:
    for kind, rx in _rules():
        text = rx.sub("<local path>" if kind == "path" else "<redacted>", text)
    return text


def leaks(text: str) -> list[tuple[int, str]]:
    rules = _rules()
    return [(n, kind) for n, line in enumerate(text.splitlines(), 1)
            for kind, rx in rules if rx.search(line)][:20]


def allowed(config: Mapping) -> bool:
    on = str(config.get("allow_personal_info") or
             os.environ.get("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO", "")).lower() in ("1", "true", "yes", "on")
    if on:
        logging.getLogger(__name__).warning("allow_personal_info is on: pushing without the personal-info check.")
    return on


def check_folder(folder: str, config: Mapping) -> dict[str, bytes]:
    """Scrubbed copies of the SCRUB_EXT files to push; refuses on personal info anywhere else."""
    staged, found = {}, []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            path, rel = os.path.join(root, name), os.path.relpath(os.path.join(root, name), folder)
            if name in SKIP or not name.endswith(TEXT_EXT) or os.path.getsize(path) > 20 << 20:
                continue
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            if name.endswith(SCRUB_EXT):
                staged[rel] = scrub(text).encode()
            else:
                found += [f"{rel}:{n} ({kind})" for n, kind in leaks(text)]
    if found and not allowed(config):
        raise PersonalInfoError("Not pushed: personal information in " + ", ".join(found[:10]) +
                                ". Remove it, or set allow_personal_info: true to push anyway.")
    return staged


_GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_metadata(path: str) -> list[tuple[str, str]]:
    """String metadata of a GGUF file, ``tokenizer.*`` keys (the vocab) left out.
    Nested arrays are walked; a bad header, an unknown value type or a short
    file raises ValueError (the caller refuses: it fails closed)."""
    import struct
    out: list[tuple[str, str]] = []
    with open(path, "rb") as fh:
        def unpack(fmt):
            size = struct.calcsize(fmt)
            data = fh.read(size)
            if len(data) != size:
                raise ValueError("GGUF file ends early")
            return struct.unpack(fmt, data)

        def text():
            return fh.read(unpack("<Q")[0]).decode("utf-8", "replace")

        def value(kind, key, keep):
            if kind == 8:
                v = text()
                out.extend([(key, v)] if keep else [])
            elif kind == 9:
                item, n = unpack("<IQ")
                if item in _GGUF_SIZES:
                    fh.seek(_GGUF_SIZES[item] * n, 1)
                else:
                    for _ in range(n):
                        value(item, key, keep)
            elif kind in _GGUF_SIZES:
                fh.seek(_GGUF_SIZES[kind], 1)
            else:
                raise ValueError(f"unknown GGUF value type {kind} for {key}")

        if fh.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        for _ in range(unpack("<IQQ")[2]):
            key = text()
            value(unpack("<I")[0], key, not key.startswith("tokenizer."))
    return out


def check_gguf(path: str, config: Mapping) -> None:
    """Refuse a GGUF whose metadata (not its vocab) holds personal information."""
    try:
        meta = gguf_metadata(path)
    except (ValueError, OSError) as exc:  # unreadable: refuse, never pass unchecked
        meta, found = [], [f"{os.path.basename(path)} (could not read GGUF metadata: {exc})"]
    else:
        found = []
    found += [f"{os.path.basename(path)} {key} ({kind})" for key, value in meta
              for _n, kind in leaks(value)]
    if found and not allowed(config):
        raise PersonalInfoError("Not pushed: personal information in " + ", ".join(found[:10]) +
                                ". Remove it, or set allow_personal_info: true to push anyway.")
