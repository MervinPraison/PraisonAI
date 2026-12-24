"""Run ripgrep under the agent's read rules (shared by the search tools)."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
from typing import Iterator, List, Sequence, Tuple

from .path_safety import may_read, read_filter, skip_globs


def rg_skip_args(rg: str, path: str, filters: Sequence[str] = ()) -> Tuple[List[str], int, bool]:
    """Return ripgrep arguments that leave out the files under *path* that read rules refuse.

    Also returns the number of those files, and whether ripgrep could list only
    a part of the tree. *filters* are the ``--glob`` arguments of the search.
    The files are listed first, so the number does not depend on the pattern.
    """
    if read_filter.get() is None:
        return [], 0, False
    listing = subprocess.run([rg, "--files", "--null", *filters, "--", path],
                             capture_output=True, timeout=30, check=False)
    globs, skipped = skip_globs(
        (os.path.abspath(os.fsdecode(f)) for f in listing.stdout.split(b"\0")[:-1]),
        os.path.abspath(path))
    return [a for g in globs for a in ("--glob", g)], skipped, listing.returncode not in (0, 1)


def rg_matches(stdout: bytes) -> Iterator[Tuple[str, int, str]]:
    """Yield ``(path, line number, text)`` from ``rg --json`` output.

    Every path is checked against the read rules here as well, because the tree
    may have changed since :func:`rg_skip_args` listed it.
    """
    def _raw(value: dict) -> bytes:  # not valid UTF-8 comes as base64
        return base64.b64decode(value["bytes"]) if "bytes" in value else value["text"].encode()

    shown = {}
    for line in io.BytesIO(stdout):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") != "match":
            continue
        data = event["data"]
        path = os.fsdecode(_raw(data["path"]))
        if path not in shown:
            shown[path] = may_read(os.path.abspath(path))
        if shown[path]:
            yield path, data["line_number"], _raw(data["lines"]).decode("utf-8", "replace").rstrip("\r\n")
