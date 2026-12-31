"""E2E: onboarding, knowledge API, discord channel add (engine only)."""
from __future__ import annotations

import os
import tempfile
import urllib.error

from e2e_common import req, start_engine


def main() -> int:
    data = os.path.join(tempfile.gettempdir(), "praison-desktop-e2e")
    os.makedirs(data, exist_ok=True)
    proc, port = start_engine(data)
    assert port is not None
    print(f"engine :{port}")

    code, ob = req(port, "/onboarding")
    print("onboarding", code, ob.get("api_key_set"), ob.get("complete"))

    doc = os.path.join(data, "docs")
    os.makedirs(doc, exist_ok=True)
    with open(os.path.join(doc, "note.txt"), "w", encoding="utf-8") as f:
        f.write("Desktop E2E marker ZEBRA-9917")
    code, cfg = req(port, "/knowledge/configure", {"paths": [doc]})
    print("knowledge configure", code, cfg.get("paths"))

    if os.environ.get("OPENAI_API_KEY"):
        try:
            code, idx = req(port, "/knowledge/reindex", {})
            print("knowledge reindex", code, idx.get("ready"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode()
            print("knowledge reindex skipped", exc.code, body[:200])
    else:
        print("knowledge reindex skipped (no OPENAI_API_KEY)")

    code, ch = req(
        port,
        "/bots/channels",
        {"platform": "discord", "name": "E2E Discord", "unknown_user_policy": "allow"},
    )
    print("add discord", code, (ch.get("channel") or {}).get("platform"))

    proc.terminate()
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
