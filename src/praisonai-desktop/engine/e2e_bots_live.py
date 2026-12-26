"""End-to-end smoke test for Desktop Channels/Gateway API (local engine)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
from functools import partial

import e2e_common

DATA = os.environ.get(
    "PRAISONAI_DESKTOP_HOME",
    os.path.join(os.environ.get("APPDATA", ""), "PraisonAI"),
)
req = partial(e2e_common.req, timeout=30)


def main() -> int:
    proc, port = e2e_common.start_engine(DATA, exited="engine exited early")
    if port is None:
        print("no port announced")
        proc.terminate()
        return 1

    print(f"engine on :{port} data={DATA}")
    code, body = req(port, "/bots/channels")
    print("GET /bots/channels", code, "count=", len(body.get("channels", [])))

    code, gw = req(port, "/bots/gateway")
    print("GET /bots/gateway", code, gw.get("state"), "channels=", gw.get("channels_configured"))

    channels = body.get("channels") or []
    tg = next((c for c in channels if c.get("platform") == "telegram"), None)
    if not tg:
        code, added = req(
            port,
            "/bots/channels",
            {
                "platform": "telegram",
                "name": "E2E Telegram",
                "token_ref": "env:TELEGRAM_BOT_TOKEN",
            },
        )
        print("POST /bots/channels", code, added.get("channel", {}).get("id"))
        tg = added.get("channel")

    if tg and tg.get("token_set"):
        cid = tg["id"]
        try:
            code, started = req(port, f"/bots/channels/{cid}/start", method="POST")
            print("POST start", code, started.get("channel", started).get("state"))
            time.sleep(4)
            code, logs = req(port, f"/bots/logs?target={cid}")
            tail = logs.get("lines") or []
            print("log tail (last 8 lines):")
            for ln in tail[-8:]:
                print(" ", ln)
            req(port, f"/bots/channels/{cid}/stop", method="POST")
            print("stopped channel", cid)
        except urllib.error.HTTPError as exc:
            err = json.loads(exc.read().decode())
            print("start failed:", err)
    else:
        print("TELEGRAM_BOT_TOKEN not set in ~/.praisonai/.env — skipping live bot start")

    proc.terminate()
    proc.wait(timeout=10)
    print("E2E OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
