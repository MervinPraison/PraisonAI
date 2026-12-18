"""A plain `pip install praisonai-bot` must run the gateway and Telegram."""

import re
from pathlib import Path


def test_plain_install_covers_gateway_and_telegram():
    text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    base = re.search(r"^dependencies = \[(.*?)^\]", text, re.DOTALL | re.MULTILINE).group(1)
    for name in ("python-telegram-bot", "starlette", "uvicorn", "websockets"):
        assert re.search(rf'^\s*"{name}[\[>=]', base, re.MULTILINE), f"{name} missing from base dependencies"
    # Existing install lines such as praisonai-bot[gateway,bot] keep resolving.
    for extra in ("gateway", "bot", "all"):
        assert re.search(rf"^{extra} = \[", text, re.MULTILINE), f"[{extra}] extra removed"
