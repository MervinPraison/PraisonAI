"""PraisonAI Chat UI — the dashboard's pages around one chat agent.

Loaded by ``praisonai ui`` → ``aiui run app.py``.
Same sidebar pages as ``praisonai dashboard`` (DASHBOARD_PAGES). The preset and
its external-tool agent factory live in :mod:`praisonai.ui.presets`; this
module only keeps the historical import path and the file the launchers run.

Requires: pip install "praisonai[ui]"
Set OPENAI_API_KEY before running.

Run:
    praisonai ui
"""

from praisonai.integration.host_app import build_ui_app
from praisonai.ui.presets import create_chat_agent, get_preset  # noqa: F401 - re-exported

app = build_ui_app(get_preset("chat"))
