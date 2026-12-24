"""PraisonAI Bot UI — Bot interface with step visualization.

Loaded by ``praisonai ui bot`` → ``aiui run app.py``.
The preset itself lives in :mod:`praisonai.ui.presets`; this module only keeps
the historical import path and the file the launchers run.

Requires: pip install "praisonai[ui]"
"""

from praisonai.integration.host_app import build_ui_app
from praisonai.ui.presets import get_preset

app = build_ui_app(get_preset("bot"))
