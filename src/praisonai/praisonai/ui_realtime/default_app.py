"""PraisonAI Realtime UI — Voice realtime interface.

Loaded by ``praisonai ui realtime`` → ``aiui run app.py``.
The preset itself lives in :mod:`praisonai.ui.presets`, together with the
aiui realtime manager that turns on the composer's microphone; this module only
keeps the historical import path and the file the launchers run.

Requires: pip install "praisonai[ui]"
"""

from praisonai.integration.host_app import build_ui_app
from praisonai.ui.presets import get_preset

app = build_ui_app(get_preset("realtime"))
realtime_manager = get_preset("realtime").realtime_manager  # the module always exported it
