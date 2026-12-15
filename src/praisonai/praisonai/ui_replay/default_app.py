"""PraisonAI Replay — aiui app that opens straight to the replay page.

Loaded by ``praisonai replay view`` -> ``aiui run default_app.py``. The replay
page reads traces from ``PRAISONAI_TRACES_DIR`` (set by the CLI), else
``$PRAISON_HOME/traces``, else ``~/.praison/traces``. The preset itself lives in
:mod:`praisonai.ui.presets`; this module only keeps the historical import path
and the file ``praisonai replay view`` spawns.

Requires: pip install "praisonai[ui]"

Run:
    praisonai replay view            # recent runs
    praisonai replay view RUN_ID     # one run
    praisonai replay view agents.yaml --live
"""

from praisonai.integration.host_app import build_ui_app
from praisonai.ui.presets import get_preset

app = build_ui_app(get_preset("replay"))
