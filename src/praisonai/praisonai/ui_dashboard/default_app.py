"""PraisonAI Unified Dashboard — single host for all sidebar features.

Loaded by ``praisonai unified`` (aiui mode) via ``build_host_app()``.
The preset itself lives in :mod:`praisonai.ui.presets`; this module only keeps
the historical import path and the file the launchers run.
"""

from praisonai.integration.host_app import build_ui_app
from praisonai.ui.presets import get_preset

app = build_ui_app(get_preset("dashboard"))
