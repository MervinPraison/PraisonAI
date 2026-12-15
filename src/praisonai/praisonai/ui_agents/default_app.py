"""PraisonAI Agents UI — YAML-defined agents dashboard.

Loaded by ``praisonai ui agents`` → ``aiui run app.py``.
The preset itself lives in :mod:`praisonai.ui.presets`; this module only keeps
the historical import path and the file the launchers run.

Requires: pip install "praisonai[ui]"
"""

from praisonai.integration.host_app import build_ui_app
from praisonai.ui.presets import get_preset, load_agents_from_yaml  # noqa: F401 - re-exported

app = build_ui_app(get_preset("agents"))
