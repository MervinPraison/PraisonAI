"""PraisonAIUI app for the browser team chat.

Loaded by ``praisonai-bot claw --config team-chat.yaml``, which passes the
config path in ``PRAISONAI_TEAM_CONFIG``. Each member's turn shows in the chat
under that member's name. Importing this module without that variable (for
example the ``praisonai.claw`` shim importing every submodule) does nothing.
"""

import os

app = None
if os.environ.get("PRAISONAI_TEAM_CONFIG"):
    from praisonai_bot.integration.team_chat import build_app

    app = build_app(os.environ["PRAISONAI_TEAM_CONFIG"])
