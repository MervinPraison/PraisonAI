"""PraisonAIUI app for the browser team chat.

Loaded by ``praisonai-bot dashboard --config team-chat.yaml``, which passes the
config path in ``PRAISONAI_TEAM_CONFIG``. Each member's turn shows in the chat
under that member's name. The app is built only when PraisonAIUI runs this
file as the server's app; importing it as a package module (for example the
``praisonai.claw`` shim importing every submodule) does nothing, even with the
variable set.
"""

import os

app = None
# Any package import (praisonai_bot.claw.team_app or an alias) ends in ".team_app".
if not __name__.endswith(".team_app") and os.environ.get("PRAISONAI_TEAM_CONFIG"):
    from praisonai_bot.integration.team_chat import build_app

    app = build_app(os.environ["PRAISONAI_TEAM_CONFIG"])
