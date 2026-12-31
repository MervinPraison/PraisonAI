"""The token that this package's own clients send to the bridge server."""

import os
from urllib.parse import quote


def with_bridge_token(ws_url: str) -> str:
    """``ws_url`` with ``PRAISONAI_BROWSER_TOKEN`` added when it is set.

    The bridge asks every client for it then, local ones included. Use the
    result only to connect, so that the token stays out of messages.
    """
    token = os.environ.get("PRAISONAI_BROWSER_TOKEN")
    return f"{ws_url}?token={quote(token, safe='')}" if token else ws_url
