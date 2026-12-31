"""The token that this package's own clients send to the bridge server."""

import logging
import os
from urllib.parse import quote, urlsplit

# For the connections that carry the token: ``websockets`` writes the whole
# request address to its log at debug level.
connection_logger = logging.getLogger("praisonai_browser.bridge.connection")
connection_logger.setLevel(logging.INFO)


def with_bridge_token(ws_url: str) -> str:
    """``ws_url`` with ``PRAISONAI_BROWSER_TOKEN`` added when it is set.

    The bridge asks every client for it then, local ones included. It is added
    only for this machine or an encrypted ``wss://`` address. Use the result only
    to connect, with ``logger=connection_logger``, so that the token stays out of
    messages and logs.
    """
    token = os.environ.get("PRAISONAI_BROWSER_TOKEN")
    url = urlsplit(ws_url)
    if url.scheme != "wss" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
        return ws_url
    return f"{ws_url}?token={quote(token, safe='')}" if token else ws_url
