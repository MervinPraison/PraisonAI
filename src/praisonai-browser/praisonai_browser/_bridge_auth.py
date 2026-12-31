"""How this package's own clients connect to the bridge server."""

import inspect
import logging
import os
from typing import Any
from urllib.parse import urlsplit

# ``websockets`` writes the request and its headers to its log at debug level.
_logger = logging.getLogger("praisonai_browser.bridge.connection")
_logger.setLevel(logging.INFO)


def connect_to_bridge(ws_url: str, **options: Any) -> Any:
    """``websockets.connect(ws_url)`` with ``PRAISONAI_BROWSER_TOKEN`` when it is set.

    The bridge asks every client for it then, local ones included. It goes in a
    header, because servers write the address to their logs, and only to this
    machine or an encrypted ``wss://`` address.
    """
    import websockets

    token = os.environ.get("PRAISONAI_BROWSER_TOKEN")
    url = urlsplit(ws_url)
    if token and (url.scheme == "wss" or url.hostname in ("localhost", "127.0.0.1", "::1")):
        if not (token.isascii() and token.isprintable() and token == token.strip()):
            # The error of websockets would show the token.
            raise ValueError("PRAISONAI_BROWSER_TOKEN must be printable ASCII without spaces around it")
        # Named ``extra_headers`` before websockets 14.
        new = "additional_headers" in inspect.signature(websockets.connect).parameters
        options["additional_headers" if new else "extra_headers"] = {"Authorization": f"Bearer {token}"}
        options["logger"] = _logger
    return websockets.connect(ws_url, **options)
