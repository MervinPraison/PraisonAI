"""Remote reachability for a loopback-bound gateway (Issue #7292).

The gateway keeps its loopback bind; a provider implementing the core
``PublicEndpointProviderProtocol`` forwards a public URL to it. Exposure never
lowers auth: :func:`open_public_endpoint` refuses to publish a gateway that
lacks a strong auth token.

Usage::

    from praisonai_bot.gateway.public_endpoint import (
        NgrokEndpointProvider, open_public_endpoint)

    provider = NgrokEndpointProvider()           # pip install pyngrok
    endpoint = await open_public_endpoint(provider, config)
    print("Public URL:", endpoint.url)
    ...
    await provider.close()
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from praisonaiagents.gateway.protocols import (
    PublicEndpoint,
    PublicEndpointProviderProtocol,
    WeakGatewaySecretError,
    assert_gateway_secret_strong,
)

from .auth import GatewayStartupError

logger = logging.getLogger(__name__)


async def open_public_endpoint(
    provider: PublicEndpointProviderProtocol, config: Any
) -> PublicEndpoint:
    """Publish the gateway in ``config`` through ``provider``.

    Raises:
        GatewayStartupError: If the gateway has no strong ``auth_token``.
    """
    token = (getattr(config, "auth_token", None) or "").strip()
    if not token:
        raise GatewayStartupError(
            "Cannot publish the gateway without an auth token.\n"
            'Fix:  export GATEWAY_AUTH_TOKEN="$(openssl rand -hex 16)"'
        )
    try:
        assert_gateway_secret_strong(token, field="gateway.auth_token")
    except WeakGatewaySecretError as exc:
        raise GatewayStartupError(str(exc)) from exc
    host = getattr(config, "bind_host", None) or config.host
    return await provider.open(host=host, port=int(config.port))


class NgrokEndpointProvider:
    """Publish the gateway through an ngrok tunnel (requires ``pyngrok``)."""

    def __init__(self, auth_token: Optional[str] = None) -> None:
        self._auth_token = auth_token
        self._public_url: Optional[str] = None

    async def open(self, *, host: str, port: int) -> PublicEndpoint:
        try:
            from pyngrok import ngrok
        except ImportError as exc:
            raise ImportError(
                "NgrokEndpointProvider requires pyngrok. Install with: pip install pyngrok"
            ) from exc
        if self._auth_token:
            await asyncio.to_thread(ngrok.set_auth_token, self._auth_token)
        tunnel = await asyncio.to_thread(ngrok.connect, f"{host}:{port}", "http")
        self._public_url = tunnel.public_url
        logger.info("Gateway published at %s", self._public_url)
        return PublicEndpoint(url=self._public_url)

    async def close(self) -> None:
        if self._public_url is None:
            return
        from pyngrok import ngrok

        url, self._public_url = self._public_url, None
        await asyncio.to_thread(ngrok.disconnect, url)
