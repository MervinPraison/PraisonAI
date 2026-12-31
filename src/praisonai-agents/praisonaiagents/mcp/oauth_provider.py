"""
MCP OAuth Provider — zero-config orchestration.

Composes the OAuth building blocks into a single ``ensure_authenticated`` entry
point that transports invoke on a ``401``:

    discovery  ->  dynamic client registration (if no client stored)
               ->  PKCE authorization-code flow (browser + loopback callback)
               ->  token persistence
               ->  transparent refresh on expiry

All heavy work (network I/O, browser, loopback HTTP server) is lazily imported
and only runs when a server actually challenges for OAuth, so servers without
auth — or with pre-supplied client info/tokens — behave exactly as before.
"""

import hmac
import socket
import sys
import time
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Lock, Thread
from typing import Any, Dict, Optional
from urllib.parse import urlencode, urlparse, parse_qs

from praisonaiagents._logging import get_logger
from ..errors import PraisonAIError

from .mcp_oauth_callback import (
    OAuthCallbackHandler,
    OAUTH_CALLBACK_PORT,
    OAUTH_CALLBACK_PATH,
    generate_state,
    generate_code_verifier,
    generate_code_challenge,
    get_redirect_url,
    render_callback_html,
)

logger = get_logger("mcp-oauth-provider")


class InteractiveAuthRequired(RuntimeError, PraisonAIError):
    """Raised when interactive OAuth is needed but not possible (headless/CI)."""


@dataclass(frozen=True)
class OAuthPending:
    """State carried between ``begin_auth`` and ``finish_auth``."""

    auth_url: str
    state: str
    code_verifier: str
    redirect_uri: str
    metadata: Dict[str, Any]
    client_info: Dict[str, Any]


def _make_callback_server(handler: OAuthCallbackHandler, port: int) -> HTTPServer:
    """Build a minimal loopback HTTP server that feeds codes to ``handler``."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - required name
            parsed = urlparse(self.path)
            if parsed.path != OAUTH_CALLBACK_PATH:
                self.send_response(404)
                self.end_headers()
                return
            params = parse_qs(parsed.query)
            raw_params = parse_qs(parsed.query, keep_blank_values=True)
            state = (params.get("state") or [""])[0]
            code = (params.get("code") or [""])[0]
            iss_values = raw_params.get("iss")
            error = (params.get("error") or [""])[0]
            error_desc = (params.get("error_description") or [""])[0]
            if error:
                if state:
                    handler.receive_error(state, error, error_desc)
                detail = f"{error}: {error_desc}" if error_desc else error
                status, body = 400, render_callback_html(False, detail)
            elif iss_values is not None and len(iss_values) > 1:
                detail = "Duplicate OAuth callback 'iss' parameter."
                if state:
                    handler.receive_validation_error(state, detail)
                status, body = 400, render_callback_html(False, detail)
            elif state and code:
                iss = iss_values[0] if iss_values is not None else None
                iss_error = handler.check_issuer(state, iss)
                if iss_error:
                    handler.receive_validation_error(state, iss_error)
                    status, body = 400, render_callback_html(False, iss_error)
                elif handler.receive_callback(state, code, iss=iss):
                    status, body = 200, render_callback_html(True)
                else:
                    # Nobody in this process is waiting for this state (flow
                    # timed out, or the redirect reached the wrong process).
                    status, body = 409, render_callback_html(
                        False,
                        "No PraisonAI login is waiting for this request. "
                        "Run `praisonai mcp auth <name>` again.",
                    )
            else:
                status, body = 400, render_callback_html(False, "Missing code or state.")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args, **kwargs):  # silence default logging
            pass

    return _ExclusiveHTTPServer(("127.0.0.1", port), _Handler)


class _ExclusiveHTTPServer(HTTPServer):
    """Loopback server that refuses to share its port with another process.

    On Windows ``SO_REUSEADDR`` lets a second process bind a port that is
    already listening, so the browser redirect can reach a process that is not
    waiting for that ``state``. Bind exclusively there so a second flow fails
    fast instead.
    """

    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


# One loopback callback server per process, shared by every in-flight flow.
# The redirect URI is fixed (it is what dynamic registration whitelisted), so
# concurrent flows must not each try to bind the port; the state-keyed
# ``OAuthCallbackHandler`` already routes each code to the right flow.
_callback_lock = Lock()
_callback_server: Optional[HTTPServer] = None
_callback_handler: Optional[OAuthCallbackHandler] = None
_callback_refs = 0


def _acquire_callback() -> OAuthCallbackHandler:
    global _callback_server, _callback_handler, _callback_refs
    with _callback_lock:
        if _callback_server is None:
            handler = OAuthCallbackHandler()
            try:
                server = _make_callback_server(handler, OAUTH_CALLBACK_PORT)
            except OSError as exc:
                raise RuntimeError(
                    f"OAuth callback port {OAUTH_CALLBACK_PORT} is in use ({exc}). "
                    "Another `praisonai mcp auth` (or a stale praisonai process) "
                    "is probably running; stop it and retry."
                ) from exc
            Thread(target=server.serve_forever, daemon=True).start()
            _callback_server, _callback_handler = server, handler
        _callback_refs += 1
        return _callback_handler


def _release_callback() -> None:
    global _callback_server, _callback_handler, _callback_refs
    with _callback_lock:
        _callback_refs -= 1
        if _callback_refs <= 0 and _callback_server is not None:
            _callback_server.shutdown()
            _callback_server.server_close()
            _callback_server, _callback_handler, _callback_refs = None, None, 0


class MCPOAuthProvider:
    """
    Orchestrates zero-config OAuth for a single remote MCP server.

    Args:
        mcp_name: Stable identifier used as the storage key.
        server_url: The MCP server URL.
        storage: Optional pre-built ``MCPAuthStorage`` (created lazily otherwise).
        open_browser: Whether to open a browser for interactive auth. Set False
            for headless/CI to get a single actionable ``InteractiveAuthRequired``.
    """

    def __init__(
        self,
        mcp_name: str,
        server_url: str,
        storage: Optional[Any] = None,
        open_browser: bool = True,
        redirect_uri: Optional[str] = None,
        client_metadata_url: Optional[str] = None,
        expected_issuer: Optional[str] = None,
    ):
        self.mcp_name = mcp_name
        self.server_url = server_url
        self.open_browser = open_browser
        self.redirect_uri = redirect_uri
        self.client_metadata_url = client_metadata_url
        self.expected_issuer = expected_issuer
        if storage is None:
            from .mcp_auth_storage import MCPAuthStorage
            storage = MCPAuthStorage()
        self.storage = storage

    def get_valid_token(self) -> Optional[str]:
        """Return a non-expired access token if one is stored, else None."""
        entry = self.storage.get_for_url(self.mcp_name, self.server_url)
        if not entry or not entry.get("tokens"):
            return None
        if self.storage.is_token_expired(self.mcp_name):
            refreshed = self._try_refresh(entry)
            if not refreshed:
                return None
            entry = self.storage.get_for_url(self.mcp_name, self.server_url) or {}
        tokens = entry.get("tokens") or {}
        return tokens.get("access_token")

    def refresh_token(self) -> Optional[str]:
        """Force a refresh-token grant using stored credentials; return new token or None."""
        entry = self.storage.get_for_url(self.mcp_name, self.server_url)
        if not entry or not self._try_refresh(entry):
            return None
        refreshed = self.storage.get_for_url(self.mcp_name, self.server_url) or {}
        return (refreshed.get("tokens") or {}).get("access_token")

    def begin_auth(
        self,
        *,
        www_authenticate: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        timeout: float = 10.0,
    ) -> OAuthPending:
        """Start an OAuth 2.1 PKCE flow and return the authorization URL + pending state.

        Designed for web UIs (such as PraisonAIUI) and manual paste-code CLI flows
        that drive browser consent separately from token exchange.
        """
        from .oauth_discovery import discover_oauth_metadata

        metadata = discover_oauth_metadata(
            self.server_url,
            www_authenticate=www_authenticate,
            timeout=timeout,
        )
        if not metadata:
            raise RuntimeError(
                f"Could not discover OAuth metadata for {self.server_url}. "
                "The server may not advertise standard authorization-server "
                "metadata; supply client credentials manually."
            )

        effective_redirect = redirect_uri or self.redirect_uri or get_redirect_url()
        client_info = self._ensure_client(
            metadata, timeout=timeout, redirect_uri=effective_redirect
        )

        scope = None
        scopes = metadata.get("scopes_supported")
        if scopes:
            scope = " ".join(scopes)

        return self._build_pending(metadata, client_info, scope, effective_redirect)

    def finish_auth(
        self,
        pending: OAuthPending,
        code: str,
        state: Optional[str] = None,
        *,
        iss: Optional[str] = None,
        timeout: float = 10.0,
    ) -> str:
        """Complete an OAuth flow started by ``begin_auth`` and persist tokens."""
        if state is not None and not hmac.compare_digest(state, pending.state):
            raise ValueError("OAuth state mismatch.")
        if not code:
            raise ValueError("Missing authorization code.")
        self._validate_callback_issuer(pending.metadata, iss)

        if pending.redirect_uri == get_redirect_url():
            tokens = self._exchange_code(
                pending.metadata,
                pending.client_info,
                code,
                pending.code_verifier,
                timeout=timeout,
            )
        else:
            tokens = self._exchange_code(
                pending.metadata,
                pending.client_info,
                code,
                pending.code_verifier,
                timeout=timeout,
                redirect_uri=pending.redirect_uri,
            )
        self.storage.set_tokens(
            self.mcp_name, tokens, server_url=self.server_url
        )
        return tokens["access_token"]

    def ensure_authenticated(
        self,
        www_authenticate: Optional[str] = None,
        timeout: float = 10.0,
        callback_timeout: Optional[float] = None,
    ) -> str:
        """
        Ensure a valid access token exists, running the full flow if needed.

        Returns:
            A valid bearer access token.

        Raises:
            InteractiveAuthRequired: If interactive auth is needed but disabled.
            RuntimeError: If discovery fails or the flow cannot complete.
        """
        token = self.get_valid_token()
        if token:
            return token

        from .oauth_discovery import discover_oauth_metadata

        metadata = discover_oauth_metadata(
            self.server_url,
            www_authenticate=www_authenticate,
            timeout=timeout,
        )
        if not metadata:
            raise RuntimeError(
                f"Could not discover OAuth metadata for {self.server_url}. "
                "The server may not advertise standard authorization-server "
                "metadata; supply client credentials manually."
            )

        effective_redirect = self.redirect_uri or get_redirect_url()
        client_info = self._ensure_client(
            metadata, timeout=timeout, redirect_uri=effective_redirect
        )

        scope = None
        scopes = metadata.get("scopes_supported")
        if scopes:
            scope = " ".join(scopes)

        return self._run_pkce_flow(
            metadata,
            client_info,
            scope,
            timeout=timeout,
            callback_timeout=callback_timeout,
        )

    def _ensure_client(
        self,
        metadata: Dict[str, Any],
        timeout: float,
        redirect_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return stored client info, use CIMD if configured, or run DCR."""
        target_redirect = redirect_uri or self.redirect_uri or get_redirect_url()
        entry = self.storage.get_for_url(self.mcp_name, self.server_url)
        stored_client = (entry or {}).get("client_info") or {}
        if stored_client.get("client_id"):
            stored_issuer = stored_client.get("issuer")
            discovered_issuer = metadata.get("issuer")
            issuer_matches = True
            if stored_issuer and discovered_issuer:
                from .oauth_discovery import validate_issuer_match

                issuer_matches = validate_issuer_match(stored_issuer, discovered_issuer)
            if not issuer_matches:
                if stored_client.get("client_secret"):
                    raise ValueError(
                        f"Stored client credentials for {self.mcp_name!r} are bound to "
                        f"issuer {stored_issuer!r}, not {discovered_issuer!r}."
                    )
            else:
                stored_redirects = stored_client.get("redirect_uris")
                if (
                    not stored_redirects
                    or target_redirect in stored_redirects
                    or not metadata.get("registration_endpoint")
                ):
                    return stored_client

        registration_endpoint = metadata.get("registration_endpoint")
        if not registration_endpoint:
            if self.client_metadata_url and self.client_metadata_url.startswith("https://"):
                return {"client_id": self.client_metadata_url}
            raise RuntimeError(
                f"No client is registered for {self.server_url} and the "
                "authorization server does not support dynamic client "
                "registration (no registration_endpoint)."
            )

        from .oauth_registration import register_client

        scope = None
        scopes = metadata.get("scopes_supported")
        if scopes:
            scope = " ".join(scopes)

        client_info = dict(
            register_client(
                registration_endpoint,
                redirect_uris=[target_redirect],
                scope=scope,
                timeout=timeout,
            )
        )
        client_info.setdefault("redirect_uris", [target_redirect])
        if metadata.get("issuer"):
            client_info["issuer"] = metadata["issuer"]
        self.storage.set_client_info(
            self.mcp_name, client_info, server_url=self.server_url
        )
        return client_info

    @staticmethod
    def _build_pending(
        metadata: Dict[str, Any],
        client_info: Dict[str, Any],
        scope: Optional[str],
        redirect_uri: str,
    ) -> OAuthPending:
        state = generate_state()
        code_verifier = generate_code_verifier()
        code_challenge = generate_code_challenge(code_verifier)

        params = {
            "response_type": "code",
            "client_id": client_info["client_id"],
            "redirect_uri": redirect_uri,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        if scope:
            params["scope"] = scope
        if metadata.get("resource"):
            params["resource"] = metadata["resource"]

        auth_url = f"{metadata['authorization_endpoint']}?{urlencode(params)}"
        return OAuthPending(
            auth_url=auth_url,
            state=state,
            code_verifier=code_verifier,
            redirect_uri=redirect_uri,
            metadata=metadata,
            client_info=client_info,
        )

    def _run_pkce_flow(
        self,
        metadata: Dict[str, Any],
        client_info: Dict[str, Any],
        scope: Optional[str],
        timeout: float,
        callback_timeout: Optional[float] = None,
    ) -> str:
        """Run the interactive PKCE authorization-code flow and store tokens."""
        if not self.open_browser:
            raise InteractiveAuthRequired(
                f"Interactive OAuth is required to authenticate with "
                f"{self.server_url}. Run `praisonai mcp auth {self.mcp_name}` "
                f"from a terminal on this host (works headless/over SSH), or "
                f"pre-supply tokens, to complete authentication."
            )

        effective_redirect = self.redirect_uri or get_redirect_url()
        pending = self._build_pending(
            metadata, client_info, scope, effective_redirect
        )
        wait_timeout = callback_timeout if callback_timeout is not None else 300.0

        callback = _acquire_callback()
        try:
            # Register before the browser opens so an early redirect is
            # recognised as expected (and gets the success page).
            callback._register_waiter(pending.state)
            if hasattr(callback, "set_expected_issuer"):
                callback.set_expected_issuer(
                    pending.state,
                    expected_issuer=metadata.get("issuer") or self.expected_issuer,
                    require_issuer=bool(
                        metadata.get("authorization_response_iss_parameter_supported")
                    ),
                )
            logger.debug(f"Opening browser for OAuth authorization: {pending.auth_url}")
            try:
                opened = webbrowser.open(pending.auth_url)
            except Exception:  # noqa: BLE001 - no usable browser
                opened = False
            if not opened:
                # Headless/remote host: let the operator consent on any device.
                # No stdin reading: a library must not consume the host's input.
                print(
                    f"Open this URL on any device to authorise "
                    f"{self.mcp_name}:\n  {pending.auth_url}\n"
                    f"After consenting, the browser is redirected to "
                    f"{effective_redirect}. On another device either forward "
                    f"that port (ssh -L {OAUTH_CALLBACK_PORT}:127.0.0.1:"
                    f"{OAUTH_CALLBACK_PORT} <host>) or copy the redirect URL "
                    f"and run `curl '<redirect URL>'` on this host.",
                    file=sys.stderr,
                )
            code = callback.wait_for_callback(pending.state, timeout=wait_timeout)
            callback_iss = (
                callback.get_issuer(pending.state)
                if hasattr(callback, "get_issuer")
                else None
            )
        finally:
            callback.clear_state(pending.state)
            _release_callback()

        return self.finish_auth(
            pending, code, state=pending.state, iss=callback_iss, timeout=timeout
        )

    def _validate_callback_issuer(
        self, metadata: Dict[str, Any], callback_iss: Optional[str]
    ) -> None:
        """Verify RFC 9207 callback ``iss`` parameter against expected issuer."""
        from .oauth_discovery import validate_issuer_match

        expected_issuer = metadata.get("issuer") or self.expected_issuer
        iss_supported = bool(
            metadata.get("authorization_response_iss_parameter_supported")
        )
        if iss_supported and not callback_iss:
            raise ValueError("Missing OAuth callback 'iss' parameter.")
        if iss_supported or callback_iss is not None:
            if not expected_issuer or not validate_issuer_match(
                expected_issuer, callback_iss
            ):
                raise ValueError(
                    f"OAuth callback issuer mismatch: got {callback_iss!r}, "
                    f"expected {expected_issuer!r}."
                )

    def _validate_client_secret_binding(
        self,
        client_info: Dict[str, Any],
        target_issuer: Optional[str],
        token_endpoint: str,
    ) -> None:
        """Ensure a pre-registered ``client_secret`` is only sent to its bound issuer."""
        if not client_info.get("client_secret"):
            return
        from .oauth_discovery import _same_origin, validate_issuer_match

        bound_issuer = client_info.get("issuer") or self.expected_issuer
        if bound_issuer:
            if not target_issuer or not validate_issuer_match(
                bound_issuer, target_issuer
            ):
                raise ValueError(
                    f"Refusing to send client_secret to issuer {target_issuer!r}; "
                    f"credentials are bound to issuer {bound_issuer!r}."
                )
            return

        if (
            not target_issuer
            or not _same_origin(target_issuer, self.server_url)
            or not _same_origin(token_endpoint, self.server_url)
        ):
            raise ValueError(
                "Refusing to send client_secret without an explicit matching issuer "
                "for a cross-origin or unverified authorization server."
            )

    def _exchange_code(
        self,
        metadata: Dict[str, Any],
        client_info: Dict[str, Any],
        code: str,
        code_verifier: str,
        timeout: float,
        redirect_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exchange an authorization code for tokens at the token endpoint."""
        from .oauth_discovery import _require_success, _send

        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri or self.redirect_uri or get_redirect_url(),
            "client_id": client_info["client_id"],
            "code_verifier": code_verifier,
        }
        if client_info.get("client_secret"):
            self._validate_client_secret_binding(
                client_info, metadata.get("issuer"), metadata["token_endpoint"]
            )
            data["client_secret"] = client_info["client_secret"]
        if metadata.get("resource"):
            data["resource"] = metadata["resource"]

        resp = _send("POST", metadata["token_endpoint"], timeout, data=data,
                     headers={"Accept": "application/json"})
        _require_success(resp)
        return self._normalize_tokens(
            resp.json(),
            token_endpoint=metadata["token_endpoint"],
            issuer=metadata.get("issuer"),
        )

    def _try_refresh(self, entry: Dict[str, Any]) -> bool:
        """Attempt a refresh-token grant; return True on success."""
        tokens = entry.get("tokens") or {}
        refresh_token = tokens.get("refresh_token")
        token_endpoint = tokens.get("token_endpoint")
        token_issuer = tokens.get("issuer")
        client_info = entry.get("client_info") or {}
        client_id = client_info.get("client_id")
        if not (refresh_token and token_endpoint and client_id):
            return False

        try:
            # _send never POSTs a refresh token / client secret to a persisted
            # endpoint that isn't HTTPS (or loopback), nor follows a redirect.
            from .oauth_discovery import _require_success, _send

            data = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
            }
            if client_info.get("client_secret"):
                self._validate_client_secret_binding(
                    client_info, token_issuer, token_endpoint
                )
                data["client_secret"] = client_info["client_secret"]

            resp = _send("POST", token_endpoint, 10.0, data=data,
                         headers={"Accept": "application/json"})
            _require_success(resp)
            new_tokens = self._normalize_tokens(
                resp.json(), token_endpoint=token_endpoint, issuer=token_issuer
            )
            # Preserve refresh_token if the server didn't return a new one.
            if not new_tokens.get("refresh_token"):
                new_tokens["refresh_token"] = refresh_token
            self.storage.set_tokens(
                self.mcp_name, new_tokens, server_url=self.server_url
            )
            return True
        except Exception as exc:  # noqa: BLE001 - refresh is best-effort
            logger.debug(f"Token refresh failed for {self.mcp_name}: {exc}")
            return False

    @staticmethod
    def _normalize_tokens(
        raw: Dict[str, Any],
        token_endpoint: Optional[str] = None,
        issuer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Normalise a token response, computing an absolute ``expires_at``."""
        tokens = dict(raw)
        expires_in = tokens.get("expires_in")
        if expires_in and not tokens.get("expires_at"):
            try:
                tokens["expires_at"] = time.time() + float(expires_in)
            except (TypeError, ValueError):
                pass
        if token_endpoint:
            tokens["token_endpoint"] = token_endpoint
        if issuer:
            tokens["issuer"] = issuer
        return tokens
