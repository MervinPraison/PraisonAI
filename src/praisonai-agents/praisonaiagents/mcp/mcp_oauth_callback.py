"""
MCP OAuth Callback Handler.

This module provides utilities for handling OAuth 2.1 callback flow for MCP servers.
It includes:
- Local callback server for receiving authorization codes
- PKCE code verifier/challenge generation
- OAuth state generation for CSRF protection

The callback server listens on localhost for the OAuth redirect after
browser-based authorization.
"""

import asyncio
import base64
import hashlib
import hmac
import html
import secrets
import threading
from typing import Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse


# Default callback configuration (same as OpenCode for consistency)
OAUTH_CALLBACK_PORT = 19876
OAUTH_CALLBACK_PATH = "/mcp/oauth/callback"


def get_redirect_url(port: int = OAUTH_CALLBACK_PORT) -> str:
    """
    Get the OAuth redirect URL.
    
    Args:
        port: Port for the callback server (default: 19876)
        
    Returns:
        Full redirect URL for OAuth providers to whitelist
    """
    return f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"


def generate_state() -> str:
    """
    Generate a random OAuth state parameter for CSRF protection.
    
    Returns:
        URL-safe random string
    """
    return secrets.token_urlsafe(32)


def generate_code_verifier() -> str:
    """
    Generate a PKCE code verifier.
    
    Per RFC 7636, the code verifier is a high-entropy cryptographic
    random string between 43 and 128 characters.
    
    Returns:
        URL-safe random string (43-128 chars)
    """
    # Generate 32 bytes = 43 base64url characters (without padding)
    return secrets.token_urlsafe(32)


def generate_code_challenge(code_verifier: str) -> str:
    """
    Generate a PKCE code challenge from a code verifier.
    
    Uses S256 method: BASE64URL(SHA256(code_verifier))
    
    Args:
        code_verifier: The code verifier string
        
    Returns:
        Base64url-encoded SHA256 hash (no padding)
    """
    # SHA256 hash of the verifier
    digest = hashlib.sha256(code_verifier.encode('ascii')).digest()
    
    # Base64url encode without padding
    challenge = base64.urlsafe_b64encode(digest).decode('ascii')
    
    # Remove padding (= characters)
    return challenge.rstrip('=')


class OAuthCallbackHandler:
    """
    Handler for OAuth callback flow.
    
    This class manages the state of OAuth callbacks, allowing
    the application to wait for authorization codes after
    redirecting the user to the authorization URL.
    
    Example:
        ```python
        from praisonaiagents.mcp.mcp_oauth_callback import (
            OAuthCallbackHandler, generate_state, get_redirect_url
        )
        
        handler = OAuthCallbackHandler()
        state = generate_state()
        
        # Build authorization URL with state and redirect_uri
        auth_url = f"{auth_endpoint}?state={state}&redirect_uri={get_redirect_url()}"
        
        # Open browser for user authorization
        webbrowser.open(auth_url)
        
        # Wait for callback (blocks until callback received or timeout)
        code = handler.wait_for_callback(state, timeout=300)
        
        # Exchange code for tokens
        tokens = exchange_code_for_tokens(code)
        ```
    """
    
    def __init__(self):
        """Initialize the callback handler."""
        self._callbacks: Dict[str, str] = {}  # state -> code
        self._issuers: Dict[str, Optional[str]] = {}  # state -> iss
        self._expected_issuers: Dict[str, Tuple[Optional[str], bool]] = {}
        self._errors: Dict[str, str] = {}  # state -> error message
        self._validation_errors: Dict[str, str] = {}  # state -> ValueError message
        self._events: Dict[str, threading.Event] = {}  # state -> event
        self._lock = threading.Lock()

    def set_expected_issuer(
        self,
        state: str,
        expected_issuer: Optional[str],
        require_issuer: bool = False,
    ) -> None:
        """Record RFC 9207 issuer expectations for an in-flight ``state``."""
        with self._lock:
            self._expected_issuers[state] = (expected_issuer, bool(require_issuer))

    def check_issuer(self, state: str, iss: Optional[str]) -> Optional[str]:
        """Validate callback ``iss`` against expectations for ``state``; return error text or None."""
        with self._lock:
            expectation = self._expected_issuers.get(state)
        if expectation is None:
            return None
        expected_issuer, require_issuer = expectation
        if require_issuer and not iss:
            return "Missing OAuth callback 'iss' parameter."
        if iss is not None:
            from .oauth_discovery import validate_issuer_match

            if not expected_issuer or not validate_issuer_match(expected_issuer, iss):
                return "OAuth callback issuer mismatch."
        return None

    def receive_validation_error(self, state: str, message: str) -> None:
        """Record a callback validation error (raises ``ValueError``) and wake any waiter."""
        with self._lock:
            self._validation_errors[state] = message
            if state in self._events:
                self._events[state].set()

    def get_validation_error(self, state: str) -> Optional[str]:
        """Return any recorded validation error for ``state``, else None."""
        with self._lock:
            return self._validation_errors.get(state)

    def get_issuer(self, state: str) -> Optional[str]:
        """Return any recorded ``iss`` parameter for ``state``, else None."""
        with self._lock:
            return self._issuers.get(state)
    
    def receive_callback(
        self, state: str, code: str, iss: Optional[str] = None
    ) -> bool:
        """
        Receive an OAuth callback with authorization code.

        Called by the callback server when it receives a redirect.

        Args:
            state: OAuth state parameter
            code: Authorization code from the OAuth provider
            iss: Optional RFC 9207 issuer parameter from the callback query

        Returns:
            True if a flow is waiting for ``state``, else False.
        """
        with self._lock:
            self._callbacks[state] = code
            self._issuers[state] = iss
            if state in self._events:
                self._events[state].set()
                return True
            return False

    def receive_error(self, state: str, error: str, description: str = "") -> None:
        """Record an OAuth authorization error and wake any waiter immediately."""
        msg = f"{error}: {description}" if description else error
        with self._lock:
            self._errors[state] = msg
            if state in self._events:
                self._events[state].set()

    def get_error(self, state: str) -> Optional[str]:
        """Return any recorded authorization error for *state*, else None."""
        with self._lock:
            return self._errors.get(state)
    
    def get_code(self, state: str) -> Optional[str]:
        """
        Get the authorization code for a state.
        
        Args:
            state: OAuth state parameter
            
        Returns:
            Authorization code or None if not received
        """
        with self._lock:
            return self._callbacks.get(state)

    def _register_waiter(self, state: str) -> threading.Event:
        with self._lock:
            if state not in self._events:
                self._events[state] = threading.Event()
            return self._events[state]

    def wait_for_callback(self, state: str, timeout: float = 300.0) -> str:
        """
        Wait for an OAuth callback with the given state.
        
        Blocks until the callback is received or timeout.
        
        Args:
            state: OAuth state parameter to wait for
            timeout: Maximum time to wait in seconds
            
        Returns:
            Authorization code
            
        Raises:
            TimeoutError: If callback not received within timeout
            RuntimeError: If the authorization server returned an OAuth error
            ValueError: If state doesn't match
        """
        # Register before reading stored results so a callback can always wake us.
        event = self._register_waiter(state)
        val_err = self.get_validation_error(state)
        if val_err:
            raise ValueError(val_err)
        err = self.get_error(state)
        if err:
            raise RuntimeError(f"OAuth authorization failed: {err}")

        # Check if already received
        code = self.get_code(state)
        if code:
            return code
        
        # Wait for callback
        if not event.wait(timeout=timeout):
            raise TimeoutError(f"OAuth callback not received within {timeout} seconds")
        
        val_err = self.get_validation_error(state)
        if val_err:
            raise ValueError(val_err)
        err = self.get_error(state)
        if err:
            raise RuntimeError(f"OAuth authorization failed: {err}")

        # Get the code
        code = self.get_code(state)
        if not code:
            # Check if a different state was received
            with self._lock:
                if self._callbacks:
                    received_states = list(self._callbacks.keys())
                    raise ValueError(
                        f"OAuth state mismatch. Expected '{state}', "
                        f"received: {received_states}"
                    )
            raise ValueError(f"OAuth callback received but no code for state '{state}'")
        
        return code
    
    async def async_wait_for_callback(self, state: str, timeout: float = 300.0) -> str:
        """
        Async version of wait_for_callback.
        
        Args:
            state: OAuth state parameter to wait for
            timeout: Maximum time to wait in seconds
            
        Returns:
            Authorization code
            
        Raises:
            asyncio.TimeoutError: If callback not received within timeout
            RuntimeError: If the authorization server returned an OAuth error
            ValueError: If state doesn't match
        """
        event = self._register_waiter(state)
        val_err = self.get_validation_error(state)
        if val_err:
            raise ValueError(val_err)
        err = self.get_error(state)
        if err:
            raise RuntimeError(f"OAuth authorization failed: {err}")

        # Check if already received
        code = self.get_code(state)
        if code:
            return code
        
        # Poll for callback with async sleep
        start_time = asyncio.get_event_loop().time()
        while True:
            if event.is_set():
                break
            
            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed >= timeout:
                raise asyncio.TimeoutError(
                    f"OAuth callback not received within {timeout} seconds"
                )
            
            await asyncio.sleep(0.05)  # 50ms poll interval
        
        val_err = self.get_validation_error(state)
        if val_err:
            raise ValueError(val_err)
        err = self.get_error(state)
        if err:
            raise RuntimeError(f"OAuth authorization failed: {err}")

        # Get the code
        code = self.get_code(state)
        if not code:
            raise ValueError(f"OAuth callback received but no code for state '{state}'")
        
        return code
    
    def clear_state(self, state: str) -> None:
        """
        Clear callback data for a state.
        
        Should be called after successfully processing a callback.
        
        Args:
            state: OAuth state parameter to clear
        """
        with self._lock:
            self._callbacks.pop(state, None)
            self._issuers.pop(state, None)
            self._expected_issuers.pop(state, None)
            self._errors.pop(state, None)
            self._validation_errors.pop(state, None)
            self._events.pop(state, None)


def parse_manual_callback(
    raw: str,
    expected_state: Optional[str] = None,
    expected_issuer: Optional[str] = None,
    require_issuer: bool = False,
) -> str:
    """Extract an OAuth authorization code from a bare code or pasted callback URL.

    Supports both:
    - A bare authorization code copied from a hosted callback page
    - A full redirected callback URL (e.g. ``http://127.0.0.1:19876/mcp/oauth/callback?code=...&state=...``)
    """
    value = (raw or "").strip().strip("'\"")
    if not value:
        raise ValueError("Empty authorization code or callback URL.")

    if value.startswith(("http://", "https://")) or (
        "?" in value and ("code=" in value or "error=" in value)
    ):
        query = urlparse(value).query if "://" in value else value.split("?", 1)[-1]
        params = parse_qs(query)
        raw_params = parse_qs(query, keep_blank_values=True)
        error = (params.get("error") or [""])[0].strip()
        if error:
            desc = (params.get("error_description") or [""])[0].strip()
            msg = f"{error}: {desc}" if desc else error
            raise RuntimeError(f"OAuth authorization failed: {msg}")
        state = (params.get("state") or [""])[0].strip()
        if state and expected_state is not None and not hmac.compare_digest(state, expected_state):
            raise ValueError("OAuth state mismatch.")
        iss_vals = raw_params.get("iss")
        if iss_vals is not None:
            if len(iss_vals) > 1:
                raise ValueError("Duplicate OAuth callback 'iss' parameter.")
            iss = iss_vals[0].strip()
            if expected_issuer is not None or require_issuer:
                from .oauth_discovery import validate_issuer_match

                if not expected_issuer or not validate_issuer_match(expected_issuer, iss):
                    raise ValueError("OAuth callback issuer mismatch.")
        elif require_issuer:
            raise ValueError("Missing OAuth callback 'iss' parameter.")
        code = (params.get("code") or [""])[0].strip()
        if not code:
            raise ValueError("Callback URL does not contain an authorization code.")
        return code

    if require_issuer:
        raise ValueError(
            "Missing OAuth callback 'iss' parameter; paste the full callback URL."
        )
    return value


def render_callback_html(success: bool, detail: str = "") -> bytes:
    """Render a minimal, escaped HTML response for the loopback OAuth callback."""
    title = "Authentication complete" if success else "Authentication failed"
    body_text = (
        detail
        if detail
        else ("You can close this tab and return to PraisonAI." if success else "Please return to PraisonAI and try again.")
    )
    accent = "#16a34a" if success else "#dc2626"
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>PraisonAI — {html.escape(title)}</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;display:flex;"
        "align-items:center;justify-content:center;min-height:100vh;margin:0;"
        "background:#0a0a0a;color:#f5f5f5}.card{max-width:420px;padding:32px;"
        "border-radius:12px;border:1px solid #262626;background:#141414;"
        f"text-align:center}}h1{{margin:0 0 12px;font-size:20px;color:{accent}}}"
        "p{margin:0;font-size:14px;color:#a3a3a3;line-height:1.5}</style></head>"
        f"<body><div class='card'><h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(body_text)}</p></div></body></html>"
    )
    return doc.encode("utf-8")
