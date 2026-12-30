"""
Auth enforcement for PraisonAI Gateway.

Implements bind-aware authentication posture - permissive on loopback,
strict on external interfaces.
"""

import os
import logging
from typing import Optional

from praisonaiagents.gateway.protocols import (
    AuthMode,
    FatalConfigError,
    is_loopback,
    resolve_auth_mode,
    is_weak_secret,
    assert_gateway_secret_strong,
    WeakGatewaySecretError,
)
from praisonaiagents.gateway.config import GatewayConfig

logger = logging.getLogger(__name__)


class GatewayStartupError(FatalConfigError):
    """Raised when gateway cannot start due to security configuration.

    A restart does not help, so the process ends with the exit code that says so.
    """


MIN_OPERATOR_TOKEN_LENGTH = 16


def check_operator_tokens(auth_scopes, auth_token: Optional[str]) -> None:
    """Raise ``GatewayStartupError`` if a listed operator token is easy to guess.

    For a gateway that other machines can reach. ``auth_token`` itself has its
    own rule, and a token without scopes cannot sign in.
    """
    shared = (auth_token or "").strip()
    for number, (token, grant) in enumerate((auth_scopes or {}).items(), 1):
        scopes = grant.get("scopes") if isinstance(grant, dict) else grant
        token = str(token).strip()
        if scopes and token != shared and (
            len(token) < MIN_OPERATOR_TOKEN_LENGTH or is_weak_secret(token)
        ):
            raise GatewayStartupError(
                f"Operator token number {number} in gateway.auth.tokens or gateway.auth_scopes "
                f"is a placeholder or shorter than {MIN_OPERATOR_TOKEN_LENGTH} characters, and "
                f"other machines can reach this gateway. Replace it: openssl rand -hex 16"
            )


def assert_external_bind_safe(config: GatewayConfig) -> None:
    """Assert that external bind configuration is secure.
    
    Raises GatewayStartupError with fix instructions if unsafe.
    
    Args:
        config: Gateway configuration to validate
        
    Raises:
        GatewayStartupError: If binding to external interface without auth token
    """
    trusted_proxy_enabled = bool(
        getattr(config, "is_trusted_proxy_auth", False)
        or getattr(config, "trusted_proxy_auth", None) is not None
    )
    if trusted_proxy_enabled:
        try:
            auth_mode = resolve_auth_mode(
                config.bind_host,
                trusted_proxy_enabled=True,
            )
        except TypeError:  # pragma: no cover - core 1.12.0 predates trusted_proxy_enabled kwarg
            auth_mode = "trusted-proxy"
    else:
        auth_mode = resolve_auth_mode(config.bind_host)
    auth_token = config.auth_token.strip() if config.auth_token else ""

    if auth_mode == "trusted-proxy":
        trusted_proxies = [
            str(p).strip()
            for p in (getattr(config, "trusted_proxies", None) or [])
            if str(p).strip()
        ]
        if not trusted_proxies:
            raise GatewayStartupError(
                "trusted-proxy auth mode requires non-empty gateway.trusted_proxies "
                "so only declared fronting proxies can assert operator identities."
            )
        if getattr(config, "trusted_proxy_auth", None) is None:
            raise GatewayStartupError(
                "trusted-proxy auth mode requires gateway.auth.trusted_proxy "
                "(TrustedProxyAuthConfig) with operator scope policy."
            )
        if auth_token and not is_loopback(config.bind_host):
            try:
                assert_gateway_secret_strong(auth_token, field="gateway.auth_token")
            except WeakGatewaySecretError as exc:
                raise GatewayStartupError(str(exc)) from exc
            check_operator_tokens(config.auth_scopes, auth_token)
        logger.info(
            f"Gateway binding to {config.bind_host} with trusted-proxy authentication"
        )
        return

    if auth_mode == "local":
        # Loopback bind is always safe
        if not auth_token:
            logger.warning(
                f"Gateway binding to loopback interface {config.bind_host} without auth token. "
                f"This is permissive mode - only safe for local development."
            )
        elif is_weak_secret(auth_token):
            # Consistent with the permissive-loopback posture: warn only.
            logger.warning(
                f"Gateway auth_token is a known-weak/placeholder value on loopback bind "
                f"{config.bind_host}. This provides no real authentication - rotate before "
                f"exposing the gateway externally."
            )
        return
    
    # External bind - require auth token
    if not auth_token:
        raise GatewayStartupError(
            f"Cannot bind to {config.bind_host} without an auth token.\n"
            f"Fix:  praisonai onboard         (30 seconds, 3 prompts)\n"
            f'Or:   export GATEWAY_AUTH_TOKEN="$(openssl rand -hex 16)"'
        )
    
    # External bind - reject known-weak/placeholder secrets (fail closed).
    try:
        assert_gateway_secret_strong(auth_token, field="gateway.auth_token")
    except WeakGatewaySecretError as exc:
        raise GatewayStartupError(str(exc)) from exc
    check_operator_tokens(config.auth_scopes, auth_token)
    
    logger.info(f"Gateway binding to external interface {config.bind_host} with authentication")


def get_auth_token_fingerprint(token: str) -> str:
    """Get a safe fingerprint of the auth token for logging.
    
    Args:
        token: The full auth token
        
    Returns:
        Fingerprint in format "gw_****XXXX" (last 4 chars only)
    """
    if not token:
        return "gw_****<none>"
    
    if len(token) <= 4:
        return "gw_****<short>"
    
    return f"gw_****{token[-4:]}"


def save_auth_token_to_env(token: str, env_file: Optional[str] = None) -> None:
    """Save auth token to .env file with secure permissions.
    
    Args:
        token: Auth token to save
        env_file: Path to .env file (defaults to ~/.praisonai/.env)
    """
    import stat
    from pathlib import Path
    
    if env_file is None:
        # Default to ~/.praisonai/.env
        home = Path.home()
        praisonai_dir = home / ".praisonai"
        praisonai_dir.mkdir(exist_ok=True)
        env_file = praisonai_dir / ".env"
    
    env_path = Path(env_file)
    
    # Read existing content
    existing_content = ""
    if env_path.exists():
        existing_content = env_path.read_text()
    
    # Add or update GATEWAY_AUTH_TOKEN
    lines = existing_content.split('\n')
    updated = False
    for i, line in enumerate(lines):
        if line.startswith('GATEWAY_AUTH_TOKEN='):
            lines[i] = f'GATEWAY_AUTH_TOKEN={token}'
            updated = True
            break
    
    if not updated:
        if existing_content and not existing_content.endswith('\n'):
            lines.append('')
        lines.append(f'GATEWAY_AUTH_TOKEN={token}')
    
    # Write with secure permissions
    content = '\n'.join(lines)
    mode = stat.S_IRUSR | stat.S_IWUSR
    if env_path.exists():
        env_path.chmod(mode)
        env_path.write_text(content, encoding="utf-8")
    else:
        fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as file_obj:
            file_obj.write(content)
    env_path.chmod(mode)  # 0600
    
    logger.info(f"Auth token saved to {env_path} with secure permissions (mode 0600)")