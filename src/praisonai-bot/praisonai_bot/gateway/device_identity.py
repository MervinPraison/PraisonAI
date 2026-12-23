"""Ed25519 implementation of the core ``DeviceIdentityProtocol`` (Issue #7981).

A device proves possession of its private key by signing
``DeviceAuth.signing_payload(agent_id)`` over a single-use, server-issued
nonce. Devices with a valid proof are recorded as *pending* until the operator
approves them; only approved, non-revoked devices are admitted.
"""

from __future__ import annotations

import base64
import secrets
import threading
import time
from typing import Any, Dict, List, Optional

from praisonaiagents.gateway.protocols import DeviceAuth, device_id_from_public_key


class KeyringDeviceIdentity:
    """In-memory device registry and challenge store (``DeviceIdentityProtocol``).

    Args:
        nonce_ttl: Seconds an issued challenge stays valid.
        required: When ``True`` the gateway refuses a ``hello`` without a valid
            device proof; when ``False`` a proof is verified only if offered.
    """

    def __init__(self, *, nonce_ttl: float = 120.0, required: bool = False) -> None:
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Device identity needs Ed25519 support: pip install cryptography"
            ) from exc
        self.nonce_ttl = float(nonce_ttl)
        self.required = bool(required)
        self._nonces: Dict[str, float] = {}
        self._devices: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def issue_challenge(self) -> str:
        nonce = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._nonces = {n: t for n, t in self._nonces.items() if t > now}
            self._nonces[nonce] = now + self.nonce_ttl
        return nonce

    def verify(self, device: DeviceAuth, *, agent_id: str) -> Optional[str]:
        with self._lock:
            expires = self._nonces.pop(device.nonce, None)  # single use
        if expires is None or expires <= time.monotonic():
            return None
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        try:
            if device.device_id != device_id_from_public_key(device.public_key):
                return None
            key = Ed25519PublicKey.from_public_bytes(
                base64.b64decode(device.public_key, validate=True)
            )
            key.verify(
                base64.b64decode(device.signature, validate=True),
                device.signing_payload(agent_id),
            )
        except (ValueError, InvalidSignature):
            return None
        with self._lock:
            record = self._devices.setdefault(device.device_id, {
                "device_id": device.device_id,
                "public_key": device.public_key,
                "status": "pending",
                "role": None,
                "approved_via": None,
            })
            record["last_seen"] = int(time.time())
            return record["role"] if record["status"] == "approved" else None

    def approve(self, device_id: str, *, role: str = "operator", via: str = "operator") -> bool:
        """Approve a known device under ``role``; ``False`` if it is unknown."""
        with self._lock:
            record = self._devices.get(device_id)
            if record is None:
                return False
            record.update(status="approved", role=role, approved_via=via)
            return True

    def list_devices(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._devices.values()]

    def revoke(self, device_id: str) -> bool:
        with self._lock:
            record = self._devices.get(device_id)
            if record is None:
                return False
            record.update(status="revoked", role=None)
            return True
