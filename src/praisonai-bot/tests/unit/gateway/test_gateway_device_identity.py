"""Issue #7981: per-device Ed25519 challenge/response at the gateway hello."""

from __future__ import annotations

import asyncio
import base64
from typing import Any, Dict, List

import pytest

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from praisonaiagents.gateway import (  # noqa: E402
    DeviceAuth,
    DeviceIdentityProtocol,
    GatewayConfig,
    SessionConfig,
    device_id_from_public_key,
)
from praisonai_bot.gateway.device_identity import KeyringDeviceIdentity  # noqa: E402
from praisonai_bot.gateway.server import WebSocketGateway  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "test-device-identity-token")
    monkeypatch.chdir(tmp_path)


class _CaptureWS:
    def __init__(self) -> None:
        self.sent: List[Dict[str, Any]] = []
        self._queue: asyncio.Queue = asyncio.Queue()

    async def send_json(self, data: Dict[str, Any]) -> None:
        self.sent.append(dict(data))
        self._queue.put_nowait(dict(data))

    async def next_frame(self, timeout: float = 2.0) -> Dict[str, Any]:
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)

    async def close(self, code=None, reason=None) -> None:
        pass


class _EchoAgent:
    async def achat(self, content: str) -> str:
        return content


def _key():
    key = Ed25519PrivateKey.generate()
    raw = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return key, base64.b64encode(raw).decode()


def _proof(key, pub, nonce, agent_id="a1", signed_at=1700000000) -> DeviceAuth:
    d = DeviceAuth(device_id_from_public_key(pub), pub, "", signed_at, nonce)
    d.signature = base64.b64encode(key.sign(d.signing_payload(agent_id))).decode()
    return d


def test_keyring_is_a_device_identity_protocol():
    assert isinstance(KeyringDeviceIdentity(), DeviceIdentityProtocol)


def test_pending_until_approved_then_revoked():
    ids = KeyringDeviceIdentity()
    key, pub = _key()
    device_id = device_id_from_public_key(pub)

    assert ids.verify(_proof(key, pub, ids.issue_challenge()), agent_id="a1") is None
    assert ids.list_devices()[0]["status"] == "pending"

    assert ids.approve(device_id, role="operator")
    assert ids.verify(_proof(key, pub, ids.issue_challenge()), agent_id="a1") == "operator"

    other_key, other_pub = _key()
    ids.verify(_proof(other_key, other_pub, ids.issue_challenge()), agent_id="a1")
    ids.approve(device_id_from_public_key(other_pub))

    assert ids.revoke(device_id)
    assert ids.verify(_proof(key, pub, ids.issue_challenge()), agent_id="a1") is None
    # Revoking one device leaves the other admitted.
    assert ids.verify(
        _proof(other_key, other_pub, ids.issue_challenge()), agent_id="a1"
    ) == "operator"
    assert not ids.revoke("unknown")


def test_rejects_replay_wrong_agent_wrong_key_and_unknown_nonce():
    ids = KeyringDeviceIdentity()
    key, pub = _key()
    nonce = ids.issue_challenge()
    ids.verify(_proof(key, pub, nonce), agent_id="a1")
    ids.approve(device_id_from_public_key(pub))

    # Nonce already consumed: replay is rejected.
    assert ids.verify(_proof(key, pub, nonce), agent_id="a1") is None
    # Signed for another agent.
    assert ids.verify(_proof(key, pub, ids.issue_challenge(), agent_id="a2"),
                      agent_id="a1") is None
    # Signed by a different private key for the same public key.
    impostor, _ = _key()
    assert ids.verify(_proof(impostor, pub, ids.issue_challenge()), agent_id="a1") is None
    # Nonce never issued.
    assert ids.verify(_proof(key, pub, "not-issued"), agent_id="a1") is None


def test_expired_nonce_rejected():
    ids = KeyringDeviceIdentity(nonce_ttl=-1)
    key, pub = _key()
    assert ids.verify(_proof(key, pub, ids.issue_challenge()), agent_id="a1") is None


def _gateway(identity=None) -> WebSocketGateway:
    gw = WebSocketGateway(
        config=GatewayConfig(session_config=SessionConfig(persist=False)),
        device_identity=identity,
    )
    gw._agents["a1"] = _EchoAgent()
    return gw


async def _hello(gw, ws, device=None, client_id="c-1"):
    gw._clients[client_id] = ws
    frame = {"type": "hello", "agent_id": "a1"}
    if device is not None:
        frame["device"] = dict(device.__dict__)
    await gw._handle_client_message(client_id, frame)
    return await ws.next_frame()


@pytest.mark.asyncio
async def test_hello_unchanged_without_device_identity():
    frame = await _hello(_gateway(), _CaptureWS())
    assert frame["type"] == "hello_ok"


@pytest.mark.asyncio
async def test_optional_mode_admits_hello_without_proof():
    frame = await _hello(_gateway(KeyringDeviceIdentity()), _CaptureWS())
    assert frame["type"] == "hello_ok"


@pytest.mark.asyncio
async def test_required_mode_refuses_hello_without_proof():
    frame = await _hello(_gateway(KeyringDeviceIdentity(required=True)), _CaptureWS())
    assert frame["code"] == "auth_unauthorized"


@pytest.mark.asyncio
async def test_approved_device_admitted_and_bound_to_connection():
    ids = KeyringDeviceIdentity(required=True)
    gw = _gateway(ids)
    key, pub = _key()
    device_id = device_id_from_public_key(pub)

    # First connection enrols the device as pending and is refused.
    nonce = ids.issue_challenge()
    gw._client_device_nonce["c-1"] = nonce
    frame = await _hello(gw, _CaptureWS(), _proof(key, pub, nonce))
    assert frame["code"] == "auth_unauthorized"

    ids.approve(device_id)
    nonce = ids.issue_challenge()
    gw._client_device_nonce["c-2"] = nonce
    frame = await _hello(gw, _CaptureWS(), _proof(key, pub, nonce), client_id="c-2")
    assert frame["type"] == "hello_ok"
    assert gw._client_devices["c-2"] == device_id


@pytest.mark.asyncio
async def test_proof_for_another_connections_nonce_is_refused():
    ids = KeyringDeviceIdentity()
    gw = _gateway(ids)
    key, pub = _key()
    ids.verify(_proof(key, pub, ids.issue_challenge()), agent_id="a1")
    ids.approve(device_id_from_public_key(pub))

    other_nonce = ids.issue_challenge()
    gw._client_device_nonce["c-1"] = ids.issue_challenge()
    frame = await _hello(gw, _CaptureWS(), _proof(key, pub, other_nonce))
    assert frame["code"] == "auth_unauthorized"
