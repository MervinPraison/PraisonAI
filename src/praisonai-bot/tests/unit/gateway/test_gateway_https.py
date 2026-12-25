"""The gateway serves HTTPS when ``ssl_cert`` and ``ssl_key`` are set."""

import asyncio
import datetime
import socket
import ssl
import urllib.request
from pathlib import Path

import pytest
from praisonaiagents.gateway import GatewayConfig

from praisonai_bot.gateway.port_utils import GatewayPIDLock, local_endpoint, state_lock
from praisonai_bot.gateway.server import WebSocketGateway

pytest.importorskip("uvicorn")
x509 = pytest.importorskip("cryptography.x509")


def _certificate(folder, name):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = folder / f"{name}.crt", folder / f"{name}.key"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    return str(cert_file), str(key_file)


@pytest.fixture
def pair(tmp_path):
    return _certificate(tmp_path, "gateway.example.test")


@pytest.fixture
def port(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve(port, settings, check):
    """Start the gateway from a config file's ``gateway`` block, run *check*, stop it."""
    async def run():
        gateway = WebSocketGateway(host="127.0.0.1", port=port)
        cfg = {"gateway": {"host": "127.0.0.1", "port": port, **settings}}
        gateway.load_gateway_config = lambda path: cfg
        task = asyncio.create_task(gateway.start_with_config(cfg))
        try:
            for _ in range(200):
                if task.done() or (gateway._server and gateway._server.started):
                    break
                await asyncio.sleep(0.05)
            if task.done():
                task.result()
            return await asyncio.to_thread(check)
        finally:
            await gateway.stop()
            await asyncio.gather(task, return_exceptions=True)

    return asyncio.run(run())


def _probes(port):
    from praisonai_bot.cli.commands.gateway import _fetch_gateway, _resolve_gateway_rest_url
    from praisonai_bot.cli.commands.mint_link import get_gateway_base_url
    from praisonai_bot.gateway.preflight import _http_get_json

    return {
        "status": _fetch_gateway("127.0.0.1", port, "/health")[0],
        "test": _http_get_json("127.0.0.1", port, "/health").status_code,
        "control": _resolve_gateway_rest_url(None, "127.0.0.1", port),
        "link": get_gateway_base_url(),
    }


def test_both_files_serve_https_and_local_commands_follow(port, pair, monkeypatch):
    monkeypatch.setenv("GATEWAY_PORT", str(port))

    def check():
        context = ssl.create_default_context(cafile=pair[0])
        context.check_hostname = False
        with urllib.request.urlopen(
                f"https://127.0.0.1:{port}/health", timeout=5, context=context) as response:
            assert response.status == 200
        with pytest.raises(OSError):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
        return _probes(port)

    base = f"https://127.0.0.1:{port}"
    assert _serve(port, {"ssl_cert": pair[0], "ssl_key": pair[1]}, check) == {
        "status": 200, "test": 200, "control": f"{base}/", "link": base}


@pytest.mark.parametrize("settings", [{}, {"ssl_cert": "", "ssl_key": ""}])
def test_without_a_certificate_the_gateway_serves_http(port, settings, monkeypatch, caplog):
    monkeypatch.setenv("GATEWAY_PORT", str(port))
    base = f"http://127.0.0.1:{port}"
    assert _serve(port, settings, lambda: _probes(port)) == {
        "status": 200, "test": 200, "control": f"{base}/", "link": base}
    assert ("HTTPS is off" in caplog.text) is bool(settings)


@pytest.mark.parametrize("settings, text", [
    ({"ssl_cert": "CERT"}, "ssl_key is missing"),
    ({"ssl_cert": "", "ssl_key": "KEY"}, "ssl_cert is missing"),
    ({"ssl_cert": "/nowhere/c.pem", "ssl_key": "KEY"}, "cannot serve HTTPS"),
])
def test_an_incomplete_pair_stops_the_start(port, pair, settings, text):
    named = {"CERT": pair[0], "KEY": pair[1]}
    settings = {key: named.get(value, value) for key, value in settings.items()}
    with pytest.raises(ValueError, match=text):
        _serve(port, settings, lambda: None)
    with pytest.raises(ValueError, match=text):
        asyncio.run(WebSocketGateway(
            config=GatewayConfig(host="127.0.0.1", port=port, **settings)).start())


def test_a_local_request_trusts_only_the_gateways_own_certificate(port, pair, tmp_path):
    lock = GatewayPIDLock(host="127.0.0.1", port=port)
    lock.ssl_cert = _certificate(tmp_path, "other.example.test")[0]
    assert lock.acquire_lock("127.0.0.1", port)
    scheme, tls = local_endpoint("127.0.0.1", port)
    lock.release_lock()
    assert scheme == "https"

    def check():
        with pytest.raises(OSError, match="certificate verify failed"):
            urllib.request.urlopen(
                f"https://127.0.0.1:{port}/health", timeout=5, **tls)

    _serve(port, {"ssl_cert": pair[0], "ssl_key": pair[1]}, check)


def test_a_gateway_on_another_machine_is_not_asked_over_https(port, pair):
    lock = state_lock()
    lock.ssl_cert = pair[0]
    assert lock.acquire_lock("127.0.0.1", port)
    try:
        assert local_endpoint("localhost", port)[0] == "https"
        assert local_endpoint("192.0.2.10", port) == ("http", {})
    finally:
        lock.release_lock()


def test_local_commands_reach_the_gateway_after_its_certificate_file_is_renewed(port, pair, tmp_path):
    renewed = _certificate(tmp_path, "renewed.example.test")

    def check():
        from praisonai_bot.cli.commands.gateway import _fetch_gateway

        for path, new in zip(pair, renewed):
            Path(path).write_bytes(Path(new).read_bytes())
        return _fetch_gateway("127.0.0.1", port, "/health")[0]

    assert _serve(port, {"ssl_cert": pair[0], "ssl_key": pair[1]}, check) == 200


def test_the_lock_holds_no_private_key_from_a_combined_file(port, pair, tmp_path):
    combined = tmp_path / "combined.pem"
    combined.write_bytes(Path(pair[1]).read_bytes() + Path(pair[0]).read_bytes())
    key = "".join(Path(pair[1]).read_text().splitlines()[1:-1])

    def check():
        lock = GatewayPIDLock(host="127.0.0.1", port=port).lock_file.read_text()
        return key in lock, _probes(port)["status"]

    settings = {"ssl_cert": str(combined), "ssl_key": str(combined)}
    assert _serve(port, settings, check) == (False, 200)
