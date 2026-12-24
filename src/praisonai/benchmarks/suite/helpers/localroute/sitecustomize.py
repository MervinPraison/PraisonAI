"""Loaded at interpreter start (via PYTHONPATH) by the opt-in scenarios.

Lets an unmodified program that talks to https://api.openai.com reach the local
mock over real TLS. No API-key, base-URL, proxy or certificate setting is added,
because frameworks choose their route by looking at exactly those:

- the mock's throwaway CA is trusted *in addition to* whatever the program loads;
- every outside host name is refused and written to BENCH_BLOCKED_LOG, so no
  request leaves the machine;
- with BENCH_STOCK_PORT set, api.openai.com resolves to this machine instead, and
  port 443 there leads to the mock.
"""
import os
import socket
import ssl

_ca = os.environ.get("BENCH_CA_FILE")
_port = os.environ.get("BENCH_STOCK_PORT")
_blocked = os.environ.get("BENCH_BLOCKED_LOG")

if _ca:
    with open(_ca) as _f:
        _pem = _f.read()

    def _also_trust(name):
        original = getattr(ssl.SSLContext, name)

        def wrapper(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            _load(self, cadata=_pem)
            return result
        setattr(ssl.SSLContext, name, wrapper)

    _load = ssl.SSLContext.load_verify_locations
    for _name in ("load_verify_locations", "load_default_certs", "set_default_verify_paths"):
        _also_trust(_name)

if _blocked:
    _getaddrinfo, _connect, _connect_ex = socket.getaddrinfo, socket.socket.connect, socket.socket.connect_ex
    _LOCAL = (None, "", "localhost", "127.0.0.1", "::1", "0.0.0.0", "::")

    def _resolve(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if _port and name == "api.openai.com":
            kwargs.pop("family", None)
            return _getaddrinfo("127.0.0.1", port, socket.AF_INET, *args[1:], **kwargs)
        if name in _LOCAL:
            return _getaddrinfo(host, port, *args, **kwargs)
        with open(_blocked, "a") as f:
            f.write(f"{name}\n")
        raise socket.gaierror(socket.EAI_NONAME, f"blocked by the benchmark: {name}")

    def _to_mock(address):
        return ("127.0.0.1", int(_port)) if address[:2] == ("127.0.0.1", 443) else address

    socket.getaddrinfo = _resolve
    if _port:
        socket.socket.connect = lambda self, address: _connect(self, _to_mock(address))
        socket.socket.connect_ex = lambda self, address: _connect_ex(self, _to_mock(address))
