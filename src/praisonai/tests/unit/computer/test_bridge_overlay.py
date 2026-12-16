"""Unit and live UDS loopback tests for DesktopBridgeOverlay and ComputerTools auto-wiring."""

from __future__ import annotations

import json
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from praisonaiagents.computer.protocols import (
    ComputerAction,
    ConfirmPillRequest,
    ConfirmPillResult,
    DisplayGeometry,
    NormPoint,
    NormRect,
    OverlayAnnotation,
    VisualOverlayProtocol,
)
from praisonai.computer.drivers import (
    DesktopBridgeDriver,
    DesktopBridgeOverlay,
    MockComputerDriver,
)
from praisonai.computer.drivers.bridge import (
    WIRE_PREFIX_FORMAT,
    WIRE_PREFIX_LEN,
    WireChannel,
    bind_secure_unix_socket,
    decode_jsonrpc_line,
    encode_wire_frame,
)
from praisonai.computer.drivers.bridge_overlay import (
    DEFAULT_CONFIRM_TIMEOUT_S,
    MIN_CONFIRM_GRACE_MS,
    build_confirm_pill_payload,
    parse_confirm_pill_result,
    serialize_annotation,
)
from praisonai.computer.tools import ComputerTools


_CONTRACTS_DIR = (
    Path(__file__).resolve().parents[4]
    / "praisonai-desktop"
    / "tests"
    / "contracts"
)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def _send_rpc_frame(
    conn: socket.socket, lock: threading.Lock, obj: Dict[str, Any]
) -> None:
    payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    wire = encode_wire_frame(WireChannel.RPC, payload)
    with lock:
        conn.sendall(wire)


class _MultiplexedMockBridgeServer:
    """Minimal framed UDS JSON-RPC server for live DesktopBridgeOverlay tests."""

    def __init__(
        self,
        sock_path: Path,
        *,
        token: str = "overlay-secret",
        handler: Optional[
            Callable[
                [Dict[str, Any], socket.socket, threading.Lock],
                Optional[Dict[str, Any]],
            ]
        ] = None,
    ) -> None:
        self.sock_path = sock_path
        self.token = token
        self.handler = handler
        self.received: List[Tuple[str, Dict[str, Any]]] = []
        self._lock = threading.Lock()
        self._srv = bind_secure_unix_socket(sock_path)
        self._srv.listen(4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self._srv.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
            t.start()

    def _handle_conn(self, conn: socket.socket) -> None:
        wlock = threading.Lock()
        with conn:
            while not self._stop.is_set():
                try:
                    hdr = _recv_exact(conn, WIRE_PREFIX_LEN)
                except OSError:
                    break
                if not hdr:
                    break
                ch, length = struct.unpack(WIRE_PREFIX_FORMAT, hdr)
                body = _recv_exact(conn, length) if length > 0 else b""
                if length > 0 and not body:
                    break
                if ch != int(WireChannel.RPC):
                    continue
                req = decode_jsonrpc_line(body)
                method = str(req.get("method", ""))
                params = dict(req.get("params") or {})
                req_id = req.get("id")

                if method == "auth":
                    if params.get("token") == self.token:
                        _send_rpc_frame(
                            conn,
                            wlock,
                            {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}},
                        )
                    else:
                        _send_rpc_frame(
                            conn,
                            wlock,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {"code": -32001, "message": "unauthorized"},
                            },
                        )
                        break
                    continue

                with self._lock:
                    self.received.append((method, params))

                if self.handler is not None:
                    custom = self.handler(req, conn, wlock)
                    if custom is None:
                        # Handler chose not to reply (e.g. timeout test) or replied itself
                        continue
                    _send_rpc_frame(conn, wlock, custom)
                    continue

                if req_id is not None:
                    _send_rpc_frame(
                        conn,
                        wlock,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}},
                    )

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 1. Protocol Conformance & Tier 1 ConfirmPillRequest.display_id
# ---------------------------------------------------------------------------


def test_desktop_bridge_overlay_satisfies_visual_overlay_protocol() -> None:
    driver = DesktopBridgeDriver(endpoint="/tmp/unused-bridge-overlay.sock")
    overlay = DesktopBridgeOverlay(driver)
    assert isinstance(overlay, VisualOverlayProtocol)

    # ConfirmPillRequest display_id defaults to None (backward-compatible)
    action = ComputerAction(verb="click", point=NormPoint(200.0, 300.0))
    req_default = ConfirmPillRequest(
        request_id="req-default",
        action=action,
        reason="Click button",
    )
    assert req_default.display_id is None

    req_explicit = ConfirmPillRequest(
        request_id="req-disp",
        action=action,
        reason="Click button",
        display_id="display-2",
    )
    assert req_explicit.display_id == "display-2"


# ---------------------------------------------------------------------------
# 2. Canonical JSON Contract Parity with confirm_pill_request.json
# ---------------------------------------------------------------------------


def test_confirm_pill_canonical_json_contract_parity() -> None:
    fixture_path = _CONTRACTS_DIR / "confirm_pill_request.json"
    assert fixture_path.exists(), f"Missing golden fixture: {fixture_path}"
    expected = json.loads(fixture_path.read_text(encoding="utf-8"))

    geom = DisplayGeometry(
        display_id="display-main",
        x=0.0,
        y=0.0,
        width_pt=1440.0,
        height_pt=900.0,
        width_px=2880,
        height_px=1800,
        scale_factor=2.0,
        is_primary=True,
    )
    req = ConfirmPillRequest(
        request_id="req-confirm-001",
        action=ComputerAction(
            verb="click",
            point=NormPoint(500.0, 400.0),
            app_name="Safari",
        ),
        reason="Click Submit Payment in Safari",
        anchor=NormPoint(500.0, 400.0),
        app_name="Safari",
        session_sigil="A7F2",
        timeout_s=30.0,
        display_id="display-main",
    )
    actual = build_confirm_pill_payload(
        req,
        grace_ms=300,
        locale="en-US",
        display_geometry=geom,
    )
    assert actual == expected


def test_confirm_pill_payload_clamping_grace_floor_and_fallbacks() -> None:
    # Out-of-bounds anchor, below-floor grace_ms, non-positive timeout_s
    req = ConfirmPillRequest(
        request_id="req-edge",
        action=ComputerAction(
            verb="click",
            point=NormPoint(-25.0, 1400.0),
            app_name="Terminal",
        ),
        reason="",
        anchor=None,
        app_name="",
        timeout_s=-5.0,
    )
    payload = build_confirm_pill_payload(
        req,
        grace_ms=50,
        locale=None,
        display_id=None,
        session_sigil="SIG1",
    )
    assert payload["request_id"] == "req-edge"
    assert payload["action_id"] == "req-edge"
    assert payload["reason"] == "click"
    assert payload["summary"] == "click"
    assert payload["app_name"] == "Terminal"
    assert payload["target_app"] == "Terminal"
    assert payload["anchor_norm"] == {"x": 0.0, "y": 1000.0}
    assert payload["grace_ms"] == MIN_CONFIRM_GRACE_MS
    assert payload["timeout_s"] == DEFAULT_CONFIRM_TIMEOUT_S
    assert payload["session_sigil"] == "SIG1"
    assert "display_id" not in payload
    assert "locale" not in payload


def test_parse_confirm_pill_result_fails_closed_on_anomalies() -> None:
    # Non-dict response -> denied
    r1 = parse_confirm_pill_result("req-1", "not-a-dict")
    assert r1.approved is False
    assert r1.reason == "invalid_confirm_response"

    # Mismatched request_id -> denied even if approved=True
    r2 = parse_confirm_pill_result(
        "req-1", {"request_id": "req-other", "approved": True}
    )
    assert r2.approved is False
    assert r2.reason == "request_id_mismatch"

    # timed_out=True forces approved=False even if approved=True
    r3 = parse_confirm_pill_result(
        "req-1", {"request_id": "req-1", "approved": True, "timed_out": True}
    )
    assert r3.approved is False
    assert r3.timed_out is True

    # String "true" is NOT treated as boolean True (strict fail-closed)
    r4 = parse_confirm_pill_result(
        "req-1", {"request_id": "req-1", "approved": "true"}
    )
    assert r4.approved is False

    # Decision string fallback ("allow" / "deny")
    r5 = parse_confirm_pill_result(
        "req-1",
        {"action_id": "req-1", "decision": "allow", "physical_verified": True},
    )
    assert r5.approved is True
    assert r5.physical_verified is True


# ---------------------------------------------------------------------------
# 3. Live Multiplexed UDS Round-Trip Tests
# ---------------------------------------------------------------------------


def test_live_uds_overlay_open_annotate_cursor_clear_status_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-ov-") as tmpdir:
        sock_path = Path(tmpdir) / "ov.sock"
        srv = _MultiplexedMockBridgeServer(sock_path, token="tok-ov")
        driver = DesktopBridgeDriver(
            endpoint=str(sock_path),
            token="tok-ov",
            session_id="sess-ov",
            timeout_s=2.0,
            framed=True,
        )
        overlay = DesktopBridgeOverlay(
            driver,
            display_id="display-main",
            locale="en-US",
            session_sigil="B4C9",
        )
        try:
            open_res = overlay.open()
            assert open_res == {"ok": True}
            assert overlay.is_open is True

            # Single annotation with explicit display_id override & NORM1000 clamping
            box = OverlayAnnotation(
                annotation_id="a1",
                kind="box",
                rect=NormRect(100.0, 200.0, 300.0, 150.0),
                label="Submit Button",
                color="#38BDF8",
                ttl_ms=3000,
                window_id="win-7",
            )
            arrow = OverlayAnnotation(
                annotation_id="a2",
                kind="arrow",
                point=NormPoint(100.0, 100.0),
                end_point=NormPoint(400.0, 350.0),
                points=(NormPoint(100.0, 100.0), NormPoint(250.0, 225.0)),
                label="Drag here",
            )
            overlay.show_annotation(box)
            overlay.show_annotations([box, arrow], display_id="display-secondary")

            # Cursor positioning and hiding
            overlay.show_cursor(
                NormPoint(1200.0, -10.0), label="Clicking", state="clicking"
            )
            overlay.hide_cursor()

            # Selective clear vs full clear
            overlay.clear(annotation_id="a1")
            overlay.clear()

            # Visual trust state & status updates
            overlay.set_trust_state(
                "paused", "Password field active", privacy_masked=True
            )
            overlay.set_status("Guiding Safari")

            overlay.close()
            assert overlay.is_open is False

            # Inspect exact RPC traffic received by server
            methods = [m for m, _ in srv.received]
            assert methods == [
                "overlay_open",
                "overlay_annotate",
                "overlay_annotate",
                "overlay_cursor",
                "overlay_cursor",
                "overlay_clear",
                "overlay_clear",
                "overlay_status",
                "overlay_status",
                "overlay_close",
            ]

            _, open_params = srv.received[0]
            assert open_params["display_id"] == "display-main"

            _, ann1_params = srv.received[1]
            assert ann1_params["display_id"] == "display-main"
            assert ann1_params["annotations"] == [serialize_annotation(box)]
            assert ann1_params["annotations"][0]["window_id"] == "win-7"

            _, ann2_params = srv.received[2]
            assert ann2_params["display_id"] == "display-secondary"
            assert len(ann2_params["annotations"]) == 2
            assert ann2_params["annotations"][1]["end_point"] == {
                "x": 400.0,
                "y": 350.0,
            }
            assert len(ann2_params["annotations"][1]["points"]) == 2

            _, cur_show_params = srv.received[3]
            assert cur_show_params["x"] == 1000.0
            assert cur_show_params["y"] == 0.0
            assert cur_show_params["visible"] is True
            assert cur_show_params["state"] == "clicking"
            assert cur_show_params["label"] == "Clicking"
            assert cur_show_params["display_id"] == "display-main"

            _, cur_hide_params = srv.received[4]
            assert cur_hide_params["visible"] is False
            assert cur_hide_params["state"] == "hidden"

            _, clear_sel_params = srv.received[5]
            assert clear_sel_params["annotation_id"] == "a1"

            _, clear_all_params = srv.received[6]
            assert clear_all_params["annotation_id"] is None

            _, trust_params = srv.received[7]
            assert trust_params["state"] == "paused"
            assert trust_params["mode"] == "paused"
            assert trust_params["message"] == "Password field active"
            assert trust_params["status"] == "Password field active"
            assert trust_params["privacy_masked"] is True
            assert trust_params["session_sigil"] == "B4C9"

            _, status_params = srv.received[8]
            assert status_params["state"] == "active"
            assert status_params["status"] == "Guiding Safari"
            assert status_params["privacy_masked"] is False
        finally:
            driver.close()
            srv.close()


def test_live_uds_confirm_request_approve_deny_async_error_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-cfm-") as tmpdir:
        sock_path = Path(tmpdir) / "cfm.sock"

        def _handler(
            req: Dict[str, Any], conn: socket.socket, wlock: threading.Lock
        ) -> Optional[Dict[str, Any]]:
            if req.get("method") != "confirm_request":
                return {"jsonrpc": "2.0", "id": req.get("id"), "result": {"ok": True}}
            params = req.get("params") or {}
            rid = params.get("request_id")
            if rid == "req-allow":
                return {
                    "jsonrpc": "2.0",
                    "id": req.get("id"),
                    "result": {
                        "request_id": rid,
                        "approved": True,
                        "physical_verified": True,
                        "timed_out": False,
                    },
                }
            if rid == "req-deny":
                return {
                    "jsonrpc": "2.0",
                    "id": req.get("id"),
                    "result": {
                        "request_id": rid,
                        "approved": False,
                        "reason": "user_clicked_deny",
                        "physical_verified": True,
                        "timed_out": False,
                    },
                }
            if rid == "req-async-allow":
                def _push_decision() -> None:
                    time.sleep(0.03)
                    _send_rpc_frame(
                        conn,
                        wlock,
                        {
                            "jsonrpc": "2.0",
                            "method": "confirm_decision",
                            "params": {
                                "request_id": rid,
                                "approved": True,
                                "physical_verified": True,
                            },
                        },
                    )

                threading.Thread(target=_push_decision, daemon=True).start()
                return {
                    "jsonrpc": "2.0",
                    "id": req.get("id"),
                    "result": {"pending": True, "request_id": rid},
                }
            if rid == "req-error":
                return {
                    "jsonrpc": "2.0",
                    "id": req.get("id"),
                    "error": {"code": -32003, "message": "overlay disabled in safe mode"},
                }
            if rid == "req-timeout":
                # Deliberately do not reply so client times out
                return None
            return None

        srv = _MultiplexedMockBridgeServer(
            sock_path, token="tok-cfm", handler=_handler
        )
        driver = DesktopBridgeDriver(
            endpoint=str(sock_path),
            token="tok-cfm",
            session_id="sess-cfm",
            timeout_s=0.3,
            framed=True,
        )
        overlay = DesktopBridgeOverlay(
            driver,
            display_id="display-main",
            locale="en-US",
            session_sigil="A7F2",
        )
        action = ComputerAction(
            verb="click", point=NormPoint(500.0, 400.0), app_name="Safari"
        )
        try:
            # 1. Approved
            res_allow = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-allow",
                    action=action,
                    reason="Click Submit Payment in Safari",
                    anchor=NormPoint(500.0, 400.0),
                    app_name="Safari",
                    timeout_s=10.0,
                    display_id="display-main",
                )
            )
            assert isinstance(res_allow, ConfirmPillResult)
            assert res_allow.approved is True
            assert res_allow.physical_verified is True
            assert res_allow.timed_out is False

            # Verify wire payload sent for req-allow
            method_name, sent_payload = srv.received[0]
            assert method_name == "confirm_request"
            assert sent_payload["request_id"] == "req-allow"
            assert sent_payload["action_id"] == "req-allow"
            assert sent_payload["summary"] == "Click Submit Payment in Safari"
            assert sent_payload["reason"] == "Click Submit Payment in Safari"
            assert sent_payload["app_name"] == "Safari"
            assert sent_payload["target_app"] == "Safari"
            assert sent_payload["display_id"] == "display-main"
            assert sent_payload["anchor_norm"] == {"x": 500.0, "y": 400.0}
            assert sent_payload["grace_ms"] == 300
            assert sent_payload["timeout_s"] == 10.0
            assert sent_payload["locale"] == "en-US"
            assert sent_payload["session_sigil"] == "A7F2"

            # 2. Denied
            res_deny = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-deny",
                    action=action,
                    reason="Delete repository",
                    app_name="Safari",
                )
            )
            assert res_deny.approved is False
            assert res_deny.timed_out is False
            assert res_deny.reason == "user_clicked_deny"

            # 3. Pending + async confirm_decision notification
            res_async = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-async-allow",
                    action=action,
                    reason="Confirm async",
                    app_name="Safari",
                    timeout_s=2.0,
                )
            )
            assert res_async.approved is True
            assert res_async.physical_verified is True

            # 4. RPC error -> fail closed
            res_err = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-error",
                    action=action,
                    reason="Should fail closed",
                    app_name="Safari",
                )
            )
            assert res_err.approved is False
            assert res_err.timed_out is False
            assert "bridge_error" in res_err.reason

            # 5. Timeout -> fail closed with timed_out=True
            res_timeout = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-timeout",
                    action=action,
                    reason="Should time out",
                    app_name="Safari",
                    timeout_s=0.2,
                )
            )
            assert res_timeout.approved is False
            assert res_timeout.timed_out is True
            assert "confirmation_timed_out" in res_timeout.reason
        finally:
            driver.close()
            srv.close()


# ---------------------------------------------------------------------------
# 4. ComputerTools Auto-Wiring
# ---------------------------------------------------------------------------


def test_computer_tools_auto_wires_desktop_bridge_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")

    # MockComputerDriver preserves existing behavior (overlay remains None)
    mock_tools = ComputerTools(mode="guide", driver=MockComputerDriver())
    assert mock_tools.overlay is None
    assert mock_tools.engine.overlay is None

    # Explicit custom overlay is preserved even with DesktopBridgeDriver
    class _CustomOverlay:
        def show_annotation(self, annotation: OverlayAnnotation) -> None:
            return None

        def show_cursor(self, point: NormPoint, label: str = "") -> None:
            return None

        def request_confirmation(
            self, request: ConfirmPillRequest
        ) -> ConfirmPillResult:
            return ConfirmPillResult(request_id=request.request_id, approved=False)

        def clear(self, annotation_id: Optional[str] = None) -> None:
            return None

        def close(self) -> None:
            return None

    custom_ov = _CustomOverlay()
    unused_bridge = DesktopBridgeDriver(endpoint="/tmp/unused-custom-ov.sock")
    tools_custom = ComputerTools(
        mode="guide", driver=unused_bridge, overlay=custom_ov
    )
    assert tools_custom.overlay is custom_ov

    # DesktopBridgeDriver subclass is also auto-wired
    class _SubBridge(DesktopBridgeDriver):
        pass

    sub_tools = ComputerTools(
        mode="guide", driver=_SubBridge(endpoint="/tmp/unused-sub.sock")
    )
    assert isinstance(sub_tools.overlay, DesktopBridgeOverlay)
    assert sub_tools.engine.overlay is sub_tools.overlay

    # Live UDS round-trip through ComputerTools auto-wired overlay
    with tempfile.TemporaryDirectory(prefix="prai-ct-") as tmpdir:
        sock_path = Path(tmpdir) / "ct.sock"
        srv = _MultiplexedMockBridgeServer(sock_path, token="tok-ct")
        bridge_driver = DesktopBridgeDriver(
            endpoint=str(sock_path),
            token="tok-ct",
            session_id="sess-ct",
            timeout_s=2.0,
            framed=True,
        )
        try:
            tools = ComputerTools(mode="guide", driver=bridge_driver)
            assert isinstance(tools.overlay, DesktopBridgeOverlay)
            assert isinstance(tools.overlay, VisualOverlayProtocol)
            assert tools.overlay.driver is bridge_driver
            assert tools.engine.overlay is tools.overlay

            hl = tools.guide_highlight(420.0, 310.0, label="Click Submit")
            assert hl["rendered"] is True

            stop = tools.stop_computer_session()
            assert stop["stopped"] is True

            methods = [m for m, _ in srv.received]
            assert "overlay_annotate" in methods
            assert "release_all_modifiers" in methods
            assert "overlay_clear" in methods
        finally:
            bridge_driver.close()
            srv.close()


# ---------------------------------------------------------------------------
# 5. ConfirmPill Timeout Propagation & Best-Effort Dismiss (Finding #4)
# ---------------------------------------------------------------------------


def test_confirm_request_passes_extended_timeout_and_handles_legacy_mock_driver() -> None:
    calls: List[Tuple[str, Dict[str, Any], Optional[float]]] = []

    class _RecordingDriver:
        def call_rpc(
            self,
            method: str,
            params: Optional[Dict[str, Any]] = None,
            *,
            timeout_s: Optional[float] = None,
        ) -> Any:
            calls.append((method, dict(params or {}), timeout_s))
            return {
                "request_id": (params or {}).get("request_id"),
                "approved": True,
                "physical_verified": True,
            }

    overlay = DesktopBridgeOverlay(_RecordingDriver())  # type: ignore[arg-type]
    action = ComputerAction(verb="click", point=NormPoint(100.0, 200.0), app_name="Safari")

    res_60 = overlay.request_confirmation(
        ConfirmPillRequest(
            request_id="req-60s",
            action=action,
            reason="Confirm 60s",
            timeout_s=60.0,
        )
    )
    assert res_60.approved is True
    assert len(calls) == 1
    assert calls[0][0] == "confirm_request"
    assert calls[0][2] is not None and calls[0][2] >= 65.0

    res_cap = overlay.request_confirmation(
        ConfirmPillRequest(
            request_id="req-cap",
            action=action,
            reason="Confirm huge timeout",
            timeout_s=999.0,
        )
    )
    assert res_cap.approved is True
    assert calls[1][2] == 305.0

    # Legacy mock driver whose call_rpc does not accept timeout_s still works cleanly
    legacy_calls: List[str] = []

    class _LegacyMockDriver:
        def call_rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
            legacy_calls.append(method)
            return {"request_id": (params or {}).get("request_id"), "approved": True}

    legacy_overlay = DesktopBridgeOverlay(_LegacyMockDriver())  # type: ignore[arg-type]
    res_legacy = legacy_overlay.request_confirmation(
        ConfirmPillRequest(
            request_id="req-legacy",
            action=action,
            reason="Legacy driver",
            timeout_s=60.0,
        )
    )
    assert res_legacy.approved is True
    assert legacy_calls == ["confirm_request"]


def test_confirm_request_delayed_reply_exceeds_driver_default_and_timeout_dismisses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-cfm-to-") as tmpdir:
        sock_path = Path(tmpdir) / "cfm_to.sock"
        dismiss_seen = threading.Event()

        def _handler(
            req: Dict[str, Any], conn: socket.socket, wlock: threading.Lock
        ) -> Optional[Dict[str, Any]]:
            method = req.get("method")
            params = req.get("params") or {}
            if method == "dismiss_confirm":
                dismiss_seen.set()
                return {"jsonrpc": "2.0", "id": req.get("id"), "result": {"ok": True}}
            if method != "confirm_request":
                return {"jsonrpc": "2.0", "id": req.get("id"), "result": {"ok": True}}
            rid = params.get("request_id")
            if rid == "req-delayed-allow":
                def _delayed_reply(req_id: Any) -> None:
                    # Exceeds driver's default 0.05s timeout, well within confirm timeout 0.5s
                    time.sleep(0.15)
                    _send_rpc_frame(
                        conn,
                        wlock,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "request_id": rid,
                                "approved": True,
                                "physical_verified": True,
                            },
                        },
                    )

                threading.Thread(
                    target=_delayed_reply, args=(req.get("id"),), daemon=True
                ).start()
                return None
            if rid == "req-genuine-timeout":
                return None
            return None

        srv = _MultiplexedMockBridgeServer(
            sock_path, token="tok-to", handler=_handler
        )
        # Deliberately tiny driver default timeout (0.05s) to prove confirm_request overrides it
        driver = DesktopBridgeDriver(
            endpoint=str(sock_path),
            token="tok-to",
            session_id="sess-to",
            timeout_s=0.05,
            framed=True,
        )
        overlay = DesktopBridgeOverlay(driver, display_id="display-main")
        action = ComputerAction(verb="click", point=NormPoint(200.0, 200.0), app_name="Safari")
        try:
            # Delayed reply (0.15s > 0.05s default) succeeds with explicit confirm timeout 0.5s
            res_ok = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-delayed-allow",
                    action=action,
                    reason="Delayed approval",
                    timeout_s=0.5,
                )
            )
            assert res_ok.approved is True
            assert res_ok.timed_out is False

            # Genuine timeout sends best-effort dismiss_confirm and fails closed
            res_to = overlay.request_confirmation(
                ConfirmPillRequest(
                    request_id="req-genuine-timeout",
                    action=action,
                    reason="Never answered",
                    timeout_s=0.15,
                )
            )
            assert res_to.approved is False
            assert res_to.timed_out is True
            assert "confirmation_timed_out" in res_to.reason
            assert dismiss_seen.wait(timeout=1.0) is True

            dismiss_calls = [p for m, p in srv.received if m == "dismiss_confirm"]
            assert len(dismiss_calls) == 1
            assert dismiss_calls[0]["request_id"] == "req-genuine-timeout"
        finally:
            driver.close()
            srv.close()


def test_confirm_timeout_ignores_dismiss_transport_error() -> None:
    seen_calls: List[Tuple[str, Optional[float]]] = []

    class _FailingDismissDriver:
        def call_rpc(
            self,
            method: str,
            params: Optional[Dict[str, Any]] = None,
            *,
            timeout_s: Optional[float] = None,
        ) -> Any:
            seen_calls.append((method, timeout_s))
            if method == "confirm_request":
                raise TimeoutError("confirm timed out")
            raise ConnectionError("bridge already closed")

    overlay = DesktopBridgeOverlay(_FailingDismissDriver())  # type: ignore[arg-type]
    action = ComputerAction(verb="click", point=NormPoint(50.0, 50.0))
    res = overlay.request_confirmation(
        ConfirmPillRequest(
            request_id="req-fail-dismiss",
            action=action,
            reason="Test error tolerance",
            timeout_s=60.0,
        )
    )
    assert res.approved is False
    assert res.timed_out is True
    assert seen_calls == [("confirm_request", 65.0), ("dismiss_confirm", 2.0)]
