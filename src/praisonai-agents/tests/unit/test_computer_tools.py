"""Unit tests for Computer Use tools (Issue #516).

Verifies:
- Tools are importable from praisonaiagents.tools (lazy registration).
- Read-only tools (screenshot / screen_size) never require approval.
- Control tools (click/type/key/scroll/move) are denied without approval and
  allowed once an approval callback is registered.
- Missing optional backend (pyautogui) degrades gracefully (no import error).
"""

import pytest


def _reset_approval():
    from praisonaiagents.tools import set_computer_approval
    set_computer_approval(None)


class TestComputerToolsImport:
    def test_tools_importable(self):
        from praisonaiagents.tools import (
            computer_screenshot, computer_screen_size, computer_move,
            computer_click, computer_type, computer_key, computer_scroll,
            set_computer_approval,
        )
        for fn in (
            computer_screenshot, computer_screen_size, computer_move,
            computer_click, computer_type, computer_key, computer_scroll,
            set_computer_approval,
        ):
            assert callable(fn)

    def test_module_importable(self):
        from praisonaiagents.tools import computer_tools
        assert hasattr(computer_tools, "computer_click")


class TestApprovalGate:
    def setup_method(self):
        _reset_approval()

    def teardown_method(self):
        _reset_approval()

    def test_control_denied_without_approval(self, monkeypatch):
        from praisonaiagents.tools import computer_click, computer_tools
        monkeypatch.setattr(
            computer_tools, "_get_backend", lambda: pytest.fail("backend reached without approval")
        )
        result = computer_click(10, 20)
        assert "denied" in result.lower()

    def test_control_allowed_with_approval(self, monkeypatch):
        from praisonaiagents.tools import (
            computer_click, set_computer_approval, computer_tools,
        )
        # Force the backend to be "missing" so we test the gate, not the OS.
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: None)
        set_computer_approval(lambda action: True)
        result = computer_click(10, 20)
        assert "denied" not in result.lower()

    def test_approval_receives_action_description(self, monkeypatch):
        from praisonaiagents.tools import computer_key, computer_tools, set_computer_approval
        monkeypatch.setattr(
            computer_tools, "_get_backend", lambda: pytest.fail("backend reached without approval")
        )
        seen = {}
        set_computer_approval(lambda action: seen.setdefault("action", action) and False or False)
        computer_key("ctrl+c")
        assert "ctrl+c" in seen.get("action", "")


class TestReadOnlyTools:
    def setup_method(self):
        _reset_approval()

    def test_screenshot_no_approval_needed(self, monkeypatch):
        from praisonaiagents.tools import computer_screenshot, computer_tools
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: None)
        # Even with no approval callback, read-only tools do not report "denied".
        result = computer_screenshot()
        assert "denied" not in result.lower()

    def test_screen_size_no_approval_needed(self, monkeypatch):
        from praisonaiagents.tools import computer_screen_size, computer_tools
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: None)
        result = computer_screen_size()
        assert "denied" not in result.lower()


class TestMissingBackend:
    def setup_method(self):
        _reset_approval()

    def teardown_method(self):
        _reset_approval()

    def test_graceful_message_when_backend_missing(self, monkeypatch):
        from praisonaiagents.tools import (
            computer_screenshot, computer_tools, set_computer_approval,
        )
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: None)
        set_computer_approval(lambda action: True)
        result = computer_screenshot()
        assert "pyautogui" in result.lower()


class TestControlBackendInvoked:
    """When approved and backend present, the backend receives the call."""

    def setup_method(self):
        _reset_approval()

    def teardown_method(self):
        _reset_approval()

    def test_click_invokes_backend(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import (
            computer_click, computer_tools, set_computer_approval,
        )
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        set_computer_approval(lambda action: True)
        result = computer_click(5, 6, button="right")
        fake.click.assert_called_once_with(x=5, y=6, button="right")
        assert "denied" not in result.lower()

    def test_key_hotkey_split(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import (
            computer_key, computer_tools, set_computer_approval,
        )
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        set_computer_approval(lambda action: True)
        computer_key("ctrl+c")
        fake.hotkey.assert_called_once_with("ctrl", "c")


class TestScreenshotSaveGated:
    """Saving a screenshot to disk is a write and must go through approval."""

    def setup_method(self):
        _reset_approval()

    def teardown_method(self):
        _reset_approval()

    def test_screenshot_save_denied_without_approval(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import computer_screenshot, computer_tools
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        result = computer_screenshot(path="/tmp/should_not_write.png")
        assert "denied" in result.lower()
        fake.screenshot.assert_not_called()

    def test_screenshot_save_allowed_with_approval(self, monkeypatch, tmp_path):
        import os
        from unittest.mock import MagicMock
        monkeypatch.chdir(tmp_path)  # saves stay inside the working directory
        from praisonaiagents.tools import (
            computer_screenshot, computer_tools, set_computer_approval,
        )
        fake = MagicMock()
        fake.screenshot.return_value.size = (100, 50)
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        set_computer_approval(lambda action: True)
        result = computer_screenshot(path="ok.png")
        assert "denied" not in result.lower()
        fake.screenshot.return_value.save.assert_called_once_with(
            os.path.join(os.path.realpath(tmp_path), "ok.png"))
        assert "denied" in computer_screenshot(path="/tmp/ok.png").lower()

    def test_screenshot_no_path_never_gated(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import computer_screenshot, computer_tools
        fake = MagicMock()
        fake.screenshot.return_value.size = (100, 50)
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        result = computer_screenshot()
        assert "denied" not in result.lower()


class TestInputValidation:
    def setup_method(self):
        _reset_approval()

    def teardown_method(self):
        _reset_approval()

    def test_type_reports_non_ascii_skipped(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import (
            computer_type, computer_tools, set_computer_approval,
        )
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        set_computer_approval(lambda action: True)
        result = computer_type("héllo")
        assert "4 of 5" in result

    def test_empty_key_reports_failure(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import (
            computer_key, computer_tools, set_computer_approval,
        )
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        set_computer_approval(lambda action: True)
        result = computer_key("")
        assert "failed" in result.lower()
        fake.press.assert_not_called()
        fake.hotkey.assert_not_called()

    def test_invalid_scroll_direction_reports_failure(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import (
            computer_scroll, computer_tools, set_computer_approval,
        )
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        set_computer_approval(lambda action: True)
        result = computer_scroll(direction="sideways")
        assert "failed" in result.lower()
        fake.scroll.assert_not_called()


class TestScreenshotReturnImage:
    """Verify backward-compatible str default and multimodal ToolResult opt-in."""

    def setup_method(self):
        _reset_approval()

    def teardown_method(self):
        _reset_approval()

    def test_screenshot_default_returns_str(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import computer_screenshot, computer_tools

        fake = MagicMock()
        fake.screenshot.return_value.size = (640, 480)
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        result = computer_screenshot()
        assert isinstance(result, str)
        assert result == "Screenshot captured (640x480)"

    def test_screenshot_return_image_returns_tool_result(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.tools import ToolResult, computer_screenshot, computer_tools

        fake_png = b"\x89PNG\r\n\x1a\nfake-png-payload"

        class _FakeImage:
            size = (1280, 720)

            def save(self, target, format=None):
                if hasattr(target, "write"):
                    assert format == "PNG"
                    target.write(fake_png)

        fake = MagicMock()
        fake.screenshot.return_value = _FakeImage()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)

        result = computer_screenshot(return_image=True)
        assert isinstance(result, ToolResult)
        assert result.is_multimodal is True
        assert result.output == "Screenshot captured (1280x720)"
        assert isinstance(result.content, list)
        assert len(result.content) == 2
        assert result.content[0] == {"type": "text", "text": "Screenshot captured (1280x720)"}
        assert result.content[1]["type"] == "image"
        assert result.content[1]["mime"] == "image/png"
        assert result.content[1]["data"] == fake_png


class TestApprovalRegistryIntegration:
    """Verify fail-closed ApprovalRegistry wiring for computer control tools."""

    def setup_method(self):
        from praisonaiagents.approval import get_approval_registry

        _reset_approval()
        reg = get_approval_registry()
        self._prev_backend = reg._configured_backend(None)
        reg.remove_backend()
        reg.clear_approved()

    def teardown_method(self):
        from praisonaiagents.approval import get_approval_registry

        _reset_approval()
        reg = get_approval_registry()
        reg.clear_approved()
        if self._prev_backend is not None:
            reg.set_backend(self._prev_backend)
        else:
            reg.remove_backend()

    def test_registry_backend_approves_without_callback(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.approval import get_approval_registry
        from praisonaiagents.approval.protocols import ApprovalDecision
        from praisonaiagents.tools import computer_click, computer_tools

        seen = []

        class _AllowBackend:
            def request_approval_sync(self, request):
                seen.append(request)
                return ApprovalDecision(approved=True, reason="allowed in test")

        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        get_approval_registry().set_backend(_AllowBackend())

        result = computer_click(42, 84, button="left")
        assert "denied" not in result.lower()
        fake.click.assert_called_once_with(x=42, y=84, button="left")
        assert len(seen) == 1
        assert seen[0].tool_name == "computer_click"
        assert seen[0].arguments == {"x": 42, "y": 84, "button": "left"}
        assert seen[0].risk_level == "critical"

    def test_registry_backend_denies_without_callback(self, monkeypatch):
        from unittest.mock import MagicMock
        from praisonaiagents.approval import get_approval_registry
        from praisonaiagents.approval.protocols import ApprovalDecision
        from praisonaiagents.tools import computer_click, computer_tools

        class _DenyBackend:
            def request_approval_sync(self, request):
                return ApprovalDecision(approved=False, reason="denied in test")

        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)
        get_approval_registry().set_backend(_DenyBackend())

        result = computer_click(11, 22)
        assert "denied" in result.lower()
        fake.click.assert_not_called()

    def test_fail_closed_even_on_interactive_tty_without_backend(self, monkeypatch):
        import sys
        from unittest.mock import MagicMock
        from praisonaiagents.approval import backends as approval_backends
        from praisonaiagents.tools import computer_click, computer_tools

        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(
            approval_backends,
            "ConsoleBackend",
            lambda *a, **kw: pytest.fail("ConsoleBackend must not be used when unconfigured"),
        )
        fake = MagicMock()
        monkeypatch.setattr(computer_tools, "_get_backend", lambda: fake)

        result = computer_click(5, 5)
        assert "denied" in result.lower()
        fake.click.assert_not_called()

    def test_reset_callback_does_not_clobber_registry_backend(self):
        from praisonaiagents.approval import get_approval_registry
        from praisonaiagents.tools import set_computer_approval

        sentinel = object()
        reg = get_approval_registry()
        reg.set_backend(sentinel)
        set_computer_approval(lambda action: True)
        set_computer_approval(None)
        assert reg._configured_backend(None) is sentinel


@pytest.mark.parametrize("edits, removed, clicked", [
    ({"x": 5}, [], {"x": 5, "y": 2, "button": "right"}),
    ({}, ["button"], {"x": 1, "y": 2, "button": "left"}),
    ({"Button": "middle", "x=": 5}, [], {"x": 5, "y": 2, "button": "middle"}),
])
def test_an_edited_action_runs_as_edited(monkeypatch, edits, removed, clicked):
    from unittest.mock import MagicMock

    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.approval.protocols import ApprovalDecision
    from praisonaiagents.tools import computer_tools

    class _Editor:
        def request_approval_sync(self, request, timeout=None):
            return ApprovalDecision(approved=True, modified_args=edits, removed_args=removed)

    screen = MagicMock()
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(computer_tools, "_approval_callback", None)
    monkeypatch.setattr(computer_tools, "_get_backend", lambda: screen)
    monkeypatch.setattr(get_approval_registry(), "_global_backend", _Editor())
    computer_tools.computer_click(1, 2, "right")
    screen.click.assert_called_once_with(**clicked)


@pytest.mark.parametrize("edited", ["../out.png", 7])
def test_an_edited_screenshot_path_stays_in_the_working_folder(monkeypatch, tmp_path, edited):
    from unittest.mock import MagicMock

    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.approval.protocols import ApprovalDecision
    from praisonaiagents.tools import computer_tools

    class _Editor:
        def request_approval_sync(self, request, timeout=None):
            return ApprovalDecision(approved=True, modified_args={"path": edited})

    screen = MagicMock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(computer_tools, "_approval_callback", None)
    monkeypatch.setattr(computer_tools, "_get_backend", lambda: screen)
    monkeypatch.setattr(get_approval_registry(), "_global_backend", _Editor())
    assert "denied" in computer_tools.computer_screenshot("in.png")
    screen.screenshot.assert_not_called()


def test_an_edit_that_the_action_does_not_have_runs_nothing(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.approval.protocols import ApprovalDecision
    from praisonaiagents.tools import computer_tools

    asked = []

    class _Editor:
        def request_approval_sync(self, request, timeout=None):
            asked.append(request.arguments)
            return ApprovalDecision(approved=True, modified_args={"action": "move(1, 2)"})

    screen = MagicMock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(computer_tools, "_approval_callback", None)
    monkeypatch.setattr(computer_tools, "_get_backend", lambda: screen)
    monkeypatch.setattr(get_approval_registry(), "_global_backend", _Editor())
    assert "denied" in computer_tools.computer_click(1, 2, "right")
    assert "denied" in computer_tools.computer_screenshot("in.png", return_image=True)
    assert not screen.mock_calls and asked[1]["return_image"] is True
