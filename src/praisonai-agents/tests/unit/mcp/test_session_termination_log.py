"""A benign DELETE-at-close status must not print a WARNING; real failures still do (#7133)."""

import logging

import pytest

from praisonaiagents.mcp import mcp_http_stream as mod


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def sdk_logger():
    sdk = logging.getLogger("mcp.client.streamable_http")
    saved_filters, saved_level = list(sdk.filters), sdk.level
    handler = _Capture()
    sdk.addHandler(handler)
    sdk.setLevel(logging.DEBUG)
    try:
        mod._install_session_termination_filter()
        yield sdk, handler
    finally:
        sdk.removeHandler(handler)
        sdk.filters[:] = saved_filters
        sdk.setLevel(saved_level)


@pytest.mark.parametrize("status", [404, 405, 410])
def test_benign_teardown_status_is_not_a_warning(sdk_logger, status):
    sdk, handler = sdk_logger
    # Same call shape as mcp.client.streamable_http.terminate_session.
    sdk.warning(f"Session termination failed: {status}")
    assert handler.messages == []


@pytest.mark.parametrize("message", [
    "Session termination failed: 401",
    "Session termination failed: 500",
    "Session termination failed: cannot schedule new futures after shutdown",
    "Some other transport warning",
])
def test_other_warnings_still_surface(sdk_logger, message):
    sdk, handler = sdk_logger
    sdk.warning(message)
    assert handler.messages == [message]


def test_install_is_idempotent(sdk_logger):
    sdk, _ = sdk_logger
    mod._install_session_termination_filter()
    mod._install_session_termination_filter()
    assert sum(isinstance(f, mod._BenignSessionTerminationFilter) for f in sdk.filters) == 1
