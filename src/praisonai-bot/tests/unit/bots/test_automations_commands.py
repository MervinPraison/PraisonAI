"""Tests for the automation-suggestion & blueprint chat helpers.

Covers the new /automations and /blueprint conversational surface that wires
the already-built consent-first SuggestionEngine + BlueprintCatalogue onto the
gateway. These run without any platform SDK by exercising the shared helpers in
``_automations`` directly.
"""

from praisonai_bot.bots import _automations
from praisonai_bot.bots._commands import CommandRegistry


def test_automations_and_blueprint_are_registered_builtins():
    reg = CommandRegistry()
    names = reg.get_command_names()
    assert "automations" in names
    assert "blueprint" in names
    assert reg.get_command("automations")["builtin"] is True
    assert reg.get_command("blueprint")["builtin"] is True


def test_callback_round_trip():
    assert _automations.accept_callback("sug_1") == "sug:accept:sug_1"
    assert _automations.dismiss_callback("sug_1") == "sug:dismiss:sug_1"


def test_parse_callback_valid():
    assert _automations.parse_callback("accept:sug_1") == ("accept", "sug_1")
    assert _automations.parse_callback("dismiss:sug_9") == ("dismiss", "sug_9")


def test_parse_callback_malformed():
    assert _automations.parse_callback("") == (None, None)
    assert _automations.parse_callback("accept") == (None, None)
    assert _automations.parse_callback("bogus:sug_1") == (None, None)
    assert _automations.parse_callback("accept:") == (None, None)


def test_parse_slot_args_coerces_ints():
    slots = _automations._parse_slot_args("hour=8 weekdays=mon-fri interval=30")
    assert slots == {"hour": 8, "weekdays": "mon-fri", "interval": 30}


def test_parse_slot_args_ignores_bad_tokens():
    slots = _automations._parse_slot_args("hour=8 garbage =bad key=")
    assert slots["hour"] == 8
    assert "garbage" not in slots


def test_format_automations_header():
    assert "no pending" in _automations.format_automations_header(0).lower()
    assert "1 pending automation suggestion:" in _automations.format_automations_header(1)
    assert "2 pending automation suggestions:" in _automations.format_automations_header(2)


class _FakeSuggestion:
    def __init__(self, sid, blueprint, slots, reason):
        self.id = sid
        self.blueprint_name = blueprint
        self.slots = slots
        self.reason = reason
        self.deliver = ""
        self.dismissed = False
        self.accepted = False
        self.expires_at = 0
        self.principal = None


class _FakeEngine:
    """Test double mirroring the real ``SuggestionEngine`` principal-aware API.

    ``pending``/``dismiss``/``accept`` accept an optional ``principal`` so the
    gateway wiring (which threads ``SessionContext.unified_user_id`` through as
    ``principal``) exercises the same call signature it does in production.
    """

    def __init__(self, pending):
        self._pending = pending
        self.dismissed = []

    def pending(self, principal=None):
        if principal is None:
            return self._pending
        return [s for s in self._pending if getattr(s, "principal", None) == principal]

    def dismiss(self, sug_id, principal=None):
        self.dismissed.append(sug_id)
        return True

    def accept(self, sug_id, principal=None):
        return True

    def get_suggestion(self, sug_id):
        for s in self._pending:
            if s.id == sug_id:
                return s
        return None


def test_list_suggestions_renders_buttons(monkeypatch):
    fake = _FakeEngine([
        _FakeSuggestion("sug_1", "morning-brief", {"hour": 8}, "Daily pattern"),
    ])
    monkeypatch.setattr(_automations, "_engine", lambda: fake)

    items = _automations.list_suggestions()
    assert len(items) == 1
    item = items[0]
    assert item["id"] == "sug_1"
    assert "morning-brief" in item["text"]
    assert item["buttons"][0] == ("✓ Accept", "sug:accept:sug_1")
    assert item["buttons"][1] == ("✕ Dismiss", "sug:dismiss:sug_1")


def test_list_suggestions_empty_when_no_engine(monkeypatch):
    monkeypatch.setattr(_automations, "_engine", lambda: None)
    assert _automations.list_suggestions() == []


def test_dismiss_suggestion(monkeypatch):
    fake = _FakeEngine([_FakeSuggestion("sug_1", "morning-brief", {}, "r")])
    monkeypatch.setattr(_automations, "_engine", lambda: fake)
    result = _automations.dismiss_suggestion("sug_1")
    assert "sug_1" in fake.dismissed
    assert "Dismissed" in result


def test_accept_missing_suggestion(monkeypatch):
    fake = _FakeEngine([])
    monkeypatch.setattr(_automations, "_engine", lambda: fake)
    result = _automations.accept_suggestion("nope")
    assert "already been handled" in result or "not found" in result


def test_accept_unavailable_engine(monkeypatch):
    monkeypatch.setattr(_automations, "_engine", lambda: None)
    result = _automations.accept_suggestion("sug_1")
    assert "not available" in result


def test_create_from_blueprint_usage_when_empty():
    text = _automations.create_from_blueprint("")
    # Either usage help or unavailable message, but never a crash.
    assert isinstance(text, str) and text


def test_dismiss_suggestion_blocks_reproposal_across_restarts_and_isolates_users(
    tmp_path, monkeypatch
):
    """End-to-end bot flow: dismissing via _automations prevents re-suggesting
    the same automation to that user (including across fresh engine instances),
    without affecting another user."""
    from praisonai.scheduler.suggestion_engine import SuggestionEngine
    from praisonaiagents.session.context import (
        clear_session_context,
        set_session_context,
    )

    store_path = str(tmp_path / "suggestions.json")
    # Mirror production: _engine() constructs a fresh SuggestionEngine per call.
    monkeypatch.setattr(_automations, "_engine", lambda: SuggestionEngine(store_path=store_path))

    alice_sug = SuggestionEngine(store_path=store_path).propose(
        "morning-brief", slots={"hour": 8}, principal="alice", reason="Daily pattern"
    )
    assert alice_sug is not None

    # Alice sees her suggestion and dismisses it via the bot helper.
    tok = set_session_context(unified_user_id="alice")
    try:
        items = _automations.list_suggestions()
        assert [i["id"] for i in items] == [alice_sug]

        reply = _automations.dismiss_suggestion(alice_sug)
        assert "Dismissed" in reply
        assert _automations.list_suggestions() == []
    finally:
        clear_session_context(tok)

    # Re-proposing or observing the same automation for Alice after restart fails.
    fresh = SuggestionEngine(store_path=store_path)
    assert fresh.propose("morning-brief", slots={"hour": 8}, principal="alice") is None
    assert fresh.observe("morning-brief", slots={"hour": 8}, principal="alice", threshold=1) is None

    tok = set_session_context(unified_user_id="alice")
    try:
        assert _automations.list_suggestions() == []
    finally:
        clear_session_context(tok)

    # Bob is unaffected by Alice's dismissal and can still receive the same suggestion.
    bob_sug = fresh.propose("morning-brief", slots={"hour": 8}, principal="bob")
    assert bob_sug is not None

    tok = set_session_context(unified_user_id="bob")
    try:
        bob_items = _automations.list_suggestions()
        assert [i["id"] for i in bob_items] == [bob_sug]
    finally:
        clear_session_context(tok)
