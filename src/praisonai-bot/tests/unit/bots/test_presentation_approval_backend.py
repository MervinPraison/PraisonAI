"""Tests for the durable, actor-authorised ApprovalProtocol backend that wires
the PresentationApprovalHandler into the standard approval contract."""

import asyncio

from praisonai_bot.bots._presentation_approval_backend import PresentationApprovalBackend


def _make_request(approval_id="abc123", tool_name="delete_file"):
    from praisonaiagents.approval import ApprovalRequest

    return ApprovalRequest(
        tool_name=tool_name,
        arguments={"path": "/etc/passwd"},
        risk_level="high",
        approval_id=approval_id,
    )


def test_implements_approval_protocol():
    from praisonaiagents.approval import ApprovalProtocol

    backend = PresentationApprovalBackend(allowed_actors={"owner"})
    assert isinstance(backend, ApprovalProtocol)


def test_authorized_actor_approves_via_callback():
    async def run():
        backend = PresentationApprovalBackend(allowed_actors={"owner"})
        request = _make_request()

        async def approve_later():
            await asyncio.sleep(0.01)
            return await backend.handle_callback(
                request.approval_id, "allow", actor="owner"
            )

        async def ask():
            return await _request_with_timeout(backend, request, 1.0)

        decision, handled = await asyncio.gather(ask(), approve_later())
        return decision, handled

    decision, handled = asyncio.run(run())
    assert handled is True
    assert decision.approved is True
    assert decision.metadata["approval_id"] == "abc123"


def test_changed_and_removed_arguments_reach_the_decision_and_the_store(tmp_path):
    import json
    import sqlite3

    from praisonai_bot.bots._approval_store import ApprovalStore

    path = tmp_path / "approvals.sqlite"

    async def run():
        backend = PresentationApprovalBackend(allowed_actors={"owner"}, store=ApprovalStore(path=path))
        request = _make_request()

        async def approve_later():
            await asyncio.sleep(0.05)
            both = await backend.handle_callback(
                request.approval_id, "allow", actor="owner",
                modified_args={"path": "/tmp/a"}, removed_args=["path"],
            )
            assert both is False  # a change and a removal of one argument: the approval stays open
            return await backend.handle_callback(
                request.approval_id, "allow", actor="owner",
                modified_args={"path": "/tmp/a"}, removed_args=["recursive"],
            )

        return await asyncio.gather(_request_with_timeout(backend, request, 2.0), approve_later())

    decision, handled = asyncio.run(run())
    assert handled is True
    assert decision.modified_args == {"path": "/tmp/a"}
    assert decision.removed_args == ["recursive"]
    (stored,) = sqlite3.connect(path).execute("SELECT decision FROM pending_approvals").fetchone()
    assert json.loads(stored)["removed_args"] == ["recursive"]


def test_unauthorized_actor_cannot_approve():
    async def run():
        backend = PresentationApprovalBackend(allowed_actors={"owner"})
        request = _make_request()

        async def attacker():
            await asyncio.sleep(0.01)
            return await backend.handle_callback(
                request.approval_id, "allow", actor="stranger"
            )

        async def ask():
            return await _request_with_timeout(backend, request, 0.2)

        decision, handled = await asyncio.gather(ask(), attacker())
        return decision, handled

    decision, handled = asyncio.run(run())
    # Stranger's tap rejected; request fails closed (times out).
    assert handled is False
    assert decision.approved is False


def test_callback_id_binds_decision_to_request():
    async def run():
        backend = PresentationApprovalBackend(allowed_actors={"owner"})
        request = _make_request(approval_id="unguessable-id")

        async def approve_later():
            await asyncio.sleep(0.01)
            # Wrong id must not resolve the real request.
            wrong = await backend.handle_callback(
                "some-other-id", "allow", actor="owner"
            )
            right = await backend.handle_callback(
                "unguessable-id", "allow", actor="owner"
            )
            return wrong, right

        async def ask():
            return await _request_with_timeout(backend, request, 1.0)

        decision, (wrong, right) = await asyncio.gather(ask(), approve_later())
        return decision, wrong, right

    decision, wrong, right = asyncio.run(run())
    assert wrong is False
    assert right is True
    assert decision.approved is True


def test_replay_callback_rejected_after_resolution():
    async def run():
        backend = PresentationApprovalBackend(allowed_actors={"owner"})
        request = _make_request(approval_id="replay-id")

        async def approve_then_replay():
            await asyncio.sleep(0.01)
            first = await backend.handle_callback(
                "replay-id", "allow", actor="owner"
            )
            # A second tap on the same id must be a no-op (single-use).
            replay = await backend.handle_callback(
                "replay-id", "deny", actor="owner"
            )
            return first, replay

        async def ask():
            return await _request_with_timeout(backend, request, 1.0)

        decision, (first, replay) = await asyncio.gather(ask(), approve_then_replay())
        return decision, first, replay

    decision, first, replay = asyncio.run(run())
    assert first is True
    assert replay is False
    assert decision.approved is True


def test_rehydrated_approval_preserves_actor_allowlist(tmp_path):
    """A pending approval restored after restart must keep its actor
    authorisation, so a stranger cannot resolve it post-restart.

    Simulates a crash while an approval was still pending: the durable row is
    persisted with a future expiry (no resolution recorded), then a fresh
    backend rehydrates from the same store, mirroring a process restart.
    """
    import time

    from praisonai_bot.bots import ApprovalStore

    store_path = tmp_path / "approvals.sqlite"

    async def create_pending():
        store = ApprovalStore(path=store_path)
        request = _make_request(approval_id="restart-id")
        # Persist a still-pending row directly (process "crashes" before any
        # decision is recorded), so list_pending() returns it after restart.
        await store.persist(
            request.approval_id, request, expires_at=time.time() + 300
        )

    asyncio.run(create_pending())

    async def after_restart():
        store = ApprovalStore(path=store_path)
        backend = PresentationApprovalBackend(store=store, allowed_actors={"owner"})
        rehydrated = await backend.rehydrate()
        stranger = await backend.handle_callback(
            "restart-id", "allow", actor="stranger"
        )
        owner = await backend.handle_callback(
            "restart-id", "allow", actor="owner"
        )
        return rehydrated, stranger, owner

    rehydrated, stranger, owner = asyncio.run(after_restart())
    assert rehydrated >= 1
    # Allowlist survived the restart: stranger rejected, owner accepted.
    assert stranger is False
    assert owner is True


async def _request_with_timeout(backend, request, timeout):
    backend._timeout = timeout
    return await backend.request_approval(request)


async def _ask_from_a_worker_thread(decision=None, timeout=5.0, actor="owner", bound=True):
    """Ask as a turn without streaming does, tap *decision* on the channel's loop."""
    loops, shown = [], asyncio.Event()

    async def send(target, presentation):
        loops.append(asyncio.get_running_loop())
        channel_loop.call_soon_threadsafe(shown.set)

    channel_loop = asyncio.get_running_loop()
    backend = PresentationApprovalBackend(
        allowed_actors={"owner"}, channel_send_func=send, target="1", timeout=timeout)
    if not bound:
        backend._loop = None  # the backend was made before any loop was running
    request = _make_request()
    turn = channel_loop.run_in_executor(None, backend.request_approval_sync, request)
    await asyncio.wait_for(shown.wait(), 5)
    handled = None
    if decision:
        handled = await backend.handle_callback(request.approval_id, decision, actor=actor)
    result = await asyncio.wait_for(turn, 5)
    late = await backend.handle_callback(request.approval_id, "allow", actor="owner")
    return result, handled, late, loops == [channel_loop]


def test_a_tap_reaches_a_turn_in_a_worker_thread():
    result, handled, late, own_loop = asyncio.run(_ask_from_a_worker_thread("allow"))
    assert (result.approved, handled, late) == (True, True, False)
    assert own_loop  # the bot's HTTP client can only be used there


def test_a_refusal_reaches_a_turn_in_a_worker_thread():
    result, handled, _, _ = asyncio.run(_ask_from_a_worker_thread("deny"))
    assert (result.approved, handled) == (False, True)


def test_a_tap_works_when_the_channel_loop_was_not_known():
    result, handled, _, _ = asyncio.run(_ask_from_a_worker_thread("allow", bound=False))
    assert (result.approved, handled) == (True, True)


def test_no_answer_in_a_worker_thread_is_a_refusal_and_a_late_tap_does_nothing():
    result, _, late, _ = asyncio.run(_ask_from_a_worker_thread(timeout=0.2))
    assert (result.approved, late) == (False, False)
    assert "timed out" in result.reason


def test_a_stranger_cannot_answer_a_turn_in_a_worker_thread():
    result, handled, _, _ = asyncio.run(
        _ask_from_a_worker_thread("allow", timeout=0.3, actor="stranger"))
    assert (result.approved, handled) == (False, False)


class _Channel:
    """Records the cards, edits and notes of a chat."""

    def __init__(self, handle="42", edit_error=None):
        self.handle, self.edit_error = handle, edit_error
        self.sent, self.edits = [], []
        self.shown = asyncio.Event()

    async def send(self, target, presentation):
        self.sent.append(presentation)
        self.shown.set()
        return self.handle

    async def edit(self, target, handle, text):
        self.edits.append((target, handle, text))
        if self.edit_error:
            raise self.edit_error

    def backend(self, timeout=30.0, **kwargs):
        return PresentationApprovalBackend(
            allowed_actors={"owner"}, channel_send_func=self.send,
            channel_edit_func=self.edit, target="7", timeout=timeout, **kwargs)

    @property
    def notes(self):
        return [_text(card) for card in self.sent[1:]]


def _text(presentation):
    return "\n".join(block.text for block in presentation.blocks if block.text)


async def _settled(backend):
    """Wait for the card updates that run in the background."""
    await asyncio.gather(*backend.handler._background)


def test_the_card_states_its_deadline():
    async def run():
        channel = _Channel()
        backend = channel.backend(timeout=300.0)
        asking = asyncio.ensure_future(backend.request_approval(_make_request()))
        await channel.shown.wait()
        await backend.handle_callback("abc123", "deny", actor="owner")
        await asking
        return channel

    assert "Expires in 5 min" in _text(asyncio.run(run()).sent[0])


def test_a_timeout_replaces_the_card_once():
    async def run():
        channel = _Channel()
        backend = channel.backend(timeout=0.05)
        decision = await backend.request_approval(_make_request())
        await _settled(backend)
        late = await backend.handle_callback("abc123", "allow", actor="owner")
        await _settled(backend)
        return channel, decision, late, backend.card_state("abc123", "owner")

    channel, decision, late, state = asyncio.run(run())
    assert (decision.approved, late, state) == (False, False, "settled")
    assert channel.edits == [("7", "42", "⏲️ Timed out after 0.05 s\nNot run: delete_file")]
    assert channel.notes == []


def test_a_stopped_turn_ends_the_wait_and_replaces_the_card(monkeypatch):
    from praisonai_bot.bots import _presentation_approval

    monkeypatch.setattr(_presentation_approval, "_LIVENESS_POLL_SECONDS", 0.01)

    async def run():
        channel, live = _Channel(), [True]
        backend = channel.backend()
        request = _make_request()
        request.liveness = lambda: live[0]
        asking = asyncio.ensure_future(backend.request_approval(request))
        await channel.shown.wait()
        live[0] = False
        # The turn is gone, so an answer in the last moment may not look accepted.
        tapped = await backend.handle_callback("abc123", "allow", actor="owner")
        decision = await asyncio.wait_for(asking, 5)
        await _settled(backend)
        return channel, tapped, decision

    channel, tapped, decision = asyncio.run(run())
    assert (tapped, decision.approved) == (False, False)
    assert "stopped" in decision.reason
    (_, _, text), = channel.edits
    assert "Cancelled" in text and "Not run: delete_file" in text


def test_a_broken_liveness_probe_does_not_end_the_wait():
    async def run():
        channel = _Channel()
        backend = channel.backend()
        request = _make_request()
        request.liveness = lambda: 1 / 0
        asking = asyncio.ensure_future(backend.request_approval(request))
        await channel.shown.wait()
        await backend.handle_callback("abc123", "allow", actor="owner")
        return await asyncio.wait_for(asking, 5)

    assert asyncio.run(run()).approved is True


def test_a_stop_reaches_a_turn_in_a_worker_thread(monkeypatch):
    from praisonai_bot.bots import _presentation_approval

    monkeypatch.setattr(_presentation_approval, "_LIVENESS_POLL_SECONDS", 0.01)

    async def run():
        channel, live = _Channel(), [True]
        backend = channel.backend()
        request = _make_request()
        request.liveness = lambda: live[0]
        turn = asyncio.get_running_loop().run_in_executor(
            None, backend.request_approval_sync, request)
        await asyncio.wait_for(channel.shown.wait(), 5)
        live[0] = False
        decision = await asyncio.wait_for(turn, 5)
        await _settled(backend)
        return channel, decision

    channel, decision = asyncio.run(run())
    assert decision.approved is False
    assert len(channel.edits) == 1


def test_a_card_that_was_being_sent_at_cancellation_is_replaced():
    async def run():
        channel, release = _Channel(), asyncio.Event()
        backend = channel.backend()

        async def slow_send(target, presentation):
            handle = await channel.send(target, presentation)
            await release.wait()
            return handle

        backend._channel_send_func = slow_send
        asking = asyncio.ensure_future(backend.request_approval(_make_request()))
        await channel.shown.wait()
        asking.cancel()
        await asyncio.gather(asking, return_exceptions=True)
        release.set()
        await _settled(backend)
        return channel

    channel = asyncio.run(run())
    assert [edit[1] for edit in channel.edits] == ["42"]
    assert channel.notes == []


def test_a_cancelled_caller_replaces_the_card_but_keeps_the_stored_row(tmp_path):
    """A shutdown cancels turns too, so the row stays open for a restart."""
    from praisonai_bot.bots import ApprovalStore

    async def run():
        channel, store = _Channel(), ApprovalStore(path=tmp_path / "approvals.sqlite")
        backend = channel.backend(store=store)
        asking = asyncio.ensure_future(backend.request_approval(_make_request()))
        await channel.shown.wait()
        await asyncio.sleep(0)
        asking.cancel()
        (outcome,) = await asyncio.gather(asking, return_exceptions=True)
        await _settled(backend)
        late = await backend.handle_callback("abc123", "allow", actor="owner")
        return channel, outcome, late, store.get("abc123")["status"]

    channel, outcome, late, status = asyncio.run(run())
    assert isinstance(outcome, asyncio.CancelledError)
    assert (late, status) == (False, "pending")
    assert len(channel.edits) == 1 and "Closed without an answer" in channel.edits[0][2]


def test_an_answered_card_is_left_to_the_channel():
    async def run():
        channel = _Channel()
        backend = channel.backend()
        asking = asyncio.ensure_future(backend.request_approval(_make_request()))
        await channel.shown.wait()
        await backend.handle_callback("abc123", "allow", actor="owner")
        decision = await asking
        await _settled(backend)
        return channel, decision

    channel, decision = asyncio.run(run())
    assert decision.approved is True
    assert (channel.edits, channel.notes) == ([], [])


def test_a_request_that_ends_while_a_tap_is_stored_stays_ended():
    """The store is slow: the timeout is first, so the tap must not look handled."""
    async def run():
        release = asyncio.Event()

        class SlowStore:
            async def persist(self, approval_id, request, *, expires_at):
                pass

            async def resolve(self, approval_id, decision):
                if decision.approved:
                    await release.wait()
                return True

        channel = _Channel()
        backend = channel.backend(timeout=0.05, store=SlowStore())
        asking = asyncio.ensure_future(backend.request_approval(_make_request()))
        await channel.shown.wait()
        tap = asyncio.ensure_future(backend.handle_callback("abc123", "allow", actor="owner"))
        decision = await asking
        release.set()
        return decision, await tap

    decision, handled = asyncio.run(run())
    assert (decision.approved, handled) == (False, False)


def test_a_note_follows_when_the_card_cannot_be_edited():
    async def run(channel):
        backend = channel.backend(timeout=0.02)
        decision = await backend.request_approval(_make_request())
        await _settled(backend)
        return channel, decision

    async def without_handle():
        return await run(_Channel(handle=None))

    async def failing():
        return await run(_Channel(edit_error=RuntimeError("message is too old")))

    for case, edits in ((without_handle, 0), (failing, 1)):
        channel, decision = asyncio.run(case())
        assert decision.approved is False
        assert len(channel.edits) == edits
        (note,) = channel.notes
        assert "Timed out" in note and "Not run: delete_file" in note
        assert not any(block.buttons for block in channel.sent[1].blocks)


def test_a_slow_edit_does_not_hold_up_the_decision():
    async def run():
        channel, release = _Channel(), asyncio.Event()
        backend = channel.backend(timeout=0.02)

        async def slow_edit(target, handle, text):
            await release.wait()

        backend._channel_edit_func = slow_edit
        decision = await asyncio.wait_for(backend.request_approval(_make_request()), 5)
        release.set()
        await _settled(backend)
        return decision

    assert "timed out" in asyncio.run(run()).reason
