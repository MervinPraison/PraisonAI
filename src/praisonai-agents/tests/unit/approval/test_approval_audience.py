"""Lineage-derived approval audience and live custody re-check."""

from praisonaiagents.approval.audience import LineageAudienceAdapter
from praisonaiagents.approval.protocols import ApprovalAudienceProtocol


def _adapter(parents, owners):
    return LineageAudienceAdapter(
        parent_of=lambda sid: parents.get(sid),
        owners_of=lambda sid: owners.get(sid, []),
    )


def test_satisfies_protocol():
    assert isinstance(_adapter({}, {}), ApprovalAudienceProtocol)


def test_sub_agent_audience_is_originating_owner_first():
    # root (alice) -> team member -> handoff target (bob also watches the leaf)
    parents = {"leaf": "member", "member": "root"}
    owners = {"root": ["operator:alice"], "leaf": ["operator:bob"]}
    audience = _adapter(parents, owners).resolve_audience("leaf")
    assert audience.primary == "operator:alice"
    assert audience.reviewers == ["operator:alice", "operator:bob"]


def test_audience_is_bounded():
    owners = {"root": [f"operator:{i}" for i in range(20)]}
    audience = _adapter({}, owners).resolve_audience("root", max_reviewers=3)
    assert audience.reviewers == ["operator:0", "operator:1", "operator:2"]


def test_cycle_in_lineage_terminates():
    parents = {"a": "b", "b": "a"}
    owners = {"a": ["operator:alice"]}
    assert _adapter(parents, owners).resolve_audience("a").reviewers == ["operator:alice"]


def test_lineage_failure_falls_back_to_source_session():
    def parent_of(sid):
        raise RuntimeError("store down")

    adapter = LineageAudienceAdapter(
        parent_of=parent_of, owners_of=lambda sid: ["operator:alice"] if sid == "src" else [],
    )
    assert adapter.resolve_audience("src").reviewers == ["operator:alice"]


def test_owner_lookup_failure_skips_only_that_session():
    def owners_of(sid):
        if sid == "root":
            raise RuntimeError("boom")
        return ["operator:bob"]

    adapter = LineageAudienceAdapter(parent_of=lambda sid: "root" if sid == "leaf" else None, owners_of=owners_of)
    assert adapter.resolve_audience("leaf").reviewers == ["operator:bob"]


def test_custody_is_rechecked_live():
    owners = {"root": ["operator:alice"]}
    adapter = _adapter({"leaf": "root"}, owners)
    assert adapter.is_custody_current("leaf", "operator:alice") is True
    owners["root"] = ["operator:carol"]  # custody transferred after request was raised
    assert adapter.is_custody_current("leaf", "operator:alice") is False
    assert adapter.is_custody_current("leaf", "operator:carol") is True
    assert adapter.is_custody_current("leaf", "") is False
