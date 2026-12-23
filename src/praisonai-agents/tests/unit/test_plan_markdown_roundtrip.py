"""Regression tests for Plan markdown round-trips and PlanStorage ordering (#7969)."""

from datetime import datetime

from praisonaiagents.planning import Plan, PlanStep
from praisonaiagents.planning.storage import PlanStorage


def test_from_markdown_keeps_timestamps():
    created = datetime(2026, 1, 1, 3, 4, 5)
    approved = datetime(2026, 1, 2, 6, 7, 8)
    plan = Plan(name="demo", created_at=created, approved_at=approved)

    loaded = Plan.from_markdown(plan.to_markdown())

    assert loaded.created_at == created
    assert loaded.approved_at == approved


def test_from_markdown_without_approval_keeps_none():
    plan = Plan(name="demo", created_at=datetime(2026, 1, 1))

    loaded = Plan.from_markdown(plan.to_markdown())

    assert loaded.approved_at is None


def test_from_markdown_keeps_every_step_status():
    statuses = ["pending", "in_progress", "completed", "skipped"]
    plan = Plan(
        name="demo",
        steps=[PlanStep(description=f"Step {s}", status=s) for s in statuses],
    )

    loaded = Plan.from_markdown(plan.to_markdown())

    assert [s.status for s in loaded.steps] == statuses
    assert [s.description for s in loaded.steps] == [f"Step {s}" for s in statuses]


def test_storage_orders_and_cleans_up_by_created_at(tmp_path):
    storage = PlanStorage(base_path=str(tmp_path))
    # "p9" is the oldest plan, "p0" the newest
    for n in range(10):
        storage.save_plan(
            Plan(name="demo", id=f"p{9 - n}", created_at=datetime(2026, 1, 1, n))
        )

    assert storage.load_plan("p9").created_at == datetime(2026, 1, 1, 0)
    assert storage.get_latest_plan().id == "p0"

    storage.cleanup_old_plans(keep_count=3)

    assert sorted(p["id"] for p in storage.list_plans()) == ["p0", "p1", "p2"]
