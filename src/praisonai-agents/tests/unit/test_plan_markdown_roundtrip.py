"""Regression tests for Plan markdown round-trips and PlanStorage ordering (#7969)."""

from datetime import datetime, timedelta, timezone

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


def test_from_markdown_preserves_yaml_date_only_values():
    loaded = Plan.from_markdown(
        "---\ncreated_at: 2026-01-01\napproved_at: 2026-01-03\n---\n"
    )

    assert loaded.created_at == datetime(2026, 1, 1)
    assert loaded.approved_at == datetime(2026, 1, 3)


def test_storage_sorts_mixed_timestamps_by_instant(tmp_path):
    storage = PlanStorage(base_path=str(tmp_path))
    utc = timezone.utc
    older_local = datetime.fromtimestamp(datetime(2026, 1, 1, 7, tzinfo=utc).timestamp())
    by_offset = datetime(2026, 1, 1, 15, tzinfo=timezone(timedelta(hours=7)))
    latest = datetime(2026, 1, 1, 9, tzinfo=utc)
    for plan_id, created_at in (
        ("offset", by_offset), ("legacy", older_local), ("latest", latest), ("oldest", datetime.min),
    ):
        storage.save_plan(Plan(name="demo", id=plan_id, created_at=created_at))

    plans = storage.list_plans()
    assert [plan["id"] for plan in plans] == ["latest", "offset", "legacy", "oldest"]
    assert plans[1]["created_at"] == by_offset.isoformat()

    storage.cleanup_old_plans(keep_count=2)
    assert [plan["id"] for plan in storage.list_plans()] == ["latest", "offset"]


def test_storage_round_trip_keeps_step_details(tmp_path):
    storage = PlanStorage(base_path=str(tmp_path))
    plan = Plan(
        name="Ship auth",
        description="Goals:\n\n1. Be secure\n2. Be fast",
        steps=[
            PlanStep(
                id="design", description="Design API", agent="Architect",
                tools=["read_file", "search"], status="completed",
            ),
            PlanStep(id="build", description="Build API", dependencies=["design"]),
            PlanStep(id="test", description="Test API", dependencies=["design", "build"]),
        ],
    )
    storage.save_plan(plan)

    loaded = storage.load_plan(plan.id)

    assert loaded.steps == plan.steps
    assert loaded.description == plan.description
    assert [s.id for s in loaded.get_next_steps()] == ["build"]
    assert loaded.to_markdown() == plan.to_markdown()


def test_storage_round_trip_keeps_multi_line_step_descriptions(tmp_path):
    storage = PlanStorage(base_path=str(tmp_path))
    plan = Plan(name="N", steps=[
        PlanStep(
            id="a", description="Do A\n1. sub detail\n\n  - Agent: nobody\n- ID: example\n## Steps\n2. more",
            agent="Dev",
        ),
        PlanStep(id="b", description="Do B", dependencies=["a"]),
    ])
    storage.save_plan(plan)

    loaded = storage.load_plan(plan.id)

    assert loaded.steps == plan.steps
    assert [s.id for s in loaded.get_next_steps()] == ["a"]


def test_from_markdown_without_step_ids_does_not_block_steps():
    # Files saved before step IDs were written name IDs no loaded step has.
    loaded = Plan.from_markdown(
        "# Demo\n\n## Steps\n\n"
        "1. ✅ First\n   - Agent: Developer\n\n"
        "2. ⬜ Second\n   - Depends on: 1a2b3c4d\n"
    )

    assert loaded.steps[0].agent == "Developer"
    assert [s.description for s in loaded.get_next_steps()] == ["Second"]


def test_from_markdown_without_steps_heading_still_reads_steps():
    loaded = Plan.from_markdown("# Demo\n\n1. First\n2. ✅ Second\n")

    assert [(s.description, s.status) for s in loaded.steps] == [
        ("First", "pending"), ("Second", "completed"),
    ]
