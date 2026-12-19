"""Regression tests for retaining session_id in schedule_add (issue #7689)."""

from praisonaiagents.scheduler import FileScheduleStore
from praisonaiagents.tools.schedule_tools import schedule_add, set_store


def test_schedule_add_retains_session_id_without_delivery_channel(tmp_path):
    store = FileScheduleStore(str(tmp_path))
    set_store(store)
    result = schedule_add(
        "silent",
        "in 20 minutes",
        "Recheck the decision",
        session_id="case-17",
        once=True,
    )
    assert "added" in result
    reloaded = FileScheduleStore(str(tmp_path)).list()
    assert len(reloaded) == 1
    assert reloaded[0].delivery is not None
    assert reloaded[0].delivery.session_id == "case-17"
    assert reloaded[0].delivery.channel == ""
    assert reloaded[0].delivery.channel_id == ""
