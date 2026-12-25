"""T-08: silent 'except Exception: pass' blocks kept on purpose in files no
other guard covers. Each one is pinned here by (file, function, count) so a new
silent block in these files fails, and every kept block has a stated reason.
"""
from collections import Counter

from tests.source_scan import silent_handlers


KEPT = {
    # Stuck-event-loop watchdog. It must not use logging: a wedged thread can
    # hold the logging lock, so a log call would hang the watchdog instead of
    # dumping stacks and restarting the process.
    "gateway/liveness.py": {
        "_on_deadline": 2, "_on_wedge": 2, "_dump_stacks": 6, "disarm": 1,
        "cancel": 1, "confirm_loop_live": 1, "_on_expire": 2,
    },
    # atexit handler: logging may already be shut down.
    "utils/async_bridge.py": {"_close_thread_runner": 1},
    # litellm's completion_cost raises for every model it has no price for;
    # the fallback table is the normal path, so a log would fire on most calls.
    "utils/cost_utils.py": {"_estimate_cost": 1},
}


def test_only_the_kept_silent_handlers_exist():
    assert {
        rel: Counter(function for _, function, _ in silent_handlers(rel)) for rel in KEPT
    } == KEPT
