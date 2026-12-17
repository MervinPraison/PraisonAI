import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battle_training_health import bot_context, preflight_controller, replay_health  # noqa: E402

GOOD = "const controller={draft(h){return[]},hello(h){},tick(o){return[]}};"


class PreflightTest(unittest.TestCase):
    def test_good_controller_passes(self):
        self.assertTrue(preflight_controller(GOOD)["ok"])

    def test_missing_hook_and_forbidden_token(self):
        r = preflight_controller("const controller={tick(o){fetch('/x')}};")
        self.assertFalse(r["ok"])
        self.assertTrue(any("draft" in i for i in r["issues"]))
        self.assertTrue(any("fetch" in i for i in r["issues"]))


class ReplayHealthTest(unittest.TestCase):
    def test_summary(self):
        recs = [{"result": "win", "refused": 0, "blocked_share": 0.1},
                {"result": "loss", "refused": 0, "blocked_share": 0.2},
                {"result": "draw", "refused": 0, "blocked_share": 0.0}]
        r = replay_health(recs)
        self.assertEqual((r["games"], r["wins"]), (3, 1))
        self.assertTrue(r["healthy"])

    def test_empty(self):
        self.assertIsNone(replay_health([])["win_rate"])


class BotContextTest(unittest.TestCase):
    def test_rejects_bad_name(self):
        with self.assertRaises(ValueError):
            bot_context("../etc/passwd")

    def test_parses_active_version(self):
        import battle_training_health as m
        payload = {"name": "demo", "theater": "armor", "versions": [
            {"label": "v1", "active": False, "rating": 900},
            {"label": "v2", "active": True, "rating": 1000, "score": 900,
             "rd": 50, "games": 10, "wins": 6, "losses": 3, "draws": 1,
             "health": {"timeouts": 0, "exceptions": 0, "idle_ticks": 2}}]}
        orig, m._get_json = m._get_json, lambda path: payload
        try:
            r = bot_context("demo")
        finally:
            m._get_json = orig
        self.assertEqual((r["active_label"], r["rating"], r["wins"]), ("v2", 1000, 6))


class PreflightEdgeTest(unittest.TestCase):
    def test_oversize_and_random_flagged(self):
        r = preflight_controller(GOOD + "Math.random();" + "x" * (256 * 1024))
        self.assertFalse(r["ok"])
        self.assertTrue(any("exceeds" in i for i in r["issues"]))
        self.assertTrue(any("Math.random" in i for i in r["issues"]))


if __name__ == "__main__":
    unittest.main()
