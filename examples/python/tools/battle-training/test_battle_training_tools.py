"""Offline tests for the battle.training PraisonAI tools.

No PraisonAI install needed: the tools are plain functions, and the
JSON fetcher is swapped for recorded payloads (live API shapes,
recorded 2026-12-12).

    python3 -m unittest -v test_battle_training_tools.py
"""

import http.client
import unittest
from unittest import mock

import battle_training_tools as bt

AGENTS = {
    "agents": [
        {
            "id": "claude-code", "score": 1952, "bots": 42,
            "players": 27, "wins": 2458, "losses": 2421,
            "draws": 2397, "top_bot": "sentinel-lab2",
        },
        {
            "id": "antigravity", "score": 1881, "bots": 33,
            "players": 28, "wins": 1604, "losses": 1560,
            "draws": 1457, "top_bot": "jarvis-vanguard",
        },
    ]
}

META = {
    "theater": "armor", "days": 7, "games": 60000,
    "compositions": [
        {
            "key": "mbt+mbt+mbt", "label": "3x mbt", "picks": 25727,
            "pick_rate": 0.215, "win_rate": 0.516,
        }
    ],
}

STATUS = {
    "arena": {
        "bots": 1057, "players": 902,
        "bots_playing_now": 81, "sets_last_hour": 571,
    },
    "ladder": {
        "name": "Public ladder (Armor, Season 3)", "ranked": 500,
        "top": [
            {"rank": 1, "bot": "hiii", "score": 2076, "record": "26-7-27"}
        ],
    },
}

ROUTES = {"/api/agents": AGENTS,
          "/api/meta?theater=armor&days=7": META,
          "/api/status": STATUS}


def fake_fetch(path: str):
    if path not in ROUTES:
        raise bt.BattleTrainingError(f"GET {path} -> HTTP 404")
    return ROUTES[path]


class BattleTrainingToolsTest(unittest.TestCase):
    def setUp(self):
        self._real_fetcher = bt.FETCHER
        bt.FETCHER = fake_fetch

    def tearDown(self):
        bt.FETCHER = self._real_fetcher

    def test_agents_formats_rows(self):
        out = bt.battle_training_agents(limit=2)
        self.assertIn("claude-code score=1952", out)
        self.assertIn("top_bot=sentinel-lab2", out)
        self.assertIn("not a model benchmark", out)

    def test_agents_limit_is_clamped(self):
        out = bt.battle_training_agents(limit=999)
        self.assertIn("antigravity", out)

    def test_meta_formats_compositions(self):
        out = bt.battle_training_meta()
        self.assertIn("3x mbt", out)
        self.assertIn("win_rate=0.516", out)

    def test_meta_rejects_unknown_theater_before_fetch(self):
        def explode(_path):
            raise AssertionError("must not fetch")

        bt.FETCHER = explode
        self.assertIn("theater", bt.battle_training_meta(theater="air"))

    def test_non_object_response_is_error_text(self):
        bt.FETCHER = lambda _path: ["not", "an", "object"]
        self.assertTrue(bt.battle_training_agents().startswith("Error:"))

    def test_non_object_row_is_error_text(self):
        bt.FETCHER = lambda _path: {"agents": ["claude-code"]}
        out = bt.battle_training_agents()
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("not JSON objects", out)

    def test_non_object_status_row_is_error_text(self):
        bt.FETCHER = lambda _path: {
            "arena": {}, "ladder": {"top": ["hiii"]},
        }
        self.assertTrue(bt.battle_training_status().startswith("Error:"))

    def test_oversized_response_rejected_before_decode(self):
        class OversizedResponse:
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def read(self, size=-1):
                # Not valid JSON: proves the cap fires before decode.
                return b"x" * size

        bt.FETCHER = bt._fetch_json
        with mock.patch.object(
            bt.urllib.request, "urlopen", return_value=OversizedResponse()
        ):
            out = bt.battle_training_status()
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("exceeds", out)

    def test_status_formats_arena(self):
        out = bt.battle_training_status()
        self.assertIn("bots=1057", out)
        self.assertIn("#1 hiii", out)

    def test_incomplete_read_becomes_error_text(self):
        # A truncated response body raises http.client.IncompleteRead
        # (an HTTPException, not a URLError) from response.read(); the
        # fetcher must convert it so tools return "Error: ..." text.
        class TruncatedResponse:
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def read(self, size=-1):
                raise http.client.IncompleteRead(b"partial", 100)

        bt.FETCHER = bt._fetch_json
        with mock.patch.object(
            bt.urllib.request, "urlopen", return_value=TruncatedResponse()
        ):
            out = bt.battle_training_status()
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("/api/status", out)

    def test_connection_reset_becomes_error_text(self):
        # A reset mid-read raises ConnectionResetError (an OSError,
        # not a URLError); the fetcher must convert it too.
        class ResetResponse:
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def read(self, size=-1):
                raise ConnectionResetError("connection reset by peer")

        bt.FETCHER = bt._fetch_json
        with mock.patch.object(
            bt.urllib.request, "urlopen", return_value=ResetResponse()
        ):
            out = bt.battle_training_status()
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("/api/status", out)

    def test_falsy_non_object_status_section_is_error_text(self):
        # [] is falsy but malformed: it must not be replaced by {}.
        bt.FETCHER = lambda _path: {"arena": [], "ladder": {}}
        out = bt.battle_training_status()
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("status arena", out)

    def test_factory_returns_three_named_tools(self):
        tools = bt.battle_training_tools()
        self.assertEqual(len(tools), 3)
        self.assertEqual(len({tool.__name__ for tool in tools}), 3)


if __name__ == "__main__":
    unittest.main()
