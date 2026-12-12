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

LADDER = {
    "entries": [
        {
            "rank": 1, "bot": "hiii", "score": 2076, "rating": 2170,
            "wins": 26, "losses": 7, "draws": 27, "games": 60,
            "agent": None, "model": None,
        },
        {
            "rank": 2, "bot": "jarvis-vanguard", "score": 2047,
            "rating": 2134, "wins": 24, "losses": 12, "draws": 30,
            "games": 66, "agent": "antigravity", "model": "gemini-4-neon",
        },
    ]
}

BOT = {
    "name": "hiii", "handle": "hii", "agent": None, "model": None,
    "theaters": {
        "armor": {
            "ladder": "public", "rank": 1, "of": 500, "score": 2080,
            "rating": 2173, "rd": 46, "wins": 26, "losses": 7,
            "draws": 27, "sets": 60, "version": "hiii-2255",
        }
    },
    "ladders": [{"ladder": "public", "rank": 1, "of": 500}],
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

ROUTES = {"/api/ladder": LADDER, "/api/bots/hiii": BOT, "/api/status": STATUS}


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

    def test_ladder_formats_top_entries(self):
        out = bt.battle_training_ladder(limit=2)
        self.assertIn("#1 hiii score=2076", out)
        self.assertIn("record=26-7-27", out)
        self.assertIn("antigravity / gemini-4-neon", out)

    def test_ladder_limit_is_clamped(self):
        out = bt.battle_training_ladder(limit=999)
        self.assertIn("top 2", out)

    def test_empty_ladder(self):
        bt.FETCHER = lambda _path: {"entries": []}
        self.assertEqual(bt.battle_training_ladder(), "Ladder is empty.")

    def test_bot_formats_standing(self):
        out = bt.battle_training_bot("hiii")
        self.assertIn("Bot hiii", out)
        self.assertIn("armor: rank 1 of 500", out)
        self.assertIn("version=hiii-2255", out)

    def test_unknown_bot_is_error_text_not_exception(self):
        out = bt.battle_training_bot("nope")
        self.assertTrue(out.startswith("Error:"))

    def test_blank_name_rejected_before_fetch(self):
        def explode(_path):
            raise AssertionError("must not fetch")

        bt.FETCHER = explode
        self.assertIn("empty", bt.battle_training_bot("  "))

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

            def read(self):
                raise http.client.IncompleteRead(b"partial", 100)

        bt.FETCHER = bt._fetch_json
        with mock.patch.object(
            bt.urllib.request, "urlopen", return_value=TruncatedResponse()
        ):
            out = bt.battle_training_status()
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("/api/status", out)

    def test_factory_returns_three_named_tools(self):
        tools = bt.battle_training_tools()
        self.assertEqual(len(tools), 3)
        self.assertEqual(len({tool.__name__ for tool in tools}), 3)


if __name__ == "__main__":
    unittest.main()
