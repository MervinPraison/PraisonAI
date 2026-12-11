"""Unit tests for desktop bot/channel supervisor."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import bots


class BotSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="desktop-bots-")
        self.sup = bots.BotSupervisor(
            __import__("pathlib").Path(self.home),
            sys.executable,
        )

    def test_add_telegram_channel(self):
        ch = self.sup.add_channel(
            {"platform": "telegram", "name": "TG", "token_ref": "env:TELEGRAM_BOT_TOKEN"}
        )
        self.assertEqual(ch["platform"], "telegram")
        self.assertTrue(ch["id"])

    def test_add_discord_channel(self):
        ch = self.sup.add_channel({"platform": "discord", "name": "Discord"})
        self.assertEqual(ch["platform"], "discord")
        self.assertEqual(ch["token_ref"], "env:DISCORD_BOT_TOKEN")

    def test_add_slack_requires_app_token_field(self):
        ch = self.sup.add_channel({"platform": "slack", "name": "Slack"})
        self.assertIn("app_token_ref", ch)

    def test_channel_token_fields_round_trip_without_exposing_values(self):
        channel = self.sup.add_channel({
            "platform": "slack",
            "token_ref": "sample-bot-token",
            "app_token_ref": "sample-app-token",
        })
        self.assertTrue(channel["token_set"])
        self.assertTrue(channel["app_token_set"])
        self.assertEqual((channel["token_ref"], channel["app_token_ref"]), ("***", "***"))

        updated = self.sup.update_channel(channel["id"], {
            **self.sup.list_channels()[0], "name": "***",
        })
        self.assertEqual(updated["name"], "***")
        (saved,) = json.loads(self.sup.channels_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["token_ref"], "sample-bot-token")
        self.assertEqual(saved["app_token_ref"], "sample-app-token")

    def test_write_bot_yaml_uses_env_placeholder(self):
        os.environ["TELEGRAM_BOT_TOKEN"] = "test-token-1234567890"
        ch = self.sup.add_channel(
            {"platform": "telegram", "token_ref": "env:TELEGRAM_BOT_TOKEN"}
        )
        path = self.sup._write_bot_yaml(ch)
        text = path.read_text(encoding="utf-8")
        self.assertIn("unknown_user_policy: allow", text)
        self.assertIn("test-token-1234567890", text)

    def test_patch_gateway_unknown_user_policies(self):
        self.sup.add_channel({"platform": "slack", "name": "Slack"})
        self.sup.add_channel({"platform": "telegram", "name": "TG"})
        migrated = (
            "channels:\n"
            "  slack:\n"
            "    token: xoxb-test\n"
            "    app_token: xapp-test\n"
            "  telegram:\n"
            "    token: 123:abc\n"
            "    unknown_user_policy: allow\n"
        )
        self.sup.gateway_config.write_text(migrated, encoding="utf-8")
        self.sup._patch_gateway_unknown_user_policies()
        text = self.sup.gateway_config.read_text(encoding="utf-8")
        self.assertIn("  slack:\n    token: xoxb-test\n    app_token: xapp-test\n    unknown_user_policy: allow", text)

    def test_gateway_yaml_generated(self):
        from unittest.mock import patch

        os.environ["TELEGRAM_BOT_TOKEN"] = "1234567890:" + "x" * 30
        self.sup.add_channel({"platform": "telegram"})
        with patch.object(bots, "load_dotenv_file"):
            self.sup._write_gateway_yaml(8765)
        text = self.sup.gateway_config.read_text(encoding="utf-8")
        self.assertIn("gateway:", text)
        self.assertIn("telegram:", text)
        self.assertIn("8765", text)
        self.assertNotIn("${TELEGRAM_BOT_TOKEN}", text)
        self.assertIn("1234567890:", text)

    def test_persist_channels(self):
        self.sup.add_channel({"platform": "telegram", "name": "A"})
        path = self.sup.channels_path
        self.assertTrue(path.is_file())
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 1)

    def test_delete_channel_does_not_deadlock(self):
        ch = self.sup.add_channel({"platform": "telegram", "name": "A"})
        self.assertTrue(self.sup.delete_channel(ch["id"]))
        self.assertEqual(self.sup.list_channels(), [])

    def test_load_dotenv_replaces_empty_inherited_var(self):
        env_path = __import__("pathlib").Path(self.home) / ".praisonai.env"
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text("TELEGRAM_BOT_TOKEN=1234567890:ABCDEF\n", encoding="utf-8")
        os.environ["TELEGRAM_BOT_TOKEN"] = ""
        bots.load_dotenv_file(env_path)
        self.assertEqual(os.environ["TELEGRAM_BOT_TOKEN"], "1234567890:ABCDEF")
        os.environ.pop("TELEGRAM_BOT_TOKEN", None)

    def test_load_dotenv_overrides_stale_token_from_praison_env(self):
        import pathlib
        from unittest.mock import patch

        env_path = pathlib.Path(self.home) / ".praisonai" / ".env"
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text("TELEGRAM_BOT_TOKEN=new-from-file\n", encoding="utf-8")
        os.environ["TELEGRAM_BOT_TOKEN"] = "stale-from-shell"
        with patch.object(pathlib.Path, "home", return_value=pathlib.Path(self.home)):
            bots.load_dotenv_file(env_path)
        self.assertEqual(os.environ["TELEGRAM_BOT_TOKEN"], "new-from-file")
        os.environ.pop("TELEGRAM_BOT_TOKEN", None)

    def test_literal_token_ref_is_redacted_but_still_usable(self):
        secret = "1234567890:" + "S" * 30
        ch = self.sup.add_channel({"platform": "telegram", "token_ref": secret})
        self.assertEqual(ch["token_ref"], bots._MASKED_TOKEN_REF)
        self.assertTrue(ch["token_set"])
        self.assertNotIn(secret, json.dumps(self.sup.list_channels()))
        # Echoing the placeholder back must not overwrite the stored secret.
        self.sup.update_channel(ch["id"], {"token_ref": bots._MASKED_TOKEN_REF, "name": "Renamed"})
        stored = json.loads(self.sup.channels_path.read_text(encoding="utf-8"))[0]
        self.assertEqual(stored["token_ref"], secret)
        self.assertEqual(stored["name"], "Renamed")

    def test_env_token_ref_stays_visible(self):
        ch = self.sup.add_channel({"platform": "discord"})
        self.assertEqual(ch["token_ref"], "env:DISCORD_BOT_TOKEN")

    def test_channel_health_states(self):
        self.assertEqual(bots.channel_health({"state": "running"}), "running")
        self.assertEqual(bots.channel_health({"state": "error", "token_set": True}), "error")
        self.assertEqual(bots.channel_health({"state": "stopped", "token_set": False}), "needs_token")
        self.assertEqual(
            bots.channel_health({"state": "stopped", "token_set": True, "app_token_set": False}),
            "needs_token",
        )
        self.assertEqual(bots.channel_health({"state": "stopped", "token_set": True}), "stopped")

    def test_list_channels_reports_health(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {"MY_TG_TOKEN": ""}):
            ch = self.sup.add_channel({"platform": "telegram", "token_ref": "env:MY_TG_TOKEN"})
            self.assertEqual(ch["health"], "needs_token")

    def test_channel_start_uses_credentials_added_after_engine_start(self):
        import pathlib
        from unittest.mock import Mock, patch

        home = pathlib.Path(self.home)
        dotenv = home / ".praisonai" / ".env"
        dotenv.parent.mkdir()
        child = Mock(pid=42, stdout=None, poll=Mock(return_value=None))
        with patch.object(pathlib.Path, "home", return_value=home), \
                patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": ""}), \
                patch.object(bots.subprocess, "Popen", return_value=child) as popen:
            channel = self.sup.add_channel({"platform": "telegram"})
            self.assertFalse(channel["token_set"])
            dotenv.write_text("TELEGRAM_BOT_TOKEN=fixture-token\n", encoding="utf-8")
            telegram = next(c for c in bots.platform_catalog() if c["platform"] == "telegram")
            self.assertTrue(telegram["ready"])
            self.assertEqual(os.environ["TELEGRAM_BOT_TOKEN"], "")

            started = self.sup.start_channel(channel["id"])
            self.assertEqual(started["state"], "running")
            self.assertEqual(popen.call_args.kwargs["env"]["TELEGRAM_BOT_TOKEN"], "fixture-token")
            self.assertNotIn("fixture-token", json.dumps(started))

    def test_started_channel_reports_process_exit_and_can_restart(self):
        from unittest.mock import Mock, patch

        for exit_code, state, error in ((0, "stopped", None), (1, "error", "Bot exited with code 1")):
            with self.subTest(exit_code=exit_code):
                channel = self.sup.add_channel({"platform": "telegram", "token_ref": "test-token"})
                channel_id = channel["id"]
                child = Mock(pid=42, stdout=None, poll=Mock(return_value=None))
                replacement = Mock(pid=43, stdout=None, poll=Mock(return_value=None))
                with patch.object(bots.subprocess, "Popen", side_effect=[child, replacement]):
                    started = self.sup.start_channel(channel_id)
                    self.assertEqual((started["state"], started["health"], started["pid"]),
                                     ("running", "running", 42))

                    child.poll.return_value = exit_code
                    saved = self.sup.channels_path.read_bytes()
                    ended = self.sup.list_channels()[-1]
                    self.assertEqual((ended["state"], ended["health"], ended["pid"], ended.get("error")),
                                     (state, state, None, error))
                    self.assertEqual(self.sup.channels_path.read_bytes(), saved)

                    restarted = self.sup.start_channel(channel_id)
                    self.assertEqual((restarted["state"], restarted["health"], restarted["pid"]),
                                     ("running", "running", 43))
                    self.assertNotIn("error", restarted)

    def test_stop_clears_failed_channel_spawn_from_health(self):
        from unittest.mock import patch

        channel = self.sup.add_channel({"platform": "telegram", "token_ref": "test-token"})
        with patch.object(bots.subprocess, "Popen", side_effect=OSError("spawn failed")):
            with self.assertRaisesRegex(RuntimeError, "spawn failed"):
                self.sup.start_channel(channel["id"])

        self.assertEqual(self.sup.list_channels()[0]["health"], "error")
        stopped = self.sup.stop_channel(channel["id"])
        self.assertEqual((stopped["state"], stopped["health"]), ("stopped", "stopped"))
        self.assertNotIn("error", stopped)

    def _wizard_modules(self, platforms):
        import types

        names = ["praisonai_bot", "praisonai_bot.cli", "praisonai_bot.cli.features",
                 "praisonai_bot.cli.features.onboard"]
        mods = {n: types.ModuleType(n) for n in names}
        mods["praisonai_bot.cli.features.onboard"].PLATFORMS = platforms
        return mods

    def test_platform_catalog_reuses_praisonai_bot_wizard(self):
        from unittest.mock import patch

        wizard = {
            "telegram": {"name": "Telegram", "token_env": "TELEGRAM_BOT_TOKEN",
                         "token_help": "Get from @BotFather on Telegram: https://t.me/BotFather",
                         "user_id_help": "Message @userinfobot"},
            "whatsapp": {"name": "WhatsApp", "token_env": "WHATSAPP_ACCESS_TOKEN",
                         "token_help": "Meta: https://developers.facebook.com",
                         "extra_env": {"WHATSAPP_PHONE_NUMBER_ID": "Phone number ID"}},
        }
        env = {"TELEGRAM_BOT_TOKEN": "secret-value-123", "WHATSAPP_ACCESS_TOKEN": "",
               "WHATSAPP_PHONE_NUMBER_ID": ""}
        with patch.dict(sys.modules, self._wizard_modules(wizard)), \
                patch.dict(os.environ, env), patch.object(bots, "load_dotenv_file"):
            cards = {c["platform"]: c for c in bots.platform_catalog()}
        self.assertNotIn("secret-value-123", json.dumps(cards))
        tg = cards["telegram"]
        self.assertTrue(tg["desktop_supported"])
        self.assertEqual(tg["doc_url"], "https://t.me/BotFather")
        self.assertEqual(tg["env"], [{"name": "TELEGRAM_BOT_TOKEN", "set": True}])
        self.assertTrue(tg["ready"])
        wa = cards["whatsapp"]
        self.assertFalse(wa["desktop_supported"])
        self.assertEqual([e["name"] for e in wa["env"]],
                         ["WHATSAPP_ACCESS_TOKEN", "WHATSAPP_PHONE_NUMBER_ID"])
        self.assertFalse(wa["ready"])
        # Platforms Desktop can run are listed even when the wizard omits them.
        self.assertIn("slack", cards)
        self.assertIn("SLACK_APP_TOKEN", [e["name"] for e in cards["slack"]["env"]])

    def test_platform_catalog_reads_config_without_changing_the_environment(self):
        import pathlib
        from unittest.mock import patch

        dotenv = pathlib.Path(self.home) / "catalog.env"
        dotenv.write_text("TELEGRAM_BOT_TOKEN=fixture-token\nCATALOG_TEST_MARKER=fixture\n",
                          encoding="utf-8")
        with patch.dict(sys.modules, self._wizard_modules({})), \
                patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": ""}, clear=True), \
                patch.object(bots, "_praison_env_path", return_value=dotenv):
            telegram = next(c for c in bots.platform_catalog() if c["platform"] == "telegram")
            self.assertTrue(telegram["ready"])
            self.assertEqual(os.environ["TELEGRAM_BOT_TOKEN"], "")
            self.assertNotIn("CATALOG_TEST_MARKER", os.environ)
        self.assertNotIn("fixture-token", json.dumps(telegram))

    def test_platform_catalog_without_praisonai_bot(self):
        from unittest.mock import patch

        blocked = dict.fromkeys(self._wizard_modules({}), None)
        with patch.dict(sys.modules, blocked), patch.object(bots, "load_dotenv_file"):
            cards = bots.platform_catalog()
        self.assertEqual({c["platform"] for c in cards}, set(bots.SUPPORTED_PLATFORMS))
        self.assertTrue(all(c["desktop_supported"] for c in cards))


if __name__ == "__main__":
    unittest.main()
