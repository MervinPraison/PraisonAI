"""Offline regression coverage for the battle.training public MCP example."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from praisonaiagents import MCP
from praisonaiagents import paths as agent_paths
from praisonaiagents.config import loader as config_loader

PATH = Path(__file__).resolve().with_name("battle-training-public.py")
SPEC = importlib.util.spec_from_file_location("battle_training_public", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def make_tool(name, calls):
    async def tool(**kwargs):
        calls.append((name, kwargs))
        return f"public {name} result"

    tool.__name__ = name
    tool.name = name  # MCP dispatch checks the original wrapper's .name.
    return tool


class FakeHTTPStreamMCPClient:
    def __init__(self, url, debug=False, timeout=60, options=None):
        self.url = url
        self.options = options
        self.calls = []
        self.closed = False
        self.closed_from_running_loop = None
        self.tools = [
            make_tool(name, self.calls)
            for name in (*MODULE.PUBLIC_READ_TOOLS, "create_account", "create_bot", "upload_version")
        ]

    def close(self):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.closed_from_running_loop = False
        else:
            self.closed_from_running_loop = True
        self.closed = True


class BattleTrainingPublicTests(unittest.TestCase):
    def setUp(self):
        isolation = contextlib.ExitStack()
        self.addCleanup(isolation.close)
        root = Path(isolation.enter_context(tempfile.TemporaryDirectory()))
        home = root / "home"
        workspace = root / "workspace"
        home.mkdir()
        workspace.mkdir()
        isolation.enter_context(patch.dict(os.environ, {
            "HOME": str(home), "USERPROFILE": str(home),
            "PRAISONAI_HOME": str(home / ".praisonai"),
        }))
        isolation.callback(os.chdir, Path.cwd())
        os.chdir(workspace)
        # Restore the exact prior cache state when the test ends.
        isolation.enter_context(patch.multiple(
            config_loader, _config_cache=None, _config_loaded=False,
            _defaults_has_values=None,
        ))
        isolation.enter_context(patch.multiple(
            agent_paths, _data_dir_cache=None, _single_root_cache=None,
        ))
        # The loader also searches ancestors of cwd, which may include
        # developer configuration even when cwd is a temporary directory.
        isolation.enter_context(patch.object(config_loader, "_discover_config_files", return_value=[]))
        self.patch_client = patch(
            "praisonaiagents.mcp.mcp_http_stream.HTTPStreamMCPClient",
            FakeHTTPStreamMCPClient,
        )
        self.patch_client.start()
        self.addCleanup(self.patch_client.stop)
        self.client = MODULE.build_public_client()
        self.addCleanup(self.client.shutdown)

    def test_exact_allowlist_rejects_remote_write_operations(self):
        self.assertEqual(
            {tool.__name__ for tool in self.client.get_tools()},
            set(MODULE.PUBLIC_READ_TOOLS),
        )
        for name in ("create_account", "create_bot", "upload_version", "scrimmage"):
            self.assertFalse(self.client._tool_permitted(name))
        self.assertTrue(self.client._tool_permitted("get_ladder"))

    def test_fixed_anonymous_endpoint_bounded_response_and_timeout(self):
        transport = self.client.http_stream_client
        self.assertEqual(transport.url, "https://api.battle.training/mcp")
        self.assertEqual(self.client.timeout, 20)
        self.assertEqual(transport.options["max_response_bytes"], 512 * 1024)
        self.assertIs(transport.options["oauth"], False)
        self.assertNotIn("headers", transport.options)

    def test_real_agent_dispatches_only_public_reads_without_llm(self):
        async def run():
            agent = MODULE.build_agent(self.client)
            self.assertEqual(len(self.client.get_tools()), 5)
            for name in MODULE.PUBLIC_READ_TOOLS:
                result = await agent.execute_tool_async(name, {})
                self.assertIn(name, str(result))

        asyncio.run(run())
        self.assertEqual(
            [name for name, _ in self.client.http_stream_client.calls],
            list(MODULE.PUBLIC_READ_TOOLS),
        )
        self.assertTrue(all(not kwargs for _, kwargs in self.client.http_stream_client.calls))

    def test_main_does_not_run_a_model_or_network_without_live_flag(self):
        stdout = io.StringIO()
        with patch.object(sys, "argv", [str(PATH)]):
            with patch("praisonaiagents.MCP", side_effect=AssertionError("Unexpected network client")):
                with contextlib.redirect_stdout(stdout):
                    runpy.run_path(str(PATH), run_name="__main__")
        self.assertIn("--live-smoke", stdout.getvalue())

    def test_result_validation_rejects_transport_errors_and_malformed_payloads(self):
        for result in (None, "", "not JSON", "null", {}, [], {"error": "timeout"},
                       '{"isError": true}', '{"mcp_error": true}'):
            with self.subTest(result=result), self.assertRaises(RuntimeError):
                MODULE.validate_result(result)
        for result in ('{"entries": []}', '[{"name": "public"}]', {"id": "m_public"}):
            MODULE.validate_result(result)

    def test_smoke_optional_reads_and_shutdown_on_failure(self):
        from unittest.mock import AsyncMock, Mock
        agent = Mock()
        agent.execute_tool_async = AsyncMock(return_value='{"result": true}')
        with patch.object(MODULE, "build_public_client", return_value=self.client), \
             patch.object(MODULE, "build_agent", return_value=agent), \
             contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(MODULE.live_smoke(True, "m_public"))
        self.assertEqual(agent.execute_tool_async.await_count, 5)
        agent.execute_tool_async.assert_any_await("get_ladder", {})
        agent.execute_tool_async.assert_any_await("get_match", {"id": "m_public"})
        self.assertTrue(self.client.http_stream_client.closed)
        self.assertIs(self.client.http_stream_client.closed_from_running_loop, False)
        agent.execute_tool_async = AsyncMock(return_value={"error": "timeout"})
        self.client.http_stream_client.closed = False
        self.client.http_stream_client.closed_from_running_loop = None
        with patch.object(MODULE, "build_public_client", return_value=self.client), \
             patch.object(MODULE, "build_agent", return_value=agent), self.assertRaises(RuntimeError):
            asyncio.run(MODULE.live_smoke())
        self.assertTrue(self.client.http_stream_client.closed)
        self.assertIs(self.client.http_stream_client.closed_from_running_loop, False)


class ConfigurationIsolationTests(unittest.TestCase):
    def test_cached_user_defaults_do_not_escape_offline_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            checkout = root / "checkout"
            home.mkdir()
            checkout.mkdir()
            (home / "config.toml").write_text(
                '[defaults.memory]\nenabled = true\nbackend = "file"\n',
                encoding="utf-8",
            )
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {"PRAISONAI_HOME": str(home)}))
                stack.callback(os.chdir, Path.cwd())
                os.chdir(checkout)
                stack.enter_context(patch.multiple(
                    config_loader, _config_cache=None, _config_loaded=False,
                    _defaults_has_values=None,
                ))
                # Seed the caller cache from only the synthetic user config.
                # TMPDIR itself can be inside a configured developer workspace.
                stack.enter_context(patch.object(
                    config_loader, "_discover_config_files", return_value=[home / "config.toml"],
                ))
                prior_config = config_loader.get_config()
                self.assertTrue(prior_config.defaults.memory["enabled"])
                before = set(root.rglob("*"))
                case = BattleTrainingPublicTests("test_real_agent_dispatches_only_public_reads_without_llm")
                result = unittest.TestResult()
                case.run(result)
                self.assertTrue(result.wasSuccessful(), result.errors + result.failures)
                self.assertIs(config_loader.get_config(), prior_config)
                self.assertEqual(Path.cwd(), checkout.resolve())
                self.assertEqual(os.environ["PRAISONAI_HOME"], str(home))
                self.assertEqual(set(root.rglob("*")), before)


if __name__ == "__main__":
    unittest.main()
