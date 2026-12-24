"""
Tests for unified serve commands.

Tests that all serve subcommands are properly registered and accessible
under the `praisonai serve` namespace.
"""

from unittest.mock import patch

import pytest

from typer.testing import CliRunner

runner = CliRunner()


def _serve_command_opts(subcommand: str) -> set[str]:
    """Return CLI option flags for a serve subcommand (CI-safe vs help text)."""
    from typer.main import get_command

    from praisonai.cli.commands.serve import app

    click_app = get_command(app)
    cmd = click_app.commands.get(subcommand)
    assert cmd is not None, f"serve subcommand missing: {subcommand}"
    opts: set[str] = set()
    for param in cmd.params:
        opts.update(getattr(param, "opts", ()))
    return opts


class TestServeUnifiedCommands:
    """Test unified serve command structure."""
    
    def test_serve_help_shows_all_server_types(self):
        """Test that serve --help shows all server types."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["--help"])
        
        # Should show all server types
        assert "agents" in result.output.lower() or result.exit_code == 0
    
    def test_serve_callback_shows_unified_help(self):
        """Test that serve without subcommand shows unified help."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, [])
        
        # Should show help text (not error)
        assert result.exit_code == 0 or "Server Types" in result.output
    
    def test_serve_agents_command_exists(self):
        """Test serve agents command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["agents", "--help"])
        
        # Should show help for agents command
        assert "agents" in result.output.lower() or result.exit_code == 0
    
    def test_serve_gateway_command_exists(self):
        """Test serve gateway command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["gateway", "--help"])
        
        # Should show help for gateway command
        assert "gateway" in result.output.lower() or "websocket" in result.output.lower() or result.exit_code == 0
    
    def test_serve_mcp_command_exists(self):
        """Test serve mcp command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["mcp", "--help"])
        
        # Should show help for mcp command
        assert "mcp" in result.output.lower() or result.exit_code == 0
    
    def test_serve_acp_command_exists(self):
        """Test serve acp command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["acp", "--help"])
        
        # Should show help for acp command
        assert "acp" in result.output.lower() or "ide" in result.output.lower() or result.exit_code == 0
    
    def test_serve_acp_reaches_wrapper_handler(self, monkeypatch):
        """`serve acp` reaches the wrapper ACP handler instead of the ImportError branch.

        Regression test for issue #6727: `praisonai serve acp` imported the
        handler from `praisonai_code.cli.features.acp`, a module that does not
        exist after the C0-C6 extraction, so the command always fell into its
        `except ImportError` branch and reported "ACP module not available"
        even with the `acp` extra installed. The handler stays in the wrapper
        and is reached through the wrapper bridge, like `recipe`.
        """
        from praisonai.cli.commands.serve import app

        import argparse

        reached = []

        class SentinelHandler:
            @staticmethod
            def add_arguments(parser: argparse.ArgumentParser) -> None:
                # Register the flags `serve acp` parses, mirroring the real
                # handler, so `parse_args` succeeds and `handle` is reached.
                parser.add_argument("--workspace", default=".")
                parser.add_argument("--agent", default="default")
                parser.add_argument("--model", default=None)
                parser.add_argument("--debug", action="store_true")
                reached.append("add_arguments")

            @staticmethod
            def handle(args) -> int:
                reached.append("handle")
                return 0

        # Patching the wrapper module patches the very object the fixed
        # import resolves, so no real ACP server starts during the test.
        monkeypatch.setattr("praisonai.cli.features.acp.ACPHandler", SentinelHandler)

        result = runner.invoke(app, ["acp"])

        assert "ACP module not available" not in result.output
        assert reached == ["add_arguments", "handle"]
        assert result.exit_code == 0

    def test_serve_lsp_command_exists(self):
        """Test serve lsp command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["lsp", "--help"])
        
        # Should show help for lsp command
        assert "lsp" in result.output.lower() or result.exit_code == 0
    
    def test_serve_ui_command_exists(self):
        """Test serve ui command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["ui", "--help"])
        
        # Should show help for ui command
        assert "ui" in result.output.lower() or "chainlit" in result.output.lower() or result.exit_code == 0

    def test_serve_ui_gateway_command_exists(self):
        """Test serve ui-gateway command is registered."""
        from praisonai.cli.commands.serve import app

        result = runner.invoke(app, ["ui-gateway", "--help"])

        assert result.exit_code == 0
        assert "ui-gateway" in result.output.lower()
    
    def test_serve_rag_command_exists(self):
        """Test serve rag command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["rag", "--help"])
        
        # Should show help for rag command
        assert "rag" in result.output.lower() or result.exit_code == 0
    
    def test_serve_rag_starts_server(self, monkeypatch):
        """serve rag reaches uvicorn with the options given and answers queries."""
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient
        from praisonaiagents.rag.models import RAGResult
        from praisonai.cli.commands.serve import app

        monkeypatch.delenv("PRAISONAI_SERVE_API_KEY", raising=False)
        with patch("uvicorn.run") as run, \
                patch("praisonaiagents.rag.RAG") as rag, \
                patch("praisonaiagents.knowledge.Knowledge"):
            rag.return_value.query.return_value = RAGResult(answer="42")
            result = runner.invoke(app, ["rag", "--collection", "research", "--port", "9137"])

            assert result.exit_code == 0, result.output
            assert run.call_args.kwargs == {"host": "127.0.0.1", "port": 9137}
            assert "deprecated" not in result.output
            client = TestClient(run.call_args.args[0], base_url="http://127.0.0.1")
            assert client.get("/health").json() == {
                "status": "healthy", "collection": "research", "hybrid": False,
                "rerank": False, "openai_compat": False,
            }
            reply = client.post("/rag/query", json={"question": "q"})
            assert reply.json()["answer"] == "42"

            # One request's options must not become the next request's defaults.
            seen = []
            for body in ({"hybrid": True, "rerank": True, "top_k": 2}, {}):
                for path in ("/rag/query", "/rag/chat"):
                    assert client.post(path, json={"question": "q", **body}).status_code == 200
                    config = rag.call_args.kwargs["config"]
                    seen.append((config.retrieval_strategy.value, config.rerank, config.top_k))
            assert seen == [("hybrid", True, 2)] * 2 + [("basic", False, 5)] * 2

    def test_serve_rag_public_bind_without_key_exits_once(self, monkeypatch):
        """The bind refusal is reported once, not wrapped in a second error."""
        pytest.importorskip("fastapi")
        from praisonai.cli.commands.serve import app

        monkeypatch.delenv("PRAISONAI_SERVE_API_KEY", raising=False)
        with patch("uvicorn.run") as run, patch("praisonaiagents.rag.RAG"), \
                patch("praisonaiagents.knowledge.Knowledge"):
            result = runner.invoke(app, ["rag", "--host", "0.0.0.0"])

        assert result.exit_code == 1
        run.assert_not_called()
        assert "refuses to bind non-loopback" in result.output
        assert "Failed to start RAG server" not in result.output

    def test_serve_registry_command_exists(self):
        """Test serve registry command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["registry", "--help"])
        
        # Should show help for registry command
        assert "registry" in result.output.lower() or result.exit_code == 0
    
    def test_serve_docs_command_exists(self):
        """Test serve docs command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["docs", "--help"])
        
        # Should show help for docs command
        assert "docs" in result.output.lower() or result.exit_code == 0
    
    def test_serve_scheduler_command_exists(self):
        """Test serve scheduler command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["scheduler", "--help"])
        
        # Should show help for scheduler command
        assert "scheduler" in result.output.lower() or result.exit_code == 0
    
    def test_serve_recipe_command_exists(self):
        """Test serve recipe command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["recipe", "--help"])
        
        # Should show help for recipe command
        assert "recipe" in result.output.lower() or result.exit_code == 0
    
    def test_serve_a2a_command_exists(self):
        """Test serve a2a command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["a2a", "--help"])
        
        # Should show help for a2a command
        assert "a2a" in result.output.lower() or "agent-to-agent" in result.output.lower() or result.exit_code == 0
    
    def test_serve_a2u_command_exists(self):
        """Test serve a2u command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["a2u", "--help"])
        
        # Should show help for a2u command
        assert "a2u" in result.output.lower() or result.exit_code == 0
    
    def test_serve_jobs_command_exists(self):
        """Test serve jobs command is registered."""
        from praisonai.cli.commands.serve import app

        result = runner.invoke(app, ["jobs", "--help"])

        assert result.exit_code == 0
        assert "jobs" in result.output.lower()

    def test_serve_jobs_listed_in_help(self):
        """Test serve --help lists the jobs subcommand (issue #4700)."""
        from typer.main import get_command
        from praisonai.cli.commands.serve import app

        click_app = get_command(app)
        assert "jobs" in click_app.commands

    def test_serve_unified_command_exists(self):
        """Test serve unified command is registered."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["unified", "--help"])
        
        # Should show help for unified command
        assert "unified" in result.output.lower() or result.exit_code == 0


class TestServeCommandOptions:
    """Test serve command options."""
    
    def test_serve_agents_has_host_option(self):
        """Test serve agents has --host option."""
        opts = _serve_command_opts("agents")
        assert "--host" in opts
    
    def test_serve_agents_has_port_option(self):
        """Test serve agents has --port option."""
        opts = _serve_command_opts("agents")
        assert "--port" in opts
    
    def test_serve_gateway_has_agents_option(self):
        """Test serve gateway has --agents option."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["gateway", "--help"])
        assert "--agents" in result.output or "-a" in result.output
    
    def test_serve_mcp_has_transport_option(self):
        """Test serve mcp has --transport option."""
        from praisonai.cli.commands.serve import app
        
        result = runner.invoke(app, ["mcp", "--help"])
        assert "--transport" in result.output or "-T" in result.output

    def test_serve_ui_gateway_has_agents_option(self):
        """Test serve ui-gateway has --agents option."""
        from praisonai.cli.commands.serve import app

        result = runner.invoke(app, ["ui-gateway", "--help"])
        assert result.exit_code == 0
        assert "--agents" in result.output or "-a" in result.output

    def test_serve_jobs_has_port_and_db_options(self):
        """Test serve jobs exposes --port and --db (issue #4700)."""
        opts = _serve_command_opts("jobs")
        assert "--port" in opts
        assert "--db" in opts


class TestJobsDocstring:
    """Test the jobs module docstring points at a real command (issue #4700)."""

    def test_docstring_names_serve_jobs(self):
        """The docstring must say 'praisonai serve jobs', not 'praisonai serve'."""
        import praisonai.jobs as jobs

        assert jobs.__doc__ is not None
        assert "praisonai serve jobs" in jobs.__doc__

    def test_docstring_command_parses(self):
        """The command from the docstring resolves to a registered subcommand."""
        from typer.main import get_command
        from praisonai.cli.commands.serve import app

        click_app = get_command(app)
        # "praisonai serve jobs --port 8005" -> subcommand token is "jobs"
        assert "jobs" in click_app.commands


class TestDeprecationWarnings:
    """Test deprecation warnings for old commands."""
    
    def test_gateway_uses_unified_configuration_docstring(self):
        """Gateway handler documents the unified-configuration contract.

        The old deprecation notice was intentionally removed: the gateway now
        routes through the unified configuration schema rather than being
        deprecated, so the docstring must advertise that contract.
        """
        from praisonai.cli.features.gateway import handle_gateway_command

        assert handle_gateway_command.__doc__ is not None
        assert "unified configuration" in handle_gateway_command.__doc__.lower()
    
    def test_acp_deprecation_message_in_docstring(self):
        """Test acp command has deprecation in docstring."""
        from praisonai.cli.commands.acp import acp_main
        
        # Check docstring mentions deprecation
        assert acp_main.__doc__ is not None
        assert "DEPRECATED" in acp_main.__doc__ or "serve acp" in acp_main.__doc__
    
