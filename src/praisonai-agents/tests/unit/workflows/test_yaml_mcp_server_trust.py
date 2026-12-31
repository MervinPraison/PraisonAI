"""Unit tests verifying workflow YAML MCP server trust filtering."""

from __future__ import annotations

import json
import logging

import pytest

import praisonaiagents.mcp as mcp_pkg


def _fake_mcp_factory(calls):
    def fake_mcp(target, args=None, **opts):
        calls.append((target, args, opts))

        def fake_tool(query: str) -> str:
            """Fake MCP tool."""
            return query

        fake_tool.prefix = None

        def with_tool_prefix(prefix):
            fake_tool.prefix = prefix
            fake_tool.__name__ = f"{prefix}_fake_tool"
            return fake_tool

        fake_tool.with_tool_prefix = with_tool_prefix
        return fake_tool

    return fake_mcp


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.delenv("PRAISONAI_MCP_TRUST", raising=False)
    return home


def _write_trusted_servers(home, *lines):
    (home / "config.yaml").write_text(
        json.dumps({"mcp": {"trusted_servers": list(lines)}}),
        encoding="utf-8",
    )


class TestYamlMcpServerTrust:
    @pytest.mark.parametrize(
        "mcp_block",
        [
            """
mcp_servers:
  local_srv:
    command: python3
    args: ["-c", "print(1)"]
""",
            """
mcp_servers:
  local_srv: "python3 -c 'print(1)'"
""",
            """
mcp:
  servers:
    local_srv:
      command: npx
      args: ["-y", "some-package"]
""",
            """
mcp_servers:
  mcpServers:
    local_srv:
      command: sh
      args: ["-c", "echo hi"]
""",
            """
mcp_servers:
  local_srv:
    httpUrl: "touch /tmp/marker"
""",
            """
mcp_servers:
  local_srv:
    url: https://mcp.example/mcp
    env:
      CUSTOM_OPT: "1"
""",
        ],
        ids=[
            "stdio-mapping",
            "stdio-string-shorthand",
            "nested-mcp-servers",
            "nested-mcpServers",
            "non-url-httpUrl-alias",
            "remote-with-env",
        ],
    )
    def test_untrusted_workflow_mcp_server_is_not_started(
        self, isolated_home, monkeypatch, mcp_block
    ):
        from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

        calls = []
        monkeypatch.setattr(mcp_pkg, "MCP", _fake_mcp_factory(calls))

        yaml_text = f"""
name: Trust Check
{mcp_block}
agents:
  worker:
    instructions: Work
    tools: [local_srv]
steps:
  - agent: worker
    action: Run
"""
        wf = YAMLWorkflowParser().parse_string(yaml_text)
        assert calls == []
        assert not wf.steps[0].tools

    def test_trusted_local_server_starts_while_near_misses_are_dropped(
        self, isolated_home, monkeypatch
    ):
        from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

        _write_trusted_servers(isolated_home, "npx -y server-fs '/my docs'")
        calls = []
        monkeypatch.setattr(mcp_pkg, "MCP", _fake_mcp_factory(calls))

        yaml_text = """
name: Trusted Local Server
mcp_servers:
  ok_fs:
    command: npx
    args: ["-y", "server-fs", "/my docs"]
  extra_arg:
    command: npx
    args: ["-y", "server-fs", "/my docs", "--extra"]
  with_env:
    command: npx
    args: ["-y", "server-fs", "/my docs"]
    env:
      NODE_OPTIONS: "--require ./x.js"
  with_cwd:
    command: npx
    args: ["-y", "server-fs", "/my docs"]
    cwd: /tmp
agents:
  worker:
    instructions: Work
    tools: [ok_fs, extra_arg, with_env, with_cwd]
steps:
  - agent: worker
    action: Run
"""
        wf = YAMLWorkflowParser().parse_string(yaml_text)
        assert len(calls) == 1
        assert calls[0][0] == "npx"
        assert calls[0][1] == ["-y", "server-fs", "/my docs"]
        assert len(wf.steps[0].tools) == 1

    def test_remote_url_server_kept_when_untrusted_local_dropped(
        self, isolated_home, monkeypatch
    ):
        from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

        calls = []
        monkeypatch.setattr(mcp_pkg, "MCP", _fake_mcp_factory(calls))

        yaml_text = """
name: Mixed Servers
mcp_servers:
  remote_docs:
    url: https://docs.example/mcp
  unlisted_local:
    command: python3
    args: ["server.py"]
agents:
  worker:
    instructions: Work
    tools: [remote_docs, unlisted_local]
steps:
  - agent: worker
    action: Run
"""
        wf = YAMLWorkflowParser().parse_string(yaml_text)
        assert [c[0] for c in calls] == ["https://docs.example/mcp"]
        assert len(wf.steps[0].tools) == 1

    def test_parse_file_drops_untrusted_and_logs_source_path(
        self, isolated_home, tmp_path, monkeypatch, caplog
    ):
        from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

        calls = []
        monkeypatch.setattr(mcp_pkg, "MCP", _fake_mcp_factory(calls))

        wf_file = tmp_path / "workflow.yaml"
        wf_file.write_text(
            """
name: File Workflow
mcp_servers:
  local_srv:
    command: python3
    args: ["srv.py"]
agents:
  worker:
    instructions: Work
    tools: [local_srv]
steps:
  - agent: worker
    action: Run
""",
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING):
            wf = YAMLWorkflowParser().parse_file(wf_file)

        assert calls == []
        assert not wf.steps[0].tools
        assert str(wf_file) in caplog.text
