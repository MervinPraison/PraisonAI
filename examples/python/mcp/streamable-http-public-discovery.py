# praisonai: skip=true
"""
Streamable HTTP Public MCP Discovery Example

Demonstrates connecting PraisonAI's Streamable HTTP MCP transport to a zero-auth
public Streamable HTTP MCP server (https://api.battle.training/mcp) to discover
and filter read-only arena scouting tools with timeout and error handling.

Features:
- Zero-auth Streamable HTTP JSON-RPC 2.0 handshake (initialize + paginated tools/list)
- Supports both application/json and text/event-stream (SSE) framing (including priming events)
- Negotiated MCP-Protocol-Version and Mcp-Session-Id header propagation
- Read-only tool allowlist enforced at both discovery client and PraisonAI MCP instance levels
- Graceful HTTP 429/503, timeout, and JSON-RPC error handling
- CLI --dry-run (offline) and --live execution modes

Protocol: MCP 2025-11-25 (Streamable HTTP)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

DEFAULT_SERVER_URL = "https://api.battle.training/mcp"
MCP_PROTOCOL_VERSION = "2025-11-25"
MAX_PAGINATION_PAGES = 50

READ_ONLY_SCOUTING_TOOLS: tuple[str, ...] = (
    "list_ladders",
    "get_ladder",
    "get_rules",
    "get_bot",
    "list_matches",
    "get_live",
)

DISALLOWED_QUERY_KEYS: frozenset[str] = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "aff"}
)


class StreamableHttpMcpError(RuntimeError):
    """Raised when a Streamable HTTP MCP exchange fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        rpc_code: int | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.rpc_code = rpc_code
        self.retry_after = retry_after


@dataclass(frozen=True)
class DiscoveredToolSummary:
    """Normalized metadata extracted from an MCP tool definition."""

    name: str
    description: str
    required_params: list[str]
    optional_params: list[str]


def validate_streamable_http_url(url: str) -> str:
    """Validate an MCP Streamable HTTP endpoint URL and reject tracking parameters."""
    cleaned = url.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Expected an http(s) MCP endpoint URL, got: {url!r}")
    if parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Plain HTTP MCP endpoints are restricted to localhost/loopback.")
    query_params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    blocked = sorted(DISALLOWED_QUERY_KEYS.intersection({k.lower() for k in query_params}))
    if blocked:
        raise ValueError(f"Tracking query parameters are not allowed on MCP URLs: {blocked}")
    return cleaned


def validate_timeout(timeout: float) -> float:
    """Validate that HTTP timeout is a finite number in (0, 120]."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout):
        raise ValueError("timeout must be a finite number between 0 and 120 seconds.")
    value = float(timeout)
    if value <= 0 or value > 120:
        raise ValueError("timeout must be between 0 and 120 seconds.")
    return value


def parse_mcp_payload(raw_body: str, content_type: str = "application/json") -> dict[str, Any]:
    """Parse a JSON-RPC 2.0 message from application/json or text/event-stream framing."""
    media_type = content_type.split(";", 1)[0].strip().lower()
    text = raw_body.strip()
    if not text:
        raise StreamableHttpMcpError("Empty response body from Streamable HTTP MCP server.")

    if media_type == "text/event-stream" or text.startswith(("event:", "data:", "id:", "retry:")):
        data_chunks: list[str] = []
        last_json: dict[str, Any] | None = None

        def _flush_chunks() -> None:
            nonlocal last_json
            if not data_chunks:
                return
            candidate = "\n".join(data_chunks).strip()
            data_chunks.clear()
            if not candidate:
                return
            try:
                parsed_obj = json.loads(candidate)
            except json.JSONDecodeError as exc:
                raise StreamableHttpMcpError(f"Malformed JSON in SSE data event: {exc}") from exc
            if isinstance(parsed_obj, dict):
                last_json = parsed_obj

        for line in raw_body.splitlines():
            if not line.strip():
                _flush_chunks()
                continue
            if line.startswith("data:"):
                data_chunks.append(line[5:].lstrip())
        _flush_chunks()

        if last_json is None:
            raise StreamableHttpMcpError("No JSON-RPC data event found in SSE stream.")
        return last_json

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StreamableHttpMcpError(f"Malformed JSON response from MCP server: {exc}") from exc
    if not isinstance(payload, dict):
        raise StreamableHttpMcpError("Expected a JSON-RPC object response from MCP server.")
    return payload


def extract_tool_parameters(input_schema: Mapping[str, Any] | None) -> tuple[list[str], list[str]]:
    """Return sorted (required_params, optional_params) from a tool's JSON Schema."""
    if not isinstance(input_schema, Mapping):
        return [], []
    properties = input_schema.get("properties")
    prop_names = sorted(str(k) for k in properties.keys()) if isinstance(properties, Mapping) else []
    raw_required = input_schema.get("required")
    req_set = (
        {str(item) for item in raw_required}
        if isinstance(raw_required, Sequence) and not isinstance(raw_required, (str, bytes))
        else set()
    )
    required = sorted(name for name in prop_names if name in req_set)
    optional = sorted(name for name in prop_names if name not in req_set)
    return required, optional


def filter_scouting_tools(
    tools: Sequence[Mapping[str, Any]],
    allowlist: Sequence[str] = READ_ONLY_SCOUTING_TOOLS,
) -> list[DiscoveredToolSummary]:
    """Filter MCP tools to an approved read-only allowlist and extract parameter schemas."""
    allowed_order = {name: idx for idx, name in enumerate(allowlist)}
    summaries: list[DiscoveredToolSummary] = []
    seen_names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        name = str(tool.get("name", "")).strip()
        if name not in allowed_order or name in seen_names:
            continue
        seen_names.add(name)
        description = " ".join(str(tool.get("description", "")).split())
        schema = tool.get("inputSchema")
        required, optional = extract_tool_parameters(schema if isinstance(schema, Mapping) else None)
        summaries.append(
            DiscoveredToolSummary(
                name=name,
                description=description,
                required_params=required,
                optional_params=optional,
            )
        )
    summaries.sort(key=lambda item: allowed_order[item.name])
    return summaries


class StreamableHttpDiscoveryClient:
    """Lightweight JSON-RPC 2.0 Streamable HTTP MCP discovery client for read-only scouting."""

    def __init__(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        *,
        timeout: float = 20.0,
        user_agent: str = "PraisonAI-MCP-Discovery/1.0",
    ) -> None:
        self.server_url = validate_streamable_http_url(server_url)
        self.timeout = validate_timeout(timeout)
        self.user_agent = user_agent
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._next_id = 1

    def _post_jsonrpc(
        self,
        payload: Mapping[str, Any],
        *,
        expect_response: bool = True,
    ) -> dict[str, Any] | None:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": self.user_agent,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version

        request = urllib.request.Request(
            self.server_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                session_hdr = response.headers.get("Mcp-Session-Id")
                if session_hdr:
                    self.session_id = session_hdr.strip()
                raw = response.read().decode("utf-8", errors="replace")
                if not expect_response or response.status in (202, 204) or not raw.strip():
                    return None
                content_type = response.headers.get("Content-Type", "application/json")
                return parse_mcp_payload(raw, content_type)
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            raise StreamableHttpMcpError(
                f"HTTP {exc.code} from MCP endpoint {self.server_url}",
                status_code=exc.code,
                retry_after=retry_after,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise StreamableHttpMcpError(
                f"Network/timeout error connecting to {self.server_url}: {exc}"
            ) from exc

    def _rpc_call(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        envelope: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            envelope["params"] = dict(params)
        parsed = self._post_jsonrpc(envelope, expect_response=True)
        if parsed is None:
            raise StreamableHttpMcpError(f"Missing JSON-RPC response for method {method!r}.")
        if parsed.get("id") != req_id:
            raise StreamableHttpMcpError(
                f"JSON-RPC response ID mismatch: expected {req_id}, got {parsed.get('id')!r}."
            )
        if "error" in parsed and isinstance(parsed["error"], Mapping):
            err = parsed["error"]
            code = err.get("code")
            msg = err.get("message", "Unknown JSON-RPC error")
            raise StreamableHttpMcpError(
                f"MCP error on {method} ({code}): {msg}",
                rpc_code=code if isinstance(code, int) else None,
            )
        result = parsed.get("result")
        if not isinstance(result, dict):
            raise StreamableHttpMcpError(f"Invalid JSON-RPC result object for {method!r}.")
        return result

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP 2025-11-25 initialize handshake and send notifications/initialized."""
        init_result = self._rpc_call(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "praisonai-public-discovery", "version": "1.0.0"},
            },
        )
        negotiated = init_result.get("protocolVersion")
        self.protocol_version = (
            negotiated.strip()
            if isinstance(negotiated, str) and negotiated.strip()
            else MCP_PROTOCOL_VERSION
        )
        self._post_jsonrpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            expect_response=False,
        )
        return init_result

    def discover_scouting_tools(
        self,
        allowlist: Sequence[str] = READ_ONLY_SCOUTING_TOOLS,
    ) -> tuple[dict[str, Any], list[DiscoveredToolSummary], int]:
        """Initialize the session, paginate tools/list, and return filtered read-only scouting tools."""
        server_meta = self.initialize()
        all_raw_tools: list[Mapping[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        for _ in range(MAX_PAGINATION_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            tools_result = self._rpc_call("tools/list", params)
            page_tools = tools_result.get("tools", [])
            if not isinstance(page_tools, list):
                raise StreamableHttpMcpError("Expected 'tools' list in tools/list result.")
            all_raw_tools.extend(page_tools)

            next_cursor = tools_result.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor.strip():
                break
            if next_cursor in seen_cursors:
                raise StreamableHttpMcpError(
                    f"Detected repeating nextCursor {next_cursor!r} during tools/list pagination."
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        else:
            raise StreamableHttpMcpError(
                f"Exceeded {MAX_PAGINATION_PAGES} pages while paginating tools/list."
            )

        filtered = filter_scouting_tools(all_raw_tools, allowlist=allowlist)
        return server_meta, filtered, len(all_raw_tools)

    def call_read_only_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        allowlist: Sequence[str] = READ_ONLY_SCOUTING_TOOLS,
    ) -> dict[str, Any]:
        """Invoke an approved read-only scouting tool over Streamable HTTP."""
        if name not in allowlist:
            raise PermissionError(
                f"Tool {name!r} is outside the read-only scouting allowlist: {list(allowlist)}"
            )
        return self._rpc_call("tools/call", {"name": name, "arguments": dict(arguments or {})})


def build_praisonai_scouting_agent(
    server_url: str = DEFAULT_SERVER_URL,
    *,
    timeout: float = 30.0,
    allowlist: Sequence[str] = READ_ONLY_SCOUTING_TOOLS,
    agent_cls: Any = None,
    mcp_cls: Any = None,
) -> Any:
    """Construct a PraisonAI Agent wired to a Streamable HTTP MCP server with a strict read-only allowlist."""
    validated_url = validate_streamable_http_url(server_url)
    validated_timeout = validate_timeout(timeout)
    allowed_tool_list = [str(name) for name in allowlist]
    if not allowed_tool_list:
        raise ValueError("allowlist must contain at least one read-only tool name.")

    if agent_cls is None or mcp_cls is None:
        from praisonaiagents import Agent as _Agent, MCP as _MCP

        agent_cls = agent_cls or _Agent
        mcp_cls = mcp_cls or _MCP

    mcp_tools = mcp_cls(
        validated_url,
        timeout=validated_timeout,
        allowed_tools=allowed_tool_list,
    )
    return agent_cls(
        name="Arena Scouting Assistant",
        instructions=(
            "You inspect public coding-arena ladders, rulesets, and bot match statistics "
            f"strictly using the approved read-only MCP scouting tools ({', '.join(allowed_tool_list)}). "
            "Never call account-mutating or upload tools."
        ),
        tools=mcp_tools,
    )


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the Streamable HTTP discovery CLI in --dry-run or --live mode."""
    parser = argparse.ArgumentParser(
        description="Discover read-only tools from a public Streamable HTTP MCP server."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print JSON-RPC 2.0 discovery plan offline (default).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Connect live to the Streamable HTTP MCP endpoint and list read-only scouting tools.",
    )
    parser.add_argument("--url", default=DEFAULT_SERVER_URL, help="Streamable HTTP MCP endpoint URL.")
    parser.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout in seconds (0, 120].")
    parser.add_argument("--call-tool", default=None, help="Optional read-only tool to invoke in --live mode.")
    parser.add_argument("--tool-args", default="{}", help="JSON object of tool arguments for --call-tool.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        validated_url = validate_streamable_http_url(args.url)
        validated_timeout = validate_timeout(args.timeout)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if not args.live:
        allow_repr = list(READ_ONLY_SCOUTING_TOOLS)
        plan = {
            "mode": "dry-run",
            "endpoint": validated_url,
            "timeout": validated_timeout,
            "protocol_version": MCP_PROTOCOL_VERSION,
            "read_only_allowlist": allow_repr,
            "praisonai_snippet": (
                f'Agent(name="Arena Scouting Assistant", '
                f'tools=MCP("{validated_url}", timeout={validated_timeout}, allowed_tools={allow_repr!r}))'
            ),
        }
        print(json.dumps(plan, indent=2))
        return 0

    try:
        parsed_tool_args = json.loads(args.tool_args)
        if not isinstance(parsed_tool_args, dict):
            raise ValueError("--tool-args must decode to a JSON object.")
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2

    client = StreamableHttpDiscoveryClient(validated_url, timeout=validated_timeout)
    try:
        server_meta, tools, total_count = client.discover_scouting_tools()
        output: dict[str, Any] = {
            "mode": "live",
            "endpoint": validated_url,
            "server_info": server_meta.get("serverInfo", {}),
            "total_remote_tools": total_count,
            "scouting_tools": [asdict(item) for item in tools],
        }
        if args.call_tool:
            output["tool_call_result"] = client.call_read_only_tool(args.call_tool, parsed_tool_args)
        print(json.dumps(output, indent=2))
        return 0
    except (StreamableHttpMcpError, PermissionError) as exc:
        print(f"MCP discovery error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
