"""
MCP command group for PraisonAI CLI.

Provides MCP (Model Context Protocol) server management.
"""

import math
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import typer

from praisonai_mcp.cli._configuration import (
    configuration_loader_helpers,
    configuration_paths,
    configuration_schema,
    get_config_loader,
    get_output_controller,
)

app = typer.Typer(help="MCP server management")

# These commands parse their own options, in ``mcp_server/cli.py``.
_HOST_EXTRA = {"allow_extra_args": True, "ignore_unknown_options": True}
_HOST_PASSTHROUGH_HELP = {**_HOST_EXTRA, "help_option_names": []}
_HOST_TOOL_ACTIONS = ("list", "search", "info", "schema")

# Config/management subcommands (list/add/remove/…) read and write the shared
# PraisonAI configuration, which lives in ``praisonai-code``. When only the
# standalone ``praisonai-mcp`` package is installed, surface a clear, actionable
# install hint instead of an uncaught ``ImportError`` traceback. Host commands
# (serve/list-tools/doctor/…) do not need it and route directly to the server.
_CONFIG_INSTALL_HINT = (
    "MCP configuration commands require praisonai-code.\n"
    "Install it with: pip install praisonai-code\n"
    "(or install the full stack: pip install \"praisonai[mcp]\")"
)


def _require_code() -> None:
    """Exit cleanly with an install hint when praisonai-code is unavailable."""
    from praisonai_mcp._code_bridge import code_available

    if not code_available():
        typer.echo(_CONFIG_INSTALL_HINT, err=True)
        raise typer.Exit(1)


def _server_entry(srv_config, timeout: int, remote_cls=None) -> dict:
    """Build a config-builder entry dict from an MCPLocalConfig or MCPRemoteConfig."""
    is_remote = (
        (remote_cls is not None and isinstance(srv_config, remote_cls))
        or bool(getattr(srv_config, "url", None))
    )
    entry = {"enabled": getattr(srv_config, "enabled", True), "timeout": timeout}
    if is_remote:
        entry["url"] = srv_config.url
        if getattr(srv_config, "headers", None):
            entry["headers"] = dict(srv_config.headers)
        oauth = getattr(srv_config, "oauth", None)
        if oauth:
            if isinstance(oauth, (bool, dict)):
                entry["oauth"] = oauth
            else:
                oauth_dict = {
                    k: v for k, v in (
                        ("client_id", getattr(oauth, "client_id", None)),
                        ("scopes", getattr(oauth, "scopes", None)),
                    ) if v
                }
                entry["oauth"] = oauth_dict or True
    else:
        entry["command"] = srv_config.command
        entry["args"] = list(getattr(srv_config, "args", None) or [])
        if getattr(srv_config, "env", None):
            entry["env"] = dict(srv_config.env)
    return entry


@app.command("list")
def mcp_list(
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
):
    """List configured MCP servers."""
    _require_code()
    schema = configuration_schema()
    MCPLocalConfig, MCPRemoteConfig = schema.MCPLocalConfig, schema.MCPRemoteConfig
    
    output = get_output_controller()
    loader = get_config_loader()
    
    config = loader.load()
    servers = config.mcp.servers
    
    if output.is_json_mode or json_output:
        server_data = {}
        for name, s in servers.items():
            if isinstance(s, MCPRemoteConfig):
                server_data[name] = {
                    "type": "remote",
                    "url": s.url,
                    "enabled": s.enabled,
                }
            else:
                server_data[name] = {
                    "type": "local",
                    "command": s.command,
                    "args": s.args,
                    "enabled": s.enabled,
                }
        output.print_json({"servers": server_data})
        return
    
    if not servers:
        output.print_info("No MCP servers configured")
        output.print("\nAdd a server with: praisonai mcp add <name> <command>")
        return
    
    headers = ["Name", "Type", "Target", "Enabled"]
    rows = []
    for name, server in servers.items():
        if isinstance(server, MCPRemoteConfig):
            target = server.url
            server_type = "remote"
        else:
            target = f"{server.command} {' '.join(server.args)}"
            server_type = "local"
        if len(target) > 45:
            target = target[:42] + "..."
        rows.append([name, server_type, target, "✓" if server.enabled else "✗"])
    
    output.print_table(headers, rows, title="MCP Servers")


@app.command("add")
def mcp_add(
    name: str = typer.Argument(..., help="Server name"),
    command: Optional[str] = typer.Argument(None, help="Command to run (stdio servers)"),
    args: Optional[str] = typer.Option(None, "--args", "-a", help="Command arguments (space-separated)"),
    env: Optional[str] = typer.Option(None, "--env", "-e", help="Environment variables (KEY=VALUE,...)"),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="Remote MCP server URL (http/https/ws/wss)"),
    header: Optional[List[str]] = typer.Option(None, "--header", "-H", help="HTTP header (KEY=VALUE, repeatable)"),
    oauth: bool = typer.Option(False, "--oauth", help="Enable OAuth 2.1 authentication"),
    allow: Optional[List[str]] = typer.Option(None, "--allow", help="Allowed tool names (comma-separated or repeatable)"),
):
    """Add a local (stdio) or remote (HTTP/SSE/WebSocket) MCP server."""
    _require_code()
    output = get_output_controller()
    loader = get_config_loader()

    if url and (command or args):
        output.print_error("Cannot combine --url with a stdio command or --args")
        raise typer.Exit(1)
    if not url and not command:
        output.print_error("Provide either a stdio <command> or --url <URL>")
        raise typer.Exit(1)

    allowed_tools = [t.strip() for item in (allow or []) for t in item.split(",") if t.strip()]
    if url:
        clean_url = url.strip()
        parsed = urlparse(clean_url)
        if parsed.scheme.lower() not in ("http", "https", "ws", "wss") or not parsed.netloc:
            output.print_error(f"Invalid MCP URL '{url}': expected http://, https://, ws://, or wss://")
            raise typer.Exit(1)
        headers_dict: Dict[str, str] = {}
        for pair in header or []:
            if "=" not in pair or not pair.split("=", 1)[0].strip():
                output.print_error(f"Invalid --header '{pair}': expected KEY=VALUE")
                raise typer.Exit(1)
            k, v = pair.split("=", 1)
            headers_dict[k.strip()] = v.strip()
        server_config: Dict[str, Any] = {"type": "remote", "url": clean_url, "enabled": True}
        if headers_dict:
            server_config["headers"] = headers_dict
        if oauth:
            server_config["oauth"] = True
    else:
        arg_list = args.split() if args else []
        env_dict = {}
        for pair in (env.split(",") if env else []):
            if "=" in pair:
                k, v = pair.split("=", 1)
                env_dict[k.strip()] = v.strip()
        server_config = {"command": command, "args": arg_list, "env": env_dict, "enabled": True}
    if allowed_tools:
        server_config["allowed_tools"] = allowed_tools

    loader.set(f"mcp.servers.{name}", server_config)
    if output.is_json_mode:
        safe_cfg = {**server_config, "headers": list(server_config["headers"])} if "headers" in server_config else server_config
        output.print_json({"added": name, "config": safe_cfg})
    else:
        output.print_success(f"Added MCP server: {name}")


@app.command("remove")
def mcp_remove(
    name: str = typer.Argument(..., help="Server name to remove"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Remove an MCP server."""
    _require_code()
    output = get_output_controller()
    loader = get_config_loader()
    
    config = loader.load()
    if name not in config.mcp.servers:
        output.print_error(f"Server not found: {name}")
        raise typer.Exit(1)
    
    if not confirm:
        confirmed = typer.confirm(f"Remove MCP server '{name}'?")
        if not confirmed:
            output.print_info("Cancelled")
            raise typer.Exit(0)
    
    # Remove from config by setting to None (will be cleaned up)
    # For now, we need to reload and modify the raw config
    paths = configuration_paths()
    get_user_config_path = paths.get_user_config_path
    loader_mod = configuration_loader_helpers()
    _load_toml, _save_toml = loader_mod._load_toml, loader_mod._save_toml
    
    config_path = get_user_config_path()
    if config_path.exists():
        raw_config = _load_toml(config_path)
        if "mcp" in raw_config and "servers" in raw_config["mcp"]:
            if name in raw_config["mcp"]["servers"]:
                del raw_config["mcp"]["servers"][name]
                _save_toml(config_path, raw_config)
    
    if output.is_json_mode:
        output.print_json({"removed": name})
    else:
        output.print_success(f"Removed MCP server: {name}")


def _raw_server_entries(data: Any) -> Dict[str, Any]:
    """Mirror ``parse_mcp_servers`` container extraction to inspect raw fields."""
    if not isinstance(data, dict):
        return {}
    for key in ("mcpServers", "servers", "mcp_servers"):
        if isinstance(data.get(key), dict):
            return data[key]
    nested = data.get("mcp")
    if isinstance(nested, dict) and isinstance(nested.get("servers"), dict):
        return nested["servers"]
    return data


def _timeout_from_sec(raw_entry: Any) -> bool:
    """Return True when the effective timeout field in ``raw_entry`` came from ``tool_timeout_sec``."""
    if not isinstance(raw_entry, dict):
        return False
    last_key = None
    for key in raw_entry:
        if key in ("timeout", "tool_timeout_sec"):
            last_key = key
    return last_key == "tool_timeout_sec"


@app.command("import")
def mcp_import(
    editor: Optional[str] = typer.Argument(None, help="Editor id (e.g. cursor, claude-desktop, claude-code, vscode, codex)"),
    file: Optional[str] = typer.Option(None, "--file", "-f", help="Explicit config file path to import (read-only)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview servers without modifying config"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing server entries"),
):
    """Import MCP servers from an editor config file (read-only on the editor file)."""
    _require_code()
    output = get_output_controller()
    if not editor and not file:
        output.print_error("Provide an editor id (e.g. cursor, claude-desktop, codex) or --file PATH")
        raise typer.Exit(1)

    from pathlib import Path
    from praisonaiagents.mcp.loader import parse_mcp_servers
    from praisonai_mcp.connect import catalog, config_io

    try:
        client = catalog.get_client(editor) if editor else None
        path = Path(file).expanduser() if file else catalog.config_path(client, Path.home())
        if path is None:
            raise config_io.ConfigError(f"{client.label} has no config file; pass --file PATH instead.")
        data = config_io.load_file(path, fmt=None if file else catalog.file_format(client))
        node = config_io._servers(data, client, create=False) if client is not None else None
        has_std = any(isinstance(data.get(k), dict) for k in ("mcpServers", "servers", "mcp_servers")) or (
            isinstance(data.get("mcp"), dict) and isinstance(data["mcp"].get("servers"), dict)
        )
        raw_input = node if isinstance(node, dict) else (data if (client is None or has_std) else {})
        raw_entries = _raw_server_entries(raw_input)
        servers = parse_mcp_servers(raw_input)
    except (KeyError, config_io.ConfigError, ValueError) as exc:
        output.print_error(str(exc))
        raise typer.Exit(1)

    resolved, cwd = path.resolve(), Path.cwd().resolve()
    project_level = file is not None and (resolved == cwd or cwd in resolved.parents)
    blocked: List[str] = []
    if project_level and servers:
        from praisonaiagents.mcp.trust import drop_untrusted_mcp_servers
        filtered = drop_untrusted_mcp_servers(servers, str(path))
        blocked = [k for k in servers if k not in filtered]
        servers = filtered
        if blocked:
            getattr(output, "print_warning", output.print_info)(
                f"Project-level file {path}: skipped untrusted server(s): {', '.join(blocked)}"
            )

    loader = get_config_loader()
    existing = set(loader.load().mcp.servers.keys())
    to_store: List[tuple[str, Dict[str, Any]]] = []
    imported, skipped = [], []
    for name, entry in servers.items():
        if name in existing and not overwrite:
            skipped.append(name)
            continue
        stored: Dict[str, Any] = {**entry, "enabled": entry.get("enabled", True), "type": "remote" if "url" in entry else "local"}
        if "timeout" in stored and _timeout_from_sec(raw_entries.get(name)):
            raw_timeout = stored["timeout"]
            val: Optional[Any] = None
            if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool):
                val = raw_timeout
            elif isinstance(raw_timeout, str):
                try:
                    val = float(raw_timeout)
                except ValueError:
                    val = None
            if val is not None:
                try:
                    scaled = val * 1000
                    is_finite = math.isfinite(val) and math.isfinite(scaled)
                except OverflowError:
                    is_finite = False
                if not is_finite:
                    output.print_error(f"Invalid non-finite timeout for MCP server '{name}': {raw_timeout!r}")
                    raise typer.Exit(1)
                stored["timeout"] = int(round(scaled))
        if stored["type"] == "local":
            stored.setdefault("args", [])
            stored.setdefault("env", {})
        to_store.append((name, stored))
        imported.append(name)

    if not dry_run:
        for name, stored in to_store:
            loader.set(f"mcp.servers.{name}", stored)

    if output.is_json_mode:
        output.print_json({"source": str(path), "dry_run": dry_run, "project_level": project_level, "imported": imported, "skipped": skipped, "blocked": blocked})
        return
    if not imported and not skipped and not blocked:
        output.print_info(f"No MCP servers found in {path}")
    if imported:
        output.print_success(f"{'Would import' if dry_run else 'Imported'} {len(imported)} MCP server(s) from {path}: {', '.join(imported)}")
    if skipped:
        output.print_info(f"Skipped {len(skipped)} existing server(s) (use --overwrite): {', '.join(skipped)}")


def _stored_bearer(name: str, server) -> Optional[Dict[str, str]]:
    """Return the ``mcp auth`` bearer for ``server`` as a header, mirroring ``mcp sync``.

    An explicit ``Authorization`` header or ``oauth = false`` wins, and the
    token is only used for the URL it was issued for (refreshed if expired).
    """
    hdrs = getattr(server, "headers", None) or {}
    if getattr(server, "oauth", None) is False or any(k.lower() == "authorization" for k in hdrs):
        return None
    from praisonaiagents.paths import get_mcp_auth_path

    if not get_mcp_auth_path().is_file():
        return None
    from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

    token = MCPOAuthProvider(mcp_name=name, server_url=server.url, open_browser=False).get_valid_token()
    return {"Authorization": f"Bearer {token}"} if token else None


@app.command("test")
def mcp_test(
    name: str = typer.Argument(..., help="Server name to test"),
    timeout: float = typer.Option(10.0, "--timeout", "-t", help="Timeout in seconds"),
):
    """Test an MCP server connection using a real initialize + tools/list handshake.

    Remote servers use the token saved by ``praisonai mcp auth`` unless the
    config sets an explicit ``Authorization`` header.
    """
    _require_code()
    MCPRemoteConfig = configuration_schema().MCPRemoteConfig
    output = get_output_controller()
    loader = get_config_loader()

    config = loader.load()
    if name not in config.mcp.servers:
        output.print_error(f"Server not found: {name}")
        raise typer.Exit(1)

    server = config.mcp.servers[name]
    from praisonai_mcp.connect import probe
    from praisonai_mcp.connect.catalog import ServerSpec

    auth = None
    if isinstance(server, MCPRemoteConfig) or bool(getattr(server, "url", None)):
        output.print_info(f"Testing remote MCP server: {name}")
        output.print(f"  URL: {server.url}")
        hdrs = dict(server.headers) if getattr(server, "headers", None) else None
        spec = ServerSpec(name=name, url=server.url, headers=hdrs)
        auth = _stored_bearer(name, server)
    else:
        output.print_info(f"Testing local MCP server: {name}")
        output.print(f"  Command: {server.command} {' '.join(server.args)}")
        spec = ServerSpec(name=name, command=server.command, args=tuple(server.args or ()))

    result = probe.verify(spec, timeout=timeout, headers=auth)
    if result.ok:
        if output.is_json_mode:
            output.print_json({"name": name, "status": "ok", "tools": result.tools, "server": result.server})
        else:
            output.print_success(f"MCP server '{name}' OK ({result.tools} tool(s))")
    else:
        if output.is_json_mode:
            output.print_json({"name": name, "status": "error", "message": result.error})
        else:
            output.print_error(f"MCP server '{name}' failed: {result.error}")
        raise typer.Exit(1)


def _sync_auth_error(error: BaseException) -> Optional[str]:
    from httpx import HTTPStatusError
    from praisonaiagents.mcp.oauth_provider import InteractiveAuthRequired

    if isinstance(error, InteractiveAuthRequired):
        return "Interactive OAuth is required"
    if isinstance(error, HTTPStatusError) and error.response.status_code == 401:
        return "HTTP 401 Unauthorized"

    for nested_error in getattr(error, "exceptions", ()):
        if detail := _sync_auth_error(nested_error):
            return detail
    return None


@app.command("sync")
def mcp_sync(
    server: Optional[str] = typer.Argument(None, help="Server name (None for all)"),
    timeout: float = typer.Option(30.0, "--timeout", "-t", help="Timeout in seconds"),
):
    """Sync tool schemas to the local index. Exit with code 1 if any server fails."""
    _require_code()
    output = get_output_controller()
    loader = get_config_loader()
    config = loader.load()
    
    servers_to_sync = []
    if server:
        if server not in config.mcp.servers:
            output.print_error(f"Server not found: {server}")
            raise typer.Exit(1)
        servers_to_sync = [server]
    else:
        servers_to_sync = list(config.mcp.servers.keys())
    
    if not servers_to_sync:
        output.print_info("No MCP servers configured")
        return
    
    total_tools = 0
    synced_servers = []
    failed_servers = []
    
    for srv in servers_to_sync:
        srv_config = config.mcp.servers[srv]
        if not getattr(srv_config, "enabled", True):
            output.print_info(f"Skipping disabled server: {srv}")
            continue
        output.print_info(f"Syncing {srv}...")
        
        mcp = None
        try:
            MCPRemoteConfig = configuration_schema().MCPRemoteConfig
            if isinstance(srv_config, MCPRemoteConfig) and not srv_config.url:
                output.print_error(f"  Remote server {srv} has no URL configured")
                failed_servers.append(srv)
                continue
            from praisonaiagents.mcp import MCP

            # Shared builder: URL validation, SSE header rule, and arg list intact.
            # Keep expand_env=False (default): ConfigLoader merges user and project files.
            mcp = MCP.from_config(_server_entry(srv_config, int(timeout), MCPRemoteConfig), name=srv)
            
            # Get tools
            tools = mcp.get_tools()
            openai_tools = mcp.to_openai_tool() or []
            
            tool_count = len(tools)
            
            output.print(f"  Found {tool_count} tools:")
            for tool_def in openai_tools:
                if isinstance(tool_def, dict) and "function" in tool_def:
                    name = tool_def["function"].get("name", "unknown")
                    desc = (tool_def["function"].get("description") or "")[:40]
                    output.print(f"    - {name}: {desc}...")
            total_tools += tool_count
            synced_servers.append(srv)
            
        except ImportError:
            output.print_error("  MCP package not installed. Install with: pip install praisonaiagents[mcp]")
            failed_servers.append(srv)
        except Exception as e:
            detail = str(e).strip() or type(e).__name__
            if getattr(srv_config, "url", None) and (auth_error := _sync_auth_error(e)):
                detail = auth_error
                headers = getattr(srv_config, "headers", None) or {}
                if getattr(srv_config, "oauth", None) is not False and not any(
                    name.lower() == "authorization" for name in headers
                ):
                    detail += f". For OAuth servers, run 'praisonai mcp auth {srv}'."
            output.print_error(f"  Failed to sync {srv}: {detail}")
            failed_servers.append(srv)
        finally:
            if mcp is not None:
                try:
                    mcp.shutdown()
                except Exception:
                    pass
    
    # Summary
    if output.is_json_mode:
        output.print_json({
            "synced_servers": synced_servers,
            "failed_servers": failed_servers,
            "total_tools": total_tools
        })
    else:
        if synced_servers:
            summary = f"{len(synced_servers)} server(s), {total_tools} tools total"
            if failed_servers:
                output.print_info(f"Partially synced {summary}")
            else:
                output.print_success(f"Synced {summary}")
        if failed_servers:
            output.print_error(f"Failed to sync {len(failed_servers)} server(s): {', '.join(failed_servers)}")
    if failed_servers:
        raise typer.Exit(1)


@app.command("tools", context_settings=_HOST_EXTRA)
def mcp_tools(
    ctx: typer.Context,
    server: Optional[str] = typer.Argument(
        None, help="Name of a synced server (default: all), or one of: search, info, schema, list"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
):
    """List the tools of the servers you added, or look into PraisonAI's own server.

    Examples:
        praisonai mcp tools
        praisonai mcp tools my-server
        praisonai mcp tools search "web" --read-only --limit 10
        praisonai mcp tools info praisonai.memory.show
        praisonai mcp tools schema praisonai.workflow.run
        praisonai mcp tools list
    """
    if server in _HOST_TOOL_ACTIONS and (ctx.args or not _is_synced_server(server)):
        ctx.args = [server, *ctx.args, *(["--json"] if json_output else [])]
        _run_host_command("tools", ctx)
    unknown = [server, *ctx.args] if (server or "").startswith("-") else ctx.args
    if unknown:
        ctx.fail(f"Got unexpected extra arguments: {' '.join(unknown)}")
    _list_indexed_tools(server, json_output)


def _list_indexed_tools(server: Optional[str], json_output: bool) -> None:
    """Print the tools indexed for one synced server, or for all of them."""
    _require_code()
    output = get_output_controller()
    
    try:
        from praisonai_mcp.mcp_server.tool_index import MCPToolIndex
        
        index = MCPToolIndex()
        
        if server:
            tools = index.list_tools(server)
            if not tools:
                output.print_info(f"No tools indexed for server: {server}")
                output.print("\nRun 'praisonai mcp sync' to index tools")
                return
        else:
            tools = index.get_all_tools()
            if not tools:
                output.print_info("No tools indexed")
                output.print("\nRun 'praisonai mcp sync' to index tools")
                return
        
        if output.is_json_mode or json_output:
            output.print_json({"tools": [t.to_dict() for t in tools]})
        else:
            headers = ["Server", "Tool", "Description"]
            rows = [[t.server, t.name, t.hint[:50] + "..." if len(t.hint) > 50 else t.hint] for t in tools]
            output.print_table(headers, rows, title=f"MCP Tools ({len(tools)} total)")
            
    except ImportError as e:
        output.print_error(f"Error: {e}")
        raise typer.Exit(1)


def _is_synced_server(name: str) -> bool:
    from praisonai_mcp.mcp_server.tool_index import MCPToolIndex

    return name in MCPToolIndex().list_servers()


@app.command("describe")
def mcp_describe(
    server: str = typer.Argument(..., help="Server name"),
    tool: str = typer.Argument(..., help="Tool name"),
):
    """Show full schema for an MCP tool."""
    _require_code()
    output = get_output_controller()
    
    try:
        from praisonai_mcp.mcp_server.tool_index import MCPToolIndex
        import json
        
        index = MCPToolIndex()
        schema = index.describe(server, tool)
        
        if not schema:
            output.print_error(f"Tool not found: {server}/{tool}")
            raise typer.Exit(1)
        
        if output.is_json_mode:
            output.print_json(schema)
        else:
            output.print(json.dumps(schema, indent=2))
            
    except ImportError as e:
        output.print_error(f"Error: {e}")
        raise typer.Exit(1)


@app.command("status")
def mcp_status(
    server: Optional[str] = typer.Argument(None, help="Server name (None for all)"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
):
    """Show status of MCP servers."""
    _require_code()
    output = get_output_controller()
    
    try:
        from praisonai_mcp.mcp_server.tool_index import MCPToolIndex
        from datetime import datetime
        
        index = MCPToolIndex()
        
        servers = [server] if server else index.list_servers()
        
        if not servers:
            output.print_info("No servers indexed")
            return
        
        statuses = []
        for srv in servers:
            status = index.get_status(srv)
            if status:
                statuses.append(status)
        
        if output.is_json_mode or json_output:
            output.print_json({"statuses": [s.to_dict() for s in statuses]})
        else:
            headers = ["Server", "Status", "Tools", "Last Sync"]
            rows = []
            for s in statuses:
                status_str = "✓ Available" if s.available else "✗ Unavailable"
                if s.auth_required:
                    status_str += " (auth required)"
                last_sync = datetime.fromtimestamp(s.last_sync).strftime("%Y-%m-%d %H:%M") if s.last_sync else "Never"
                rows.append([s.server, status_str, str(s.tool_count), last_sync])
            
            output.print_table(headers, rows, title="MCP Server Status")
            
    except ImportError as e:
        output.print_error(f"Error: {e}")
        raise typer.Exit(1)


@app.command("run")
def mcp_run(
    name: str = typer.Argument(..., help="Server name to run"),
    port: int = typer.Option(8080, "--port", "-p", help="Port for SSE transport"),
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    transport: str = typer.Option("stdio", "--transport", "-T", help="Transport type: stdio or sse"),
):
    """Run an MCP server from configuration.
    
    DEPRECATED: Use `praisonai serve mcp --name <server>` instead.
    
    This command starts an MCP server using the configuration stored
    for the given server name. It can run in stdio mode (default) or
    as an SSE server.
    
    Examples:
        praisonai mcp run my-server
        praisonai mcp run my-server --transport sse --port 8080
    """
    import sys
    
    # Print deprecation warning
    print("\n\033[93m⚠ DEPRECATION WARNING:\033[0m", file=sys.stderr)
    print("\033[93m'praisonai mcp run' is deprecated and will be removed in a future version.\033[0m", file=sys.stderr)
    print("\033[93mPlease use 'praisonai serve mcp --name <server>' instead.\033[0m\n", file=sys.stderr)
    
    _require_code()
    output = get_output_controller()
    loader = get_config_loader()
    
    config = loader.load()
    if name not in config.mcp.servers:
        output.print_error(f"Server not found: {name}")
        raise typer.Exit(1)
    
    server = config.mcp.servers[name]
    
    if transport not in ("stdio", "sse"):
        output.print_error(f"Invalid transport: {transport}. Use 'stdio' or 'sse'")
        raise typer.Exit(1)

    remote_config = configuration_schema().MCPRemoteConfig
    is_remote = isinstance(server, remote_config)
    if transport == "stdio" and is_remote:
        output.print_error("Remote MCP servers require --transport sse.")
        raise typer.Exit(1)
    
    def say(text: str) -> None:
        # Over stdio, stdout carries JSON-RPC only.
        if transport == "stdio":
            typer.echo(text, err=True)
        else:
            output.print(text)

    say(f"Starting MCP server: {name}")
    if not is_remote:
        say(f"  Command: {server.command} {' '.join(server.args)}")
    say(f"  Transport: {transport}")
    
    if transport == "sse":
        say(f"  Endpoint: http://{host}:{port}/sse")
    
    import subprocess
    import os
    
    try:
        if transport == "stdio":
            cmd = [server.command] + server.args
            env = os.environ.copy()
            if server.env:
                env.update(server.env)

            # Run in stdio mode - pass through stdin/stdout
            say("Running in stdio mode. Press Ctrl+C to stop.")
            proc = subprocess.Popen(
                cmd,
                stdin=sys.stdin,
                stdout=sys.stdout,
                stderr=sys.stderr,
                env=env,
            )
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        else:
            # SSE mode - would need to wrap the server
            # For now, just run the server and let it handle SSE
            output.print_info(f"Running in SSE mode on http://{host}:{port}")
            output.print_info("Press Ctrl+C to stop.")
            
            # Try to use praisonaiagents MCP server wrapper
            mcp = None
            try:
                from praisonaiagents.mcp import MCP

                # Shared builder keeps arguments intact; expand_env stays False.
                mcp = MCP.from_config(_server_entry(server, 60, remote_config), name=name)
                
                # Get tools and expose via SSE
                tools = mcp.get_tools()
                output.print(f"  Exposing {len(tools)} tools via SSE")
                
                if is_remote:
                    from praisonai_mcp.mcp_server.sse_bridge import _RemoteToolSSEBridge

                    mcp_server = _RemoteToolSSEBridge(name=name, tools=tools)
                else:
                    from praisonaiagents.mcp import ToolsMCPServer

                    mcp_server = ToolsMCPServer(name=name, tools=tools)
                mcp_server.run_sse(host=host, port=port)
                
            except ImportError:
                output.print_error("MCP package not installed. Install with: pip install praisonaiagents[mcp]")
                raise typer.Exit(1)
            except KeyboardInterrupt:
                output.print_info("\nServer stopped.")
            finally:
                if mcp is not None:
                    try:
                        mcp.shutdown()
                    except Exception:
                        pass
    
    except FileNotFoundError as e:
        if transport == "stdio":
            output.print_error(f"Command not found: {server.command}")
        else:
            output.print_error(f"Failed to start server: {e}")
        raise typer.Exit(1)
    except KeyboardInterrupt:
        output.print_info("\nServer stopped.")
    except Exception as e:
        output.print_error(f"Failed to start server: {e}")
        raise typer.Exit(1)


@app.command("auth")
def mcp_auth(
    name: str = typer.Argument(..., help="Server name to authenticate"),
    timeout: float = typer.Option(
        300.0,
        "--timeout",
        "-t",
        help="Timeout in seconds for authorization requests and the browser callback wait",
    ),
    manual: bool = typer.Option(
        False,
        "--manual",
        help="Manual paste-code mode (for SSH, containers, or hosted callback pages)",
    ),
    redirect_uri: Optional[str] = typer.Option(
        None,
        "--redirect-uri",
        help="Custom OAuth redirect URI (defaults to local loopback or PRAISONAI_MCP_OAUTH_REDIRECT_URI)",
    ),
):
    """Authenticate with an OAuth-enabled MCP server.
    
    Runs the OAuth 2.1 authorization-code flow with PKCE and exchanges the
    returned code for real tokens at the server's token endpoint.
    
    By default this opens your browser and waits on the local loopback
    callback. Pass ``--manual`` (or a hosted ``--redirect-uri``) on headless
    or remote machines to paste the authorization code or callback URL directly.
    The paste prompt waits for input without a deadline.
    
    Examples:
        praisonai mcp auth github
        praisonai mcp auth linear --manual
        praisonai mcp auth tavily --timeout 60
    """
    _require_code()
    import os

    output = get_output_controller()
    loader = get_config_loader()
    
    config = loader.load()
    if name not in config.mcp.servers:
        output.print_error(f"Server not found: {name}")
        raise typer.Exit(1)
    
    server = config.mcp.servers[name]
    
    # Check if this is a remote server
    MCPRemoteConfig = configuration_schema().MCPRemoteConfig
    if not isinstance(server, MCPRemoteConfig):
        output.print_error(f"Server '{name}' is a local server. OAuth is only for remote servers.")
        raise typer.Exit(1)
    
    if not server.url:
        output.print_error(f"Server '{name}' has no URL configured.")
        raise typer.Exit(1)

    is_manual = manual is True
    resolved_timeout = float(timeout) if isinstance(timeout, (int, float)) else 300.0
    resolved_redirect = (
        redirect_uri.strip()
        if isinstance(redirect_uri, str) and redirect_uri.strip()
        else (os.environ.get("PRAISONAI_MCP_OAUTH_REDIRECT_URI") or "").strip() or None
    )
    resolved_cimd = (os.environ.get("PRAISONAI_MCP_OAUTH_CLIENT_METADATA_URL") or "").strip() or None

    output.print_info(f"Authenticating with MCP server: {name}")
    output.print(f"  URL: {server.url}")
    
    try:
        # The hand-rolled flow that used to live here stopped at the callback
        # and stored `f"oauth_{code[:20]}..."` -- a truncated authorization
        # code, not a token -- then printed "Successfully authenticated".
        # Because it wrote no expires_at, is_token_expired() returned False
        # forever, so the fabricated entry permanently shadowed any real
        # OAuth attempt. MCPOAuthProvider already implements the whole flow,
        # including the code-for-token exchange this command never did.
        from praisonaiagents.mcp import MCPAuthStorage
        from praisonaiagents.mcp.mcp_oauth_callback import (
            get_redirect_url,
            parse_manual_callback,
        )
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        storage = MCPAuthStorage()

        # Purge any credential left by the old hand-rolled flow. Those entries
        # held `f"oauth_{code[:20]}..."` with no expires_at, so is_token_expired()
        # reported them permanently valid and the provider would return the fake
        # token instead of running a real exchange. Only the placeholder shape is
        # removed; genuine (possibly non-expiring) OAuth tokens are preserved.
        entry = storage.get(name)
        if entry:
            access_token = (entry.get("tokens") or {}).get("access_token") or ""
            if access_token.startswith("oauth_") and access_token.endswith("..."):
                storage.remove(name)

        configured_issuer = getattr(server.oauth, "issuer", None) if server.oauth else None
        provider_kwargs: Dict[str, Any] = {
            "mcp_name": name,
            "server_url": server.url,
            "storage": storage,
        }
        if resolved_redirect:
            provider_kwargs["redirect_uri"] = resolved_redirect
        if resolved_cimd:
            provider_kwargs["client_metadata_url"] = resolved_cimd
        if configured_issuer:
            provider_kwargs["expected_issuer"] = configured_issuer
        provider = MCPOAuthProvider(**provider_kwargs)

        # Carry a pre-registered client from config into storage so servers
        # without dynamic registration still authenticate. The provider reads
        # client_info from storage in _ensure_client(); without this it would
        # fail with "no registration_endpoint" for pre-registered clients.
        if server.oauth and server.oauth.client_id:
            existing = storage.get_for_url(name, server.url) or {}
            if not (existing.get("client_info") or {}).get("client_id"):
                client_info = {"client_id": server.oauth.client_id}
                if server.oauth.client_secret:
                    client_info["client_secret"] = server.oauth.client_secret
                if configured_issuer:
                    client_info["issuer"] = configured_issuer
                storage.set_client_info(
                    name, client_info, server_url=server.url
                )

        use_manual = is_manual or (
            resolved_redirect is not None and resolved_redirect != get_redirect_url()
        )
        if use_manual:
            token = provider.get_valid_token()
            if not token:
                pending = provider.begin_auth(
                    redirect_uri=resolved_redirect, timeout=resolved_timeout,
                )
                output.print(f"\nOpen this URL to authorize {name}:\n  {pending.auth_url}\n")
                raw = typer.prompt("Paste the authorization code or callback URL")
                expected_issuer = pending.metadata.get("issuer") or configured_issuer
                require_issuer = bool(
                    pending.metadata.get("authorization_response_iss_parameter_supported")
                )
                code = parse_manual_callback(
                    raw,
                    expected_state=pending.state,
                    expected_issuer=expected_issuer,
                    require_issuer=require_issuer,
                )
                finish_kwargs: Dict[str, Any] = {
                    "state": pending.state,
                    "timeout": resolved_timeout,
                }
                if require_issuer or "iss=" in raw:
                    from urllib.parse import parse_qs, urlparse

                    cleaned = raw.strip().strip("'\"")
                    query = (
                        urlparse(cleaned).query
                        if "://" in cleaned
                        else cleaned.split("?", 1)[-1]
                    )
                    iss_vals = parse_qs(query, keep_blank_values=True).get("iss")
                    if iss_vals:
                        finish_kwargs["iss"] = iss_vals[0].strip()
                token = provider.finish_auth(pending, code, **finish_kwargs)
        else:
            token = provider.ensure_authenticated(
                timeout=resolved_timeout, callback_timeout=resolved_timeout,
            )

        if not token:
            output.print_error(f"Authentication with {name} returned no token")
            raise typer.Exit(1)

        if output.is_json_mode:
            output.print_json({"name": name, "status": "authenticated"})
        else:
            output.print_success(f"Successfully authenticated with {name}")

    except ImportError as e:
        output.print_error(f"MCP auth modules not available: {e}")
        output.print("Install with: pip install praisonaiagents[mcp]")
        raise typer.Exit(1)
    except Exception as e:
        output.print_error(f"Authentication failed: {e}")
        raise typer.Exit(1)


@app.command("logout")
def mcp_logout(
    name: str = typer.Argument(..., help="Server name to logout from"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Remove OAuth credentials for an MCP server.
    
    This command clears stored OAuth tokens and client information
    for a remote MCP server.
    
    Examples:
        praisonai mcp logout github
        praisonai mcp logout tavily --yes
    """
    _require_code()
    output = get_output_controller()
    
    try:
        from praisonaiagents.mcp import MCPAuthStorage
        
        auth_storage = MCPAuthStorage()
        
        # Check if there are credentials or client metadata to remove
        entry = auth_storage.get(name)
        if not entry:
            output.print_info(f"No credentials stored for: {name}")
            return
        
        if not confirm:
            confirmed = typer.confirm(f"Remove OAuth credentials for '{name}'?")
            if not confirmed:
                output.print_info("Cancelled")
                raise typer.Exit(0)
        
        # Remove credentials
        auth_storage.remove(name)
        
        if output.is_json_mode:
            output.print_json({"name": name, "status": "logged_out"})
        else:
            output.print_success(f"Removed OAuth credentials for: {name}")
            
    except ImportError as e:
        output.print_error(f"MCP auth modules not available: {e}")
        raise typer.Exit(1)
    except Exception as e:
        output.print_error(f"Logout failed: {e}")
        raise typer.Exit(1)


def _run_host_command(command: str, ctx: typer.Context) -> None:
    from praisonai_mcp.mcp_server.cli import handle_mcp_command

    raise typer.Exit(handle_mcp_command([command, *ctx.args]))


@app.command("serve", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_serve_host(ctx: typer.Context) -> None:
    """Start the PraisonAI MCP server host (stdio or http-stream)."""
    _run_host_command("serve", ctx)


@app.command("list-tools", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_list_tools_host(ctx: typer.Context) -> None:
    """List tools exposed by the MCP server host."""
    _run_host_command("list-tools", ctx)


@app.command("list-resources", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_list_resources_host(ctx: typer.Context) -> None:
    """List resources exposed by the MCP server host."""
    _run_host_command("list-resources", ctx)


@app.command("list-prompts", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_list_prompts_host(ctx: typer.Context) -> None:
    """List prompts exposed by the MCP server host."""
    _run_host_command("list-prompts", ctx)


@app.command("list-recipes", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_list_recipes_host(ctx: typer.Context) -> None:
    """List recipes that can be served as an MCP server."""
    _run_host_command("list-recipes", ctx)


@app.command("validate-recipe", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_validate_recipe_host(ctx: typer.Context) -> None:
    """Check whether a recipe can be served as an MCP server."""
    _run_host_command("validate-recipe", ctx)


@app.command("inspect-recipe", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_inspect_recipe_host(ctx: typer.Context) -> None:
    """Show the MCP tools, resources and prompts of a recipe."""
    _run_host_command("inspect-recipe", ctx)


@app.command("config-generate", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_config_generate_host(ctx: typer.Context) -> None:
    """Print or write the settings an MCP client needs for this server."""
    _run_host_command("config-generate", ctx)


@app.command("config-generate-recipe", context_settings=_HOST_PASSTHROUGH_HELP)
def mcp_config_generate_recipe_host(ctx: typer.Context) -> None:
    """Print or write the settings an MCP client needs for a recipe server."""
    _run_host_command("config-generate-recipe", ctx)


@app.command("doctor", context_settings=_HOST_EXTRA)
def mcp_doctor_host(ctx: typer.Context) -> None:
    """Check MCP server host health and configuration."""
    _run_host_command("doctor", ctx)


@app.command("serve-recipe", context_settings=_HOST_EXTRA)
def mcp_serve_recipe_host(ctx: typer.Context) -> None:
    """Serve a recipe as an MCP server."""
    _run_host_command("serve-recipe", ctx)


@app.callback(invoke_without_command=True)
def mcp_callback(ctx: typer.Context):
    """Show MCP help or list servers."""
    if ctx.invoked_subcommand is None:
        _require_code()
        mcp_list(json_output=False)
