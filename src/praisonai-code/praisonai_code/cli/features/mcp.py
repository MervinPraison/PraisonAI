"""
MCP Handler for CLI.

Provides Model Context Protocol server integration.
Usage: praisonai "prompt" --mcp "npx -y @modelcontextprotocol/server-filesystem ."
"""

import os
import shlex
from typing import Any, Dict, List, Optional, Tuple
from .base import FlagHandler

# Executables allowed as MCP server commands from the CLI. This list and the
# flag list below only catch mistakes: the --mcp flag is the operator's own
# input. A project file is untrusted; the config loaders drop the local servers
# it declares unless the operator trusts them (praisonaiagents.mcp.trust).
ALLOWED_MCP_COMMANDS = {
    "npx", "npx.cmd", "npx.exe",
    "node", "node.exe",
    "python", "python3", "python.exe", "python3.exe",
    "uvx", "uvx.exe",
    "uv", "uv.exe",
    "docker", "docker.exe",
    "deno", "deno.exe",
    "bun", "bun.exe",
    "pipx",
}

# Per-executable argument flags that enable arbitrary inline code execution
# and must be rejected to prevent command-injection via MCP command strings.
# For python and node only the arguments up to the program (a script or python's
# "-m") are examined: later ones belong to the server. For deno, bun and
# "node inspect", which take a subcommand, all arguments are examined.
_INLINE_EXEC_ARGS = {
    "python":  {"-c", "--command"},
    "python3": {"-c", "--command"},
    "node":    {"-e", "--eval", "-p", "--print"},
    "deno":    {"-e", "--eval", "eval"},
    "bun":     {"-e", "--eval", "eval"},
}


def _inline_code_option(program: str, args: List[str]) -> Optional[str]:
    """Return the interpreter option in ``args`` that carries code, or ``None``.

    An argument that may be the value of the option before it does not end the
    interpreter's options, so ``node --enable-source-maps server.js -p 3000``
    still reports ``-p``.
    """
    forbidden = _INLINE_EXEC_ARGS.get(program, ())
    is_python = program in ("python", "python3")
    # "node inspect" is a subcommand: options of node can follow it.
    options_end = is_python or (program == "node" and "inspect" not in args)
    previous = ""
    for arg in args:
        if arg in forbidden:
            return arg
        if options_end:
            if arg == "--":
                # The program comes next; an option there is still examined.
                previous = ""
                continue
            if is_python and arg == "-m":
                # Python's -W and -X take the next argument, whatever it is.
                if not (previous.startswith("-") and previous.endswith(("W", "X"))):
                    return None
            elif not arg.startswith("-") and not previous.startswith("-"):
                return None
        previous = arg
    return None


class MCPHandler(FlagHandler):
    """
    Handler for --mcp flag.
    
    Integrates MCP (Model Context Protocol) servers as tools for agents.
    
    Example:
        praisonai "List files" --mcp "npx -y @modelcontextprotocol/server-filesystem ."
        praisonai "Search web" --mcp "npx -y @modelcontextprotocol/server-brave-search" --mcp-env "BRAVE_API_KEY=xxx"
    """
    
    @property
    def feature_name(self) -> str:
        return "mcp"
    
    @property
    def flag_name(self) -> str:
        return "mcp"
    
    @property
    def flag_help(self) -> str:
        return "MCP server command (e.g., 'npx -y @modelcontextprotocol/server-filesystem .')"
    
    def check_dependencies(self) -> Tuple[bool, str]:
        """Check if MCP is available."""
        try:
            import importlib.util
            if importlib.util.find_spec("praisonaiagents") is not None:
                # Check if MCP module is available
                from praisonaiagents import MCP
                if MCP is not None:
                    return True, ""
            return False, "MCP requires praisonaiagents with MCP support"
        except ImportError:
            return False, "praisonaiagents not installed. Install with: pip install praisonaiagents"
    
    @staticmethod
    def _validate_mcp_executable(cmd: str, args: List[str]) -> None:
        """Validate an MCP executable + its args against the security policy.

        Enforces the same rules for every entry point (ad-hoc ``--mcp`` string
        and structured config servers):

        1. the executable basename must be in :data:`ALLOWED_MCP_COMMANDS`;
        2. inline code-execution flags (``python -c``, ``node -e``,
           ``deno eval``, ``bun -e``, ...) are rejected.

        Args:
            cmd: The executable (may include a path).
            args: The argument list passed to the executable.

        Raises:
            ValueError: If the command is not allowed or uses an inline-exec flag.
        """
        basename = os.path.basename(cmd)
        if basename not in ALLOWED_MCP_COMMANDS:
            raise ValueError(
                f"Command '{cmd}' is not in the allowed MCP executables list. "
                f"Allowed: {', '.join(sorted(ALLOWED_MCP_COMMANDS - {c for c in ALLOWED_MCP_COMMANDS if '.' in c}))}"
            )

        # Reject inline-eval flags that allow arbitrary code execution for
        # interpreters (python -c, node -e, deno eval, bun -e, ...).
        base_key = basename.lower()
        for suffix in (".exe", ".cmd"):
            if base_key.endswith(suffix):
                base_key = base_key[: -len(suffix)]
        option = _inline_code_option(base_key, args)
        if option is not None:
            raise ValueError(
                f"Argument '{option}' is not allowed for '{basename}' "
                "(inline code execution is blocked in MCP commands)."
            )

    def parse_mcp_command(self, command: str, env_vars: str = None) -> Tuple[str, List[str], Dict[str, str]]:
        """
        Parse MCP command string into command, args, and environment.
        
        Args:
            command: Full MCP command string
            env_vars: Optional comma-separated environment variables (KEY=value,KEY2=value2)
            
        Returns:
            Tuple of (command, args, env_dict)
            
        Raises:
            ValueError: If the command executable is not in the allowed list.
        """
        # Parse command using shell-like splitting
        parts = shlex.split(command)
        if not parts:
            return "", [], {}
        
        cmd = parts[0]
        args = parts[1:] if len(parts) > 1 else []
        
        # Validate executable against allowlist + reject inline-eval flags.
        self._validate_mcp_executable(cmd, args)
        
        # Parse environment variables
        env = {}
        if env_vars:
            for pair in env_vars.split(','):
                if '=' in pair:
                    key, value = pair.split('=', 1)
                    env[key.strip()] = value.strip()
        
        return cmd, args, env
    
    def create_mcp_tools(self, command: str, env_vars: str = None, timeout: int = 30) -> Any:
        """
        Create MCP tools from command.
        
        Args:
            command: MCP server command
            env_vars: Optional environment variables
            timeout: Connection timeout in seconds
            
        Returns:
            MCP instance or None if unavailable
        """
        available, msg = self.check_dependencies()
        if not available:
            self.print_status(msg, "error")
            return None
        
        from praisonaiagents import MCP
        
        try:
            cmd, args, env = self.parse_mcp_command(command, env_vars)
        except ValueError as e:
            self.print_status(str(e), "error")
            return None
        
        if not cmd:
            self.print_status("Invalid MCP command", "error")
            return None
        
        try:
            mcp = MCP(
                command=cmd,
                args=args,
                env=env if env else None,
                timeout=timeout
            )
            self.print_status(f"🔌 MCP server connected: {cmd}", "success")
            return mcp
        except Exception as e:
            self.print_status(f"Failed to connect to MCP server: {e}", "error")
            return None
    
    def create_mcp_from_server(self, server: Dict[str, Any], timeout: int = 30) -> Any:
        """
        Create an MCP instance from a structured server config dict.

        Supports both local (stdio) servers and remote (URL/HTTP/SSE/WS)
        servers, so the run path can aggregate multiple and remote MCP servers
        declared in project config — not just a single stdio command string.

        Args:
            server: Server config dict. Local servers provide ``command``
                (str or list) plus optional ``args``/``env``. Remote servers
                provide ``url`` (or ``type == "remote"``) plus optional
                ``headers``. A per-server ``timeout`` (milliseconds, per the
                config schema) overrides the default.

        Returns:
            MCP instance or None if unavailable / misconfigured.
        """
        available, msg = self.check_dependencies()
        if not available:
            self.print_status(msg, "error")
            return None

        if not isinstance(server, dict):
            return None
        if server.get("enabled") is False:
            return None

        from praisonaiagents import MCP

        entry = dict(server)
        # ``build_mcp`` reads 1000 or more as milliseconds (the config schema) and
        # less as seconds (what ``mcp import`` saves).
        server_timeout = server.get("timeout")
        if isinstance(server_timeout, (int, float)) and server_timeout > 0:
            timeout = server_timeout
        entry["timeout"] = timeout

        try:
            if not (server.get("type") == "remote" or server.get("url")):
                command, raw_args = server.get("command"), server.get("args") or []
                if isinstance(command, list):
                    parts = [str(p) for p in command]
                elif isinstance(command, str) and command:
                    parts = shlex.split(command)
                else:
                    self.print_status("Local MCP server missing 'command'", "error")
                    return None
                if not parts or not parts[0]:
                    self.print_status("Invalid MCP command", "error")
                    return None
                cmd, args = parts[0], parts[1:] + [str(a) for a in raw_args]
                # Mirror parse_mcp_command: enforce the allowlist AND block inline
                # code-execution flags (python -c, node -e, deno eval, bun -e, ...)
                # so config-declared local servers can't bypass the run-path guard.
                self._validate_mcp_executable(cmd, args)
                env = server.get("env")
                entry.update(command=cmd, args=args,
                             env={str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else None)
            # One shared builder (MCP.from_config): URL check and SSE header rule. ${VAR} is
            # not expanded here: the config loader has already interpolated it.
            from praisonaiagents.mcp.loader import build_mcp
            mcp = build_mcp(entry, name=str(server.get("name") or "server"), cls=MCP)
            self.print_status(f"🔌 MCP server connected: {server.get('url') or entry['command']}", "success")
            return mcp
        except ValueError as e:
            self.print_status(str(e), "error")
            return None
        except Exception as e:
            self.print_status(f"Failed to connect to MCP server: {e}", "error")
            return None

    def apply_to_agent_config(self, config: Dict[str, Any], flag_value: Any) -> Dict[str, Any]:
        """
        Apply MCP configuration to agent config.
        
        Args:
            config: Agent configuration dictionary
            flag_value: MCP command string or dict with command and env
            
        Returns:
            Modified configuration with MCP tools
        """
        if not flag_value:
            return config
        
        # Handle both string and dict formats
        if isinstance(flag_value, str):
            mcp = self.create_mcp_tools(flag_value)
        elif isinstance(flag_value, dict):
            mcp = self.create_mcp_tools(
                flag_value.get('command', ''),
                flag_value.get('env', ''),
                flag_value.get('timeout', 30)
            )
        else:
            return config
        
        if mcp:
            # Add MCP tools to existing tools
            existing_tools = config.get('tools', [])
            if isinstance(existing_tools, list):
                existing_tools.extend(list(mcp))
            else:
                existing_tools = list(mcp)
            config['tools'] = existing_tools
            config['_mcp_instance'] = mcp  # Store for cleanup
        
        return config
    
    def execute(self, command: str = None, env_vars: str = None, **kwargs) -> Any:
        """
        Execute MCP setup.
        
        Args:
            command: MCP server command
            env_vars: Environment variables
            
        Returns:
            MCP instance or None
        """
        if not command:
            self.print_status("No MCP command provided", "error")
            return None
        
        return self.create_mcp_tools(command, env_vars)
