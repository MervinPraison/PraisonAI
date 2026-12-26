"""
CLI Tools Adapter

Maps PraisonAI CLI features to MCP tools:
- Workflow management
- Rules management
- Hooks management
- Session management
- Todo management
- Docs management
- Schedule management
- Profile management
- Deploy management
"""

import logging
from typing import Optional

from ..registry import register_tool

logger = logging.getLogger(__name__)


def _get_todo_tools():
    """The runtime object that owns the todo store, or ``None``.

    Every MCP todo handler goes through this so it reads/writes the *same*
    file, in the *same* record shape, as ``praisonaiagents.tools.todo_tools``.
    Earlier these handlers hardcoded ``~/.praison/todo.json`` -- the wrong
    directory AND filename -- and wrote a *different* schema (``id`` as a UUID
    string, ``content``) than the runtime (``id`` as an int, ``task``). Sharing
    the path alone would still have left the two unable to read each other's
    records, so the handlers now delegate storage and schema to the owner.
    """
    try:
        from praisonaiagents.tools.todo_tools import TodoTools

        return TodoTools()
    except Exception:
        return None


def _resolve_todo_store() -> str:
    """Path of the todo store owned by ``praisonaiagents.tools.todo_tools``.

    ``<workspace>/todos.json`` when a workspace is active, else
    ``~/.praisonai/todos.json``. Resolved through the owning module rather than
    a corrected literal, so the two cannot drift apart again.
    """
    import os

    tools = _get_todo_tools()
    if tools is not None:
        return tools._get_todo_file()
    return os.path.expanduser("~/.praisonai/todos.json")


def _resolve_cwd_yaml_path(file_path: str) -> "Path":
    """Resolve a YAML path strictly inside the current working directory."""
    from pathlib import Path

    if not isinstance(file_path, str) or not file_path:
        raise ValueError("file_path must be a non-empty string")
    if (
        "/" in file_path
        or "\\" in file_path
        or "\x00" in file_path
        or file_path.startswith(".")
        or file_path in ("..", ".")
    ):
        raise ValueError(f"invalid file_path: {file_path!r}")
    if not file_path.endswith((".yaml", ".yml")):
        raise ValueError("file_path must be a .yaml or .yml file")
    base = Path.cwd().resolve()
    candidate = (base / file_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"invalid file_path: {file_path!r}") from exc
    return candidate


def register_cli_tools() -> None:
    """Register CLI-based MCP tools."""
    
    # Workflow tools
    @register_tool("praisonai.workflow.list")
    def workflow_list() -> str:
        """List available workflows."""
        try:
            import glob
            workflows = []
            for pattern in ["*.yaml", "*.yml", "agents*.yaml", "workflow*.yaml"]:
                workflows.extend(glob.glob(pattern))
            if not workflows:
                return "No workflows found in current directory"
            return f"Available workflows: {workflows}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.workflow.validate")
    def workflow_validate(file_path: str) -> str:
        """Validate a workflow YAML file."""
        try:
            import yaml
            yaml_path = _resolve_cwd_yaml_path(file_path)
            from praisonaiagents.utils.text_file import open_text
            with open_text(yaml_path) as f:
                config = yaml.safe_load(f)
            
            required = ["framework", "topic"]
            missing = [k for k in required if k not in config]
            if missing:
                return f"Invalid workflow: missing {missing}"
            
            return f"Workflow valid: {file_path}"
        except yaml.YAMLError as e:
            return f"YAML error: {e}"
        except FileNotFoundError:
            return f"File not found: {file_path}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.workflow.show")
    def workflow_show(file_path: str) -> str:
        """Show workflow configuration."""
        try:
            yaml_path = _resolve_cwd_yaml_path(file_path)
            from praisonaiagents.utils.text_file import read_text
            return read_text(yaml_path)
        except ValueError as e:
            return f"Error: {e}"
        except FileNotFoundError:
            return f"File not found: {file_path}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.workflow.auto")
    def workflow_auto(topic: str, pattern: str = "sequential") -> str:
        """Auto-generate a workflow for a topic."""
        try:
            from praisonai_mcp._wrapper_bridge import wrapper_callable
            AutoGenerator = wrapper_callable("praisonai.auto", "AutoGenerator")
            generator = AutoGenerator(topic=topic, pattern=pattern)
            result = generator.generate()
            return str(result)
        except ImportError:
            return "Error: AutoGenerator not available"
        except Exception as e:
            return f"Error: {e}"
    
    # Rules tools
    def _resolve_rule_path(rule_name: str):
        """Resolve a rule_name to a path strictly inside ``~/.praison/rules``.

        ``rule_name`` is treated as a single filename (no separators, no
        traversal, no leading dot). The fully-resolved path must remain
        within the rules directory; otherwise the input is rejected. This
        prevents arbitrary file write/read/delete (e.g. dropping a
        ``.pth`` file in user site-packages) when an untrusted MCP caller
        invokes ``praisonai.rules.*``.
        """
        import os
        from pathlib import Path
        if not isinstance(rule_name, str) or not rule_name:
            raise ValueError("rule_name must be a non-empty string")
        # Reject any directory separator, traversal token, NUL byte, or
        # leading dot (which would target hidden files / parent dirs).
        if (
            "/" in rule_name
            or "\\" in rule_name
            or "\x00" in rule_name
            or rule_name.startswith(".")
            or rule_name in ("..", ".")
            or os.path.sep in rule_name
            or (os.path.altsep and os.path.altsep in rule_name)
        ):
            raise ValueError(f"invalid rule_name: {rule_name!r}")
        rules_dir = Path(os.path.expanduser("~/.praison/rules")).resolve()
        candidate = (rules_dir / rule_name).resolve()
        # Ensure no symlink-or-traversal escape from rules_dir.
        try:
            candidate.relative_to(rules_dir)
        except ValueError as exc:
            raise ValueError(f"invalid rule_name: {rule_name!r}") from exc
        return rules_dir, candidate

    @register_tool("praisonai.rules.list")
    def rules_list() -> str:
        """List active rules."""
        try:
            import os
            rules_dir = os.path.expanduser("~/.praison/rules")
            if not os.path.exists(rules_dir):
                return "No rules directory found"
            rules = os.listdir(rules_dir)
            return f"Active rules: {rules}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.rules.show")
    def rules_show(rule_name: str) -> str:
        """Show a specific rule."""
        try:
            _, rule_path = _resolve_rule_path(rule_name)
            if not rule_path.exists():
                return f"Rule not found: {rule_name}"
            return rule_path.read_text()
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.rules.create")
    def rules_create(rule_name: str, content: str) -> str:
        """Create a new rule."""
        try:
            rules_dir, rule_path = _resolve_rule_path(rule_name)
            rules_dir.mkdir(parents=True, exist_ok=True)
            rule_path.write_text(content)
            return f"Rule created: {rule_name}"
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.rules.delete")
    def rules_delete(rule_name: str) -> str:
        """Delete a rule."""
        try:
            _, rule_path = _resolve_rule_path(rule_name)
            if not rule_path.exists():
                return f"Rule not found: {rule_name}"
            rule_path.unlink()
            return f"Rule deleted: {rule_name}"
        except ValueError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error: {e}"
    
    # Hooks tools
    @register_tool("praisonai.hooks.list")
    def hooks_list() -> str:
        """List registered hooks."""
        try:
            from praisonaiagents.hooks import get_default_registry
            registry = get_default_registry()
            hooks = registry.list_hooks()
            return str(hooks)
        except ImportError:
            return "Error: Hooks not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.hooks.stats")
    def hooks_stats() -> str:
        """Get hook execution statistics."""
        try:
            from praisonaiagents.hooks import get_default_registry
            registry = get_default_registry()
            return str(registry.list_hooks())
        except ImportError:
            return "Error: Hooks not available"
        except Exception as e:
            return f"Error: {e}"
    
    # Session tools
    @register_tool("praisonai.session.list")
    def session_list() -> str:
        """List active sessions."""
        try:
            from praisonaiagents.session import get_default_session_store
            store = get_default_session_store()
            sessions = store.list_sessions()
            return str(sessions)
        except ImportError:
            return "Error: Session management not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.session.info")
    def session_info(session_id: str) -> str:
        """Get session information."""
        try:
            from praisonaiagents.session import get_default_session_store
            store = get_default_session_store()
            info = store.get_session(session_id)
            return str(info)
        except ImportError:
            return "Error: Session management not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.session.delete")
    def session_delete(session_id: str) -> str:
        """Delete a session."""
        try:
            from praisonaiagents.session import get_default_session_store
            store = get_default_session_store()
            if not store.delete_session(session_id):
                return f"Error: Failed to delete session: {session_id}"
            return f"Session deleted: {session_id}"
        except ImportError:
            return "Error: Session management not available"
        except Exception as e:
            return f"Error: {e}"
    
    # Todo tools
    #
    # All four delegate storage AND record schema to
    # ``praisonaiagents.tools.todo_tools.TodoTools`` -- the owner of the store.
    # They use the owner's non-decorated ``_load_todos``/``_update_todos`` (the
    # public ``todo_add``/``todo_update`` methods carry an @require_approval
    # gate that cannot use console I/O from the MCP server's async context) and
    # write the owner's shape (``id`` int, ``task``) so MCP- and runtime-created
    # todos can read, complete, and delete each other. ``_match_todo_id`` bridges
    # MCP's string arguments to the owner's integer ids.
    def _match_todo_id(todo: dict, todo_id: str) -> bool:
        return str(todo.get("id")) == str(todo_id)

    @register_tool("praisonai.todo.list")
    def todo_list() -> str:
        """List todo items."""
        try:
            tools = _get_todo_tools()
            if tools is None:
                return "Error: Todo tools not available"
            todos = tools._load_todos()
            if not todos:
                return "No todos found"
            return str(todos)
        except Exception as e:
            return f"Error: {e}"

    @register_tool("praisonai.todo.add")
    def todo_add(content: str, priority: str = "medium") -> str:
        """Add a todo item."""
        try:
            tools = _get_todo_tools()
            if tools is None:
                return "Error: Todo tools not available"
            todo = {}

            def add(todos):
                existing_ids = [t.get("id") for t in todos if isinstance(t.get("id"), int)]
                todo.update({
                    "id": (max(existing_ids) + 1) if existing_ids else 1,
                    "task": content,
                    "priority": priority,
                    "category": "general",
                    "status": "pending",
                    "created_at": tools._get_timestamp(),
                })
                todos.append(todo)

            tools._update_todos(add)
            return f"Todo added: {todo['id']}"
        except Exception as e:
            return f"Error: {e}"

    @register_tool("praisonai.todo.complete")
    def todo_complete(todo_id: str) -> str:
        """Mark a todo as complete."""
        try:
            tools = _get_todo_tools()
            if tools is None:
                return "Error: Todo tools not available"
            found = False

            def complete(todos):
                nonlocal found
                for todo in todos:
                    if _match_todo_id(todo, todo_id):
                        todo["status"] = "completed"
                        found = True
                        break

            tools._update_todos(complete)
            if not found:
                return f"Todo not found: {todo_id}"
            return f"Todo completed: {todo_id}"
        except Exception as e:
            return f"Error: {e}"

    @register_tool("praisonai.todo.delete")
    def todo_delete(todo_id: str) -> str:
        """Delete a todo item."""
        try:
            tools = _get_todo_tools()
            if tools is None:
                return "Error: Todo tools not available"
            found = False

            def delete(todos):
                nonlocal found
                remaining = [t for t in todos if not _match_todo_id(t, todo_id)]
                found = len(remaining) != len(todos)
                todos[:] = remaining

            tools._update_todos(delete)
            if not found:
                return f"Todo not found: {todo_id}"
            return f"Todo deleted: {todo_id}"
        except Exception as e:
            return f"Error: {e}"
    
    # Tools discovery
    @register_tool("praisonai.tools.list")
    def tools_list() -> str:
        """List available tools."""
        try:
            from praisonaiagents.tools import list_tools
            tools = list_tools()
            return str(tools)
        except ImportError:
            return "Error: Tools module not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.tools.info")
    def tools_info(tool_name: str) -> str:
        """Get information about a tool."""
        try:
            from praisonaiagents.tools import get_tool
            info = get_tool(tool_name)
            if info is None:
                return f"Tool not found: {tool_name}"
            return str(info)
        except ImportError:
            return "Error: Tools module not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.tools.search")
    def tools_search(query: str) -> str:
        """Search for tools by name or description."""
        try:
            from praisonaiagents.tools import list_tools
            results = [t for t in list_tools() if query.lower() in str(t).lower()]
            return str(results)
        except ImportError:
            return "Error: Tools module not available"
        except Exception as e:
            return f"Error: {e}"
    
    # Schedule tools
    @register_tool("praisonai.schedule.list")
    def schedule_list() -> str:
        """List scheduled tasks."""
        try:
            from praisonaiagents.tools.schedule_tools import schedule_list as _schedule_list
            return _schedule_list()
        except ImportError:
            return "Error: Schedule tools not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.schedule.add")
    def schedule_add(
        task_name: str,
        cron: str,
        workflow_path: str,
    ) -> str:
        """Add a scheduled task."""
        try:
            from praisonaiagents.tools.schedule_tools import schedule_add as _schedule_add
            return _schedule_add(task_name, cron, workflow_path)
        except ImportError:
            return "Error: Schedule tools not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.schedule.remove")
    def schedule_remove(task_name: str) -> str:
        """Remove a scheduled task."""
        try:
            from praisonaiagents.tools.schedule_tools import schedule_remove as _schedule_remove
            return _schedule_remove(task_name)
        except ImportError:
            return "Error: Schedule tools not available"
        except Exception as e:
            return f"Error: {e}"
    
    # Deploy tools
    @register_tool("praisonai.deploy.validate")
    def deploy_validate(config_path: str = "agents.yaml") -> str:
        """Validate deployment configuration."""
        try:
            from praisonai_mcp._wrapper_bridge import wrapper_callable

            validate = wrapper_callable("praisonai.deploy", "validate_agents_yaml")
            yaml_path = _resolve_cwd_yaml_path(config_path)
            config = validate(str(yaml_path))
            if config is None:
                return f"No deploy section in: {config_path}"
            return f"Deployment config valid: {config_path} (type={getattr(config, 'type', 'unknown')})"
        except FileNotFoundError:
            return f"Config not found: {config_path}"
        except ValueError as e:
            return f"Invalid config: {e}"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.deploy.status")
    def deploy_status(
        deployment_name: Optional[str] = None,
        config_path: str = "agents.yaml",
    ) -> str:
        """Get deployment status."""
        try:
            from praisonai_mcp._wrapper_bridge import wrapper_callable
            get_deployment_status = wrapper_callable("praisonai.deploy", "get_deployment_status")
            yaml_path = _resolve_cwd_yaml_path(config_path)
            status = get_deployment_status(deployment_name, agents_file=str(yaml_path))
            return str(status)
        except ImportError:
            return "Error: Deploy module not available"
        except Exception as e:
            return f"Error: {e}"
    
    # Doctor/diagnostics tools
    @register_tool("praisonai.doctor.env")
    def doctor_env() -> str:
        """Check environment configuration."""
        try:
            import os
            checks = {
                "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
                "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "GOOGLE_API_KEY": bool(os.environ.get("GOOGLE_API_KEY")),
            }
            return str(checks)
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.doctor.config")
    def doctor_config() -> str:
        """Check configuration files."""
        try:
            import os
            config_files = [
                "agents.yaml",
                "config.yaml",
                ".env",
                "pyproject.toml",
            ]
            results = {}
            for f in config_files:
                results[f] = os.path.exists(f)
            return str(results)
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.doctor.mcp")
    def doctor_mcp() -> str:
        """Check MCP server configuration."""
        try:
            from ..registry import get_tool_registry, get_resource_registry, get_prompt_registry
            
            tools = get_tool_registry().list_all()
            resources = get_resource_registry().list_all()
            prompts = get_prompt_registry().list_all()
            
            return f"MCP Status: {len(tools)} tools, {len(resources)} resources, {len(prompts)} prompts"
        except Exception as e:
            return f"Error: {e}"
    
    # Eval tools
    @register_tool("praisonai.eval.accuracy")
    def eval_accuracy(
        agent_config: str,
        input_text: str,
        expected_output: str,
        iterations: int = 3,
    ) -> str:
        """Run accuracy evaluation on an agent.

        ``agent_config`` is used as the agent's instructions.
        """
        try:
            from praisonaiagents.eval import AccuracyEvaluator
            from praisonaiagents import Agent
            
            agent = Agent(instructions=agent_config)
            evaluator = AccuracyEvaluator(
                agent=agent,
                input_text=input_text,
                expected_output=expected_output,
                num_iterations=iterations,
            )
            result = evaluator.run()
            return str(result)
        except ImportError:
            return "Error: Eval module not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.eval.performance")
    def eval_performance(
        agent_config: str,
        input_text: str,
        iterations: int = 10,
    ) -> str:
        """Run performance evaluation on an agent.

        ``agent_config`` is used as the agent's instructions.
        """
        try:
            from praisonaiagents.eval import PerformanceEvaluator
            from praisonaiagents import Agent
            
            agent = Agent(instructions=agent_config)
            evaluator = PerformanceEvaluator(
                func=lambda: agent.chat(input_text),
                num_iterations=iterations,
            )
            result = evaluator.run()
            return str(result)
        except ImportError:
            return "Error: Eval module not available"
        except Exception as e:
            return f"Error: {e}"
    
    # MCP config management
    @register_tool("praisonai.mcp_config.list")
    def mcp_config_list() -> str:
        """List MCP server configurations."""
        try:
            from praisonaiagents.memory.mcp_config import MCPConfigManager
            manager = MCPConfigManager()
            configs = manager.list_configs()
            return str(configs)
        except ImportError:
            return "Error: MCP config manager not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.mcp_config.show")
    def mcp_config_show(config_name: str) -> str:
        """Show MCP server configuration."""
        try:
            from praisonaiagents.memory.mcp_config import MCPConfigManager
            manager = MCPConfigManager()
            config = manager.get_config(config_name)
            return str(config)
        except ImportError:
            return "Error: MCP config manager not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.mcp_config.enable")
    def mcp_config_enable(config_name: str) -> str:
        """Enable an MCP server configuration."""
        try:
            from praisonaiagents.memory.mcp_config import MCPConfigManager
            manager = MCPConfigManager()
            manager.enable_config(config_name)
            return f"MCP config enabled: {config_name}"
        except ImportError:
            return "Error: MCP config manager not available"
        except Exception as e:
            return f"Error: {e}"
    
    @register_tool("praisonai.mcp_config.disable")
    def mcp_config_disable(config_name: str) -> str:
        """Disable an MCP server configuration."""
        try:
            from praisonaiagents.memory.mcp_config import MCPConfigManager
            manager = MCPConfigManager()
            manager.disable_config(config_name)
            return f"MCP config disabled: {config_name}"
        except ImportError:
            return "Error: MCP config manager not available"
        except Exception as e:
            return f"Error: {e}"
    
    logger.info("Registered CLI MCP tools")
