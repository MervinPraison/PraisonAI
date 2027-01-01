"""
Recipe Core API

Provides the main recipe execution functions.
"""

import contextvars
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

from .models import (
    RecipeResult,
    RecipeEvent,
    RecipeConfig,
    RecipeInfo,
    RecipeStatus,
    ValidationResult,
)
from .exceptions import (
    RecipeError,
    RecipeNotFoundError,
    RecipeDependencyError,
    RecipeExecutionError,
    RecipePolicyError,
    RecipeTimeoutError,
)

logger = logging.getLogger(__name__)


# Default denied tools (dangerous by default)
DEFAULT_DENIED_TOOLS = [
    "shell.exec",
    "shell.run", 
    "shell_tool",
    "file.write",
    "file.delete",
    "fs.write",
    "fs.delete",
    "network.unrestricted",
    "db.write",
    "db.delete",
    "execute_command",
]


def _generate_run_id() -> str:
    """Generate a unique run ID."""
    return f"run-{uuid.uuid4().hex[:12]}"


def _generate_trace_id() -> str:
    """Generate a trace ID for distributed tracing."""
    return uuid.uuid4().hex


def _get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def get_template_search_paths() -> List[Path]:
    """
    Get list of paths to search for recipe templates.
    
    Precedence order:
    1. PRAISONAI_RECIPE_PATH environment variable (colon-separated)
    2. Current working directory ./recipes
    3. User home ~/.praison/recipes
    4. Agent-Recipes package templates (if installed)
    5. Built-in templates
    
    Returns:
        List of Path objects to search for templates
    """
    paths = []
    
    # 1. Environment variable
    env_path = os.environ.get("PRAISONAI_RECIPE_PATH")
    if env_path:
        for p in env_path.split(os.pathsep):
            path = Path(p).expanduser()
            if path.exists():
                paths.append(path)
    
    # 2. Current working directory
    cwd_recipes = Path.cwd() / "recipes"
    if cwd_recipes.exists():
        paths.append(cwd_recipes)
    
    # 3. User home
    home_recipes = Path.home() / ".praison" / "recipes"
    if home_recipes.exists():
        paths.append(home_recipes)
    
    # 4. Agent-Recipes package (lazy import)
    try:
        import agent_recipes
        if hasattr(agent_recipes, 'get_template_path'):
            agent_path = Path(agent_recipes.get_template_path(""))
            if agent_path.parent.exists():
                paths.append(agent_path.parent)
        elif hasattr(agent_recipes, '__file__'):
            agent_templates = Path(agent_recipes.__file__).parent / "templates"
            if agent_templates.exists():
                paths.append(agent_templates)
    except ImportError:
        pass
    
    # 5. Built-in templates (relative to this package)
    builtin = Path(__file__).parent.parent / "templates"
    if builtin.exists():
        paths.append(builtin)
    
    return paths


def reload_registry():
    """
    Reload the recipe registry, clearing any cached templates.
    
    This is useful for hot-reloading recipes during development
    or when using the /admin/reload endpoint.
    """
    global _recipe_cache
    if '_recipe_cache' in globals():
        _recipe_cache.clear()
    
    # Also clear any module-level caches
    import importlib
    try:
        from praisonai import recipe as recipe_module
        importlib.reload(recipe_module)
    except Exception:
        pass


# Recipe cache for performance
_recipe_cache: Dict[str, Any] = {}


def _history_enabled() -> bool:
    """Whether recipe run history persistence is enabled (default: on)."""
    value = os.environ.get("PRAISONAI_RECIPE_HISTORY", "true").strip().lower()
    return value not in ("0", "false", "no", "off")


def _data_policy_of(recipe_config: RecipeConfig) -> Dict[str, Any]:
    policy = getattr(recipe_config, "data_policy", None) or {}
    if not isinstance(policy, dict):
        raise ValueError("data_policy in TEMPLATE.yaml must be a mapping, such as data_policy: {pii: {mode: redact}}")
    return policy


def _load_runtime_policy(options: Dict[str, Any], name: str = "") -> Optional[Any]:
    """Load and validate runtime PolicyPack from ``options['policy']`` / ``options['mode']``.

    Fails closed with :class:`RecipePolicyError` if ``mode`` is unsupported or
    if a specified policy file is missing, unreadable, or malformed.
    """
    mode = options.get("mode")
    if mode is None:
        mode = "dev"
    if not isinstance(mode, str) or mode not in ("dev", "prod"):
        raise RecipePolicyError(
            f"Unsupported execution mode {mode!r}. Expected 'dev' or 'prod'.",
            recipe=name or None,
        )

    policy_opt = options.get("policy")
    if policy_opt is not None:
        from .policy import PolicyError, PolicyPack

        if isinstance(policy_opt, PolicyPack):
            return policy_opt
        if not isinstance(policy_opt, (str, Path)) or not str(policy_opt).strip():
            raise RecipePolicyError(
                f"Invalid policy specification: {policy_opt!r}",
                recipe=name or None,
            )
        try:
            return PolicyPack.load(policy_opt)
        except (PolicyError, OSError, ValueError, TypeError) as e:
            raise RecipePolicyError(
                f"Failed to load policy '{policy_opt}': {e}",
                recipe=name or None,
            ) from e

    if mode == "prod":
        from .policy import get_default_policy
        return get_default_policy("prod")

    return None


def _merge_data_policy(recipe_policy: Dict[str, Any], policy_pack: Any) -> Dict[str, Any]:
    """Merge recipe ``data_policy`` with a runtime :class:`PolicyPack` (strictest wins)."""
    merged = dict(recipe_policy)
    if policy_pack is None:
        return merged

    pack_data = policy_pack.get_data_policy()
    pack_pii = pack_data.get("pii") or {}
    if pack_pii.get("mode") and pack_pii.get("mode") != "allow":
        merged["pii"] = pack_pii
    elif "pii" not in merged and pack_pii:
        merged["pii"] = pack_pii

    if "export_allowed" in pack_data:
        merged["export_allowed"] = bool(merged.get("export_allowed", True)) and bool(
            pack_data["export_allowed"]
        )

    pack_retention = pack_data.get("retention_days")
    recipe_retention = merged.get("retention_days")
    if pack_retention is not None:
        merged["retention_days"] = (
            min(recipe_retention, pack_retention)
            if recipe_retention is not None
            else pack_retention
        )
    return merged


def _is_non_interactive(options: Dict[str, Any], policy_pack: Any = None) -> bool:
    """Whether interactive prompts must be disabled for this run."""
    if options.get("non_interactive", False):
        return True
    if policy_pack is not None:
        mode = options.get("mode") or "dev"
        if policy_pack.get_mode_config(mode).get("allow_interactive_prompts") is False:
            return True
    return False


def _apply_non_interactive(agent: Any) -> None:
    """Set ``PermissionMode.DONT_ASK`` on an agent without loosening ``PLAN``."""
    try:
        from praisonaiagents.permissions import PermissionMode
    except ImportError:
        return
    if getattr(agent, "_permission_mode", None) != PermissionMode.PLAN:
        agent._permission_mode = PermissionMode.DONT_ASK


def _validate_timeout_sec(timeout_sec: Any) -> Optional[float]:
    """Validate optional ``timeout_sec`` option."""
    if timeout_sec is None:
        return None
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)) or timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be a positive number, got {timeout_sec!r}")
    return float(timeout_sec)


def _run_with_timeout(
    fn: Callable[[], Any],
    timeout_sec: Optional[float],
    recipe_name: str,
) -> Any:
    """Run ``fn`` enforcing ``timeout_sec`` when set, raising ``RecipeTimeoutError``."""
    timeout = _validate_timeout_sec(timeout_sec)
    if timeout is None:
        return fn()

    result_box: List[Any] = []
    error_box: List[BaseException] = []
    ctx = contextvars.copy_context()

    def _worker() -> None:
        try:
            result_box.append(ctx.run(fn))
        except BaseException as exc:
            error_box.append(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise RecipeTimeoutError(
            f"Recipe '{recipe_name}' timed out after {timeout_sec}s",
            recipe=recipe_name,
        )
    if error_box:
        raise error_box[0]
    return result_box[0] if result_box else None


def _persist_history(result: RecipeResult, input_data: Any, data_policy: Optional[Dict[str, Any]] = None) -> None:
    """Persist a RecipeResult to run history, as the recipe's data policy says. Never raises."""
    if not _history_enabled():
        return
    try:
        from . import history

        payload = input_data if isinstance(input_data, dict) else {"input": input_data}
        history.store_run(result, input_data=payload or None, data_policy=data_policy)
    except Exception as e:  # pragma: no cover - defensive, must not fail the run
        import logging
        logging.getLogger(__name__).warning(f"Failed to persist recipe run history: {e}")


def run(
    name: str,
    input: Union[str, Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> RecipeResult:
    """
    Run a recipe by name.
    
    Args:
        name: Recipe name or URI (e.g., "support-reply", "github:user/repo/recipe")
        input: Input data (string path or dict)
        config: Optional config overrides
        session_id: Optional session ID for state grouping
        options: Execution options:
            - timeout_sec: Timeout in seconds (default: 300)
            - dry_run: Validate without executing (default: False)
            - verbose: Enable verbose output (default: False)
            - force: Force execution even with missing deps (default: False)
            - offline: Use only cached templates (default: False)
            - mode: Execution mode - "dev" or "prod" (default: "dev")
            - allow_dangerous_tools: Allow dangerous tools (default: False)
            
    Returns:
        RecipeResult with run_id, status, output, metrics, trace
        
    Example:
        >>> from praisonai import recipe
        >>> result = recipe.run("support-reply", input={"ticket_id": "T-123"})
        >>> if result.ok:
        ...     print(result.output["reply"])
    """
    data_policy: Dict[str, Any] = {}
    result = _run_impl(name, input=input, config=config, session_id=session_id, options=options,
                       data_policy=data_policy)
    _persist_history(result, input, data_policy)
    return result


def _run_impl(
    name: str,
    input: Union[str, Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
    data_policy: Optional[Dict[str, Any]] = None,
) -> RecipeResult:
    """Internal recipe execution (history persistence handled by run()).

    ``data_policy`` is filled with that of the recipe, for the history.
    """
    options = options or {}
    config = config or {}
    input = input or {}
    
    # Generate identifiers - use custom trace_name if provided
    run_id = options.get("trace_name") or _generate_run_id()
    trace_id = _generate_trace_id()
    session_id = session_id or f"session-{uuid.uuid4().hex[:8]}"
    
    start_time = time.time()
    
    trace = {
        "run_id": run_id,
        "trace_id": trace_id,
        "session_id": session_id,
    }
    
    # Replay trace (--save): praisonai.replay.record() owns writer + emitter
    # setup and always closes it, including on the early-return paths below.
    import contextlib
    replay_stack = contextlib.ExitStack()
    recording = None
    trace_emitter = None
    if options.get("save_replay", False):
        try:
            from praisonai.replay.recorder import record
            recording = replay_stack.enter_context(
                record(run_id, meta={"recipe": name, "run_id": run_id}, full_content=True)
            )
            trace_emitter = recording.emitter
            print(f"📝 Replay trace enabled: {run_id}")
        except ImportError as e:
            import logging
            logging.debug(f"Replay module not available: {e}")
        except Exception as e:
            import logging
            logging.warning(f"Failed to initialize trace writer: {e}")

    def _replay_failed() -> None:
        if recording is not None:
            recording.status = "failed"

    try:
        # Validate timeout and load runtime policy first so invalid/unreadable
        # policy files fail closed before any execution or dry-run.
        try:
            timeout_sec = _validate_timeout_sec(options.get("timeout_sec"))
        except ValueError as e:
            _replay_failed()
            return RecipeResult(
                run_id=run_id,
                recipe=name,
                version="unknown",
                status=RecipeStatus.VALIDATION_ERROR,
                error=str(e),
                metrics={"duration_sec": time.time() - start_time},
                trace=trace,
            )

        policy_pack = _load_runtime_policy(options, name=name)

        # Load template
        recipe_config = _load_recipe(name, offline=options.get("offline", False))
        
        if recipe_config is None:
            _replay_failed()
            return RecipeResult(
                run_id=run_id,
                recipe=name,
                version="unknown",
                status=RecipeStatus.FAILED,
                error=f"Recipe not found: {name}",
                metrics={"duration_sec": time.time() - start_time},
                trace=trace,
            )
        if data_policy is not None:
            data_policy["pii"] = {"mode": "deny"}  # when it cannot be read, the input is not stored
            policy = _merge_data_policy(_data_policy_of(recipe_config), policy_pack)
            data_policy.clear()
            data_policy.update(policy)
        
        # Check dependencies
        if not options.get("force", False):
            dep_result = _check_dependencies(recipe_config)
            if not dep_result["all_satisfied"]:
                missing = _format_missing_deps(dep_result)
                _replay_failed()
                return RecipeResult(
                    run_id=run_id,
                    recipe=recipe_config.name,
                    version=recipe_config.version,
                    status=RecipeStatus.MISSING_DEPS,
                    error=f"Missing dependencies: {', '.join(missing)}",
                    metrics={"duration_sec": time.time() - start_time},
                    trace=trace,
                )
        
        # Check tool permissions (always run so explicit --policy rules cannot be bypassed)
        if policy_pack is not None:
            policy_error = _check_tool_policy(recipe_config, options, policy_pack=policy_pack)
        else:
            policy_error = _check_tool_policy(recipe_config, options)
        if policy_error:
            _replay_failed()
            return RecipeResult(
                run_id=run_id,
                recipe=recipe_config.name,
                version=recipe_config.version,
                status=RecipeStatus.POLICY_DENIED,
                error=policy_error,
                metrics={"duration_sec": time.time() - start_time},
                trace=trace,
            )
        
        # Dry run mode
        if options.get("dry_run", False):
            return RecipeResult(
                run_id=run_id,
                recipe=recipe_config.name,
                version=recipe_config.version,
                status=RecipeStatus.DRY_RUN,
                output={
                    "plan": "Would execute recipe with provided config",
                    "recipe": recipe_config.name,
                    "config": {**recipe_config.defaults, **config},
                },
                metrics={"duration_sec": time.time() - start_time},
                trace=trace,
            )
        
        # Merge input and config with built-in variables
        # Add built-in template variables that should always be resolved
        builtin_vars = {
            "today": datetime.now().strftime("%B %d, %Y"),  # e.g., "January 24, 2026"
            "date": datetime.now().strftime("%Y-%m-%d"),     # e.g., "2026-01-24"
            "time": datetime.now().strftime("%H:%M:%S"),     # e.g., "14:30:00"
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "year": datetime.now().strftime("%Y"),
            "month": datetime.now().strftime("%B"),
        }
        
        if isinstance(input, str):
            merged_config = {**builtin_vars, **recipe_config.defaults, "input": input, **config}
        else:
            merged_config = {**builtin_vars, **recipe_config.defaults, **input, **config}
        
        # Execute recipe (pass trace_emitter for event tracking)
        exec_kwargs: Dict[str, Any] = {"trace_emitter": trace_emitter}
        if policy_pack is not None:
            exec_kwargs["policy_pack"] = policy_pack
        output = _run_with_timeout(
            lambda: _execute_recipe(
                recipe_config,
                merged_config,
                session_id,
                options,
                **exec_kwargs,
            ),
            timeout_sec,
            recipe_config.name,
        )
        
        duration = time.time() - start_time
        
        # Close the replay trace on success
        replay_stack.close()
        if recording is not None:
            print(f"📝 Replay trace saved: {run_id}")
        
        return RecipeResult(
            run_id=run_id,
            recipe=recipe_config.name,
            version=recipe_config.version,
            status=RecipeStatus.SUCCESS,
            output=output,
            metrics={"duration_sec": round(duration, 2)},
            trace=trace,
        )
        
    except RecipeNotFoundError as e:
        _replay_failed()
        return RecipeResult(
            run_id=run_id,
            recipe=name,
            version="unknown",
            status=RecipeStatus.FAILED,
            error=str(e),
            metrics={"duration_sec": time.time() - start_time},
            trace=trace,
        )
    except RecipeDependencyError as e:
        _replay_failed()
        return RecipeResult(
            run_id=run_id,
            recipe=e.recipe or name,
            version="unknown",
            status=RecipeStatus.MISSING_DEPS,
            error=str(e),
            metrics={"duration_sec": time.time() - start_time},
            trace=trace,
        )
    except RecipePolicyError as e:
        _replay_failed()
        return RecipeResult(
            run_id=run_id,
            recipe=e.recipe or name,
            version="unknown",
            status=RecipeStatus.POLICY_DENIED,
            error=str(e),
            metrics={"duration_sec": time.time() - start_time},
            trace=trace,
        )
    except RecipeTimeoutError as e:
        _replay_failed()
        return RecipeResult(
            run_id=run_id,
            recipe=name,
            version="unknown",
            status=RecipeStatus.TIMEOUT,
            error=str(e),
            metrics={"duration_sec": time.time() - start_time},
            trace=trace,
        )
    except Exception as e:
        _replay_failed()
        return RecipeResult(
            run_id=run_id,
            recipe=name,
            version="unknown",
            status=RecipeStatus.FAILED,
            output=e.details.get("output") if isinstance(e, RecipeExecutionError) else None,
            error=str(e),
            metrics={"duration_sec": time.time() - start_time},
            trace=trace,
        )
    finally:
        replay_stack.close()


def run_stream(
    name: str,
    input: Union[str, Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Iterator[RecipeEvent]:
    """
    Run a recipe with streaming events.
    
    Yields RecipeEvent objects for progress tracking.
    
    Args:
        name: Recipe name or URI
        input: Input data
        config: Optional config overrides
        session_id: Optional session ID
        options: Execution options
        
    Yields:
        RecipeEvent objects with event_type and data
        
    Example:
        >>> for event in recipe.run_stream("transcript-generator", input="audio.mp3"):
        ...     print(f"[{event.event_type}] {event.data}")
    """
    options = options or {}
    config = config or {}
    input = input or {}
    
    run_id = _generate_run_id()
    trace_id = _generate_trace_id()
    session_id = session_id or f"session-{uuid.uuid4().hex[:8]}"
    
    trace = {"run_id": run_id, "trace_id": trace_id, "session_id": session_id}

    recipe_config = None
    stream_data_policy: Optional[Dict[str, Any]] = None

    def _record(recipe_name, version, status, error=None, output=None):
        _persist_history(
            RecipeResult(
                run_id=run_id,
                recipe=recipe_name,
                version=version,
                status=status,
                output=output,
                error=error,
                trace=trace,
            ),
            input,
            stream_data_policy if stream_data_policy is not None else getattr(recipe_config, "data_policy", None),
        )

    # Started event
    yield RecipeEvent(
        event_type="started",
        data={
            "run_id": run_id,
            "recipe": name,
            "trace_id": trace_id,
            "session_id": session_id,
        },
    )
    
    try:
        timeout_sec = _validate_timeout_sec(options.get("timeout_sec"))
        policy_pack = _load_runtime_policy(options, name=name)

        # Load recipe
        yield RecipeEvent(
            event_type="progress",
            data={"step": "loading", "message": f"Loading recipe: {name}"},
        )
        
        recipe_config = _load_recipe(name, offline=options.get("offline", False))
        
        if recipe_config is None:
            _record(name, "unknown", RecipeStatus.FAILED, error=f"Recipe not found: {name}")
            yield RecipeEvent(
                event_type="error",
                data={"code": "not_found", "message": f"Recipe not found: {name}"},
            )
            return
        stream_data_policy = _merge_data_policy(_data_policy_of(recipe_config), policy_pack)
        
        # Check dependencies
        yield RecipeEvent(
            event_type="progress",
            data={"step": "checking_deps", "message": "Checking dependencies"},
        )
        
        if not options.get("force", False):
            dep_result = _check_dependencies(recipe_config)
            if not dep_result["all_satisfied"]:
                missing = _format_missing_deps(dep_result)
                _record(
                    recipe_config.name,
                    recipe_config.version,
                    RecipeStatus.MISSING_DEPS,
                    error=f"Missing dependencies: {', '.join(missing)}",
                )
                yield RecipeEvent(
                    event_type="error",
                    data={
                        "code": "missing_deps",
                        "message": f"Missing dependencies: {', '.join(missing)}",
                        "missing": missing,
                    },
                )
                return

        policy_error = _check_tool_policy(recipe_config, options, policy_pack=policy_pack)
        if policy_error:
            _record(
                recipe_config.name,
                recipe_config.version,
                RecipeStatus.POLICY_DENIED,
                error=policy_error,
            )
            yield RecipeEvent(
                event_type="error",
                data={"code": "policy_denied", "message": policy_error},
            )
            return
        
        # Dry run
        if options.get("dry_run", False):
            _record(recipe_config.name, recipe_config.version, RecipeStatus.DRY_RUN)
            yield RecipeEvent(
                event_type="completed",
                data={
                    "run_id": run_id,
                    "status": RecipeStatus.DRY_RUN,
                    "message": "Dry run completed",
                },
            )
            return
        
        # Execute
        yield RecipeEvent(
            event_type="progress",
            data={"step": "executing", "message": "Executing recipe"},
        )
        
        # Merge config
        if isinstance(input, str):
            merged_config = {**recipe_config.defaults, "input": input, **config}
        else:
            merged_config = {**recipe_config.defaults, **input, **config}
        
        start_time = time.time()
        output = _run_with_timeout(
            lambda: _execute_recipe(
                recipe_config,
                merged_config,
                session_id,
                options,
                policy_pack=policy_pack,
            ),
            timeout_sec,
            recipe_config.name,
        )
        duration = time.time() - start_time
        
        _record(
            recipe_config.name,
            recipe_config.version,
            RecipeStatus.SUCCESS,
            output=output,
        )

        # Output event
        yield RecipeEvent(
            event_type="output",
            data={"output": output},
        )
        
        # Completed event
        yield RecipeEvent(
            event_type="completed",
            data={
                "run_id": run_id,
                "version": recipe_config.version,
                "status": RecipeStatus.SUCCESS,
                "duration_sec": round(duration, 2),
            },
        )
        
    except RecipePolicyError as e:
        _record(e.recipe or name, "unknown", RecipeStatus.POLICY_DENIED, error=str(e))
        yield RecipeEvent(
            event_type="error",
            data={"code": "policy_denied", "message": str(e)},
        )
    except RecipeTimeoutError as e:
        _record(name, "unknown", RecipeStatus.TIMEOUT, error=str(e))
        yield RecipeEvent(
            event_type="error",
            data={"code": "timeout", "message": str(e)},
        )
    except Exception as e:
        output = e.details.get("output") if isinstance(e, RecipeExecutionError) else None
        _record(name, "unknown", RecipeStatus.FAILED, error=str(e), output=output)
        if output is not None:  # what was done before the failure
            yield RecipeEvent(event_type="output", data={"output": output})
        yield RecipeEvent(
            event_type="error",
            data={"code": "execution_error", "message": str(e)},
        )


def validate(name: str, offline: bool = False) -> ValidationResult:
    """
    Validate a recipe and check dependencies.
    
    Args:
        name: Recipe name or URI
        offline: Use only cached templates
        
    Returns:
        ValidationResult with valid status, errors, warnings, dependencies
        
    Example:
        >>> result = recipe.validate("support-reply")
        >>> if result.valid:
        ...     print("Recipe is valid")
        >>> else:
        ...     print(f"Errors: {result.errors}")
    """
    errors = []
    warnings = []
    
    try:
        recipe_config = _load_recipe(name, offline=offline)
        
        if recipe_config is None:
            return ValidationResult(
                valid=False,
                recipe=name,
                version="unknown",
                errors=[f"Recipe not found: {name}"],
            )
        
        # Check dependencies
        dep_result = _check_dependencies(recipe_config)
        
        # Check for missing required deps
        for pkg in dep_result.get("packages", []):
            if not pkg.get("available", False):
                errors.append(f"Missing package: {pkg['name']}")
        
        for env in dep_result.get("env", []):
            if not env.get("available", False):
                errors.append(f"Missing env var: ${env['name']}")
        
        for ext in dep_result.get("external", []):
            if not ext.get("available", False):
                warnings.append(f"Missing external tool: {ext['name']}")
        
        # Check tool policy
        policy_error = _check_tool_policy(recipe_config)
        if policy_error:
            warnings.append(f"Tool policy: {policy_error}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            recipe=recipe_config.name,
            version=recipe_config.version,
            errors=errors,
            warnings=warnings,
            dependencies=dep_result,
        )
        
    except Exception as e:
        return ValidationResult(
            valid=False,
            recipe=name,
            version="unknown",
            errors=[str(e)],
        )


def _get_recipe_discovery():
    """Return a TemplateDiscovery configured with recipe search directories."""
    from praisonai.templates import TemplateDiscovery

    custom_dirs: List[str] = []
    seen = set()
    env_path = os.environ.get("PRAISONAI_RECIPE_PATH")
    if env_path:
        for p in env_path.split(os.pathsep):
            if p:
                expanded = str(Path(p).expanduser())
                if expanded not in seen:
                    seen.add(expanded)
                    custom_dirs.append(expanded)
    for candidate in (Path.cwd() / "recipes", Path.home() / ".praison" / "recipes"):
        resolved = str(candidate)
        if resolved not in seen:
            seen.add(resolved)
            custom_dirs.append(resolved)
    return TemplateDiscovery(custom_dirs=custom_dirs)


def list_recipes(
    source_filter: Optional[str] = None,
    tags: Optional[List[str]] = None,
    offline: bool = False,
) -> List[RecipeInfo]:
    """
    List available recipes.
    
    Args:
        source_filter: Filter by source (local, package, github)
        tags: Filter by tags
        offline: Use only cached templates
        
    Returns:
        List of RecipeInfo objects
        
    Example:
        >>> recipes = recipe.list_recipes(tags=["video"])
        >>> for r in recipes:
        ...     print(f"{r.name}: {r.description}")
    """
    try:
        discovery = _get_recipe_discovery()
        templates = discovery.list_templates(source_filter=source_filter)
        
        recipes = []
        for t in templates:
            # Filter by tags if specified
            if tags:
                template_tags = getattr(t, 'tags', []) or []
                if not any(tag in template_tags for tag in tags):
                    continue
            
            recipes.append(RecipeInfo(
                name=t.name,
                version=getattr(t, 'version', '1.0.0'),
                description=getattr(t, 'description', ''),
                tags=getattr(t, 'tags', []) or [],
                path=str(t.path) if hasattr(t, 'path') else '',
                source=getattr(t, 'source', 'local'),
            ))
        
        return recipes
        
    except Exception:
        return []


def describe(name: str, offline: bool = False) -> Optional[RecipeConfig]:
    """
    Get detailed information about a recipe.
    
    Args:
        name: Recipe name or URI
        offline: Use only cached templates
        
    Returns:
        RecipeConfig with full recipe details, or None if not found
        
    Example:
        >>> info = recipe.describe("support-reply")
        >>> print(f"Required env vars: {info.get_required_env()}")
    """
    return _load_recipe(name, offline=offline)


# --- Internal Functions ---

def _load_recipe(name: str, offline: bool = False) -> Optional[RecipeConfig]:
    """Load a recipe by name or URI or path."""
    # Prevent path traversal vulnerabilities
    if ".." in name:
        logger.error(f"Path traversal is not allowed in recipe name: {name}")
        return None
        
    try:
        from praisonai.templates import TemplateDiscovery, TemplateLoader
        
        # Check if name is an absolute path to a recipe directory
        name_path = Path(name)
        if name_path.is_absolute() and name_path.exists() and name_path.is_dir():
            # Check for agents.yaml or TEMPLATE.yaml in the directory
            agents_yaml = name_path / "agents.yaml"
            template_yaml = name_path / "TEMPLATE.yaml"
            
            if agents_yaml.exists() or template_yaml.exists():
                loader = TemplateLoader(offline=offline)
                template = loader.load(str(name_path))
                
                return RecipeConfig(
                    name=template.name,
                    version=template.version,
                    description=template.description,
                    author=template.author,
                    license=template.license,
                    tags=template.tags,
                    requires=template.requires,
                    tools=template.raw.get("tools", {}),
                    config_schema=template.config_schema,
                    defaults=template.defaults,
                    outputs=template.raw.get("outputs", []),
                    governance=template.raw.get("governance", {}),
                    data_policy=template.raw.get("data_policy", {}),
                    path=str(template.path) if template.path else None,
                    raw=template.raw,
                )
        
        discovery = _get_recipe_discovery()
        discovered = discovery.find_template(name)
        
        if discovered:
            loader = TemplateLoader(offline=offline)
            template = loader.load(str(discovered.path))
            
            return RecipeConfig(
                name=template.name,
                version=template.version,
                description=template.description,
                author=template.author,
                license=template.license,
                tags=template.tags,
                requires=template.requires,
                tools=template.raw.get("tools", {}),
                config_schema=template.config_schema,
                defaults=template.defaults,
                outputs=template.raw.get("outputs", []),
                governance=template.raw.get("governance", {}),
                data_policy=template.raw.get("data_policy", {}),
                path=str(template.path) if template.path else None,
                raw=template.raw,
            )
        
        # Try loading directly as URI
        loader = TemplateLoader(offline=offline)
        try:
            template = loader.load(name)
            return RecipeConfig(
                name=template.name,
                version=template.version,
                description=template.description,
                author=template.author,
                license=template.license,
                tags=template.tags,
                requires=template.requires,
                tools=template.raw.get("tools", {}),
                config_schema=template.config_schema,
                defaults=template.defaults,
                outputs=template.raw.get("outputs", []),
                governance=template.raw.get("governance", {}),
                data_policy=template.raw.get("data_policy", {}),
                path=str(template.path) if template.path else None,
                raw=template.raw,
            )
        except Exception as e:
            if name_path.is_dir():
                logger.warning("Recipe '%s' exists but cannot be loaded: %s", name, e)
        
        return None
        
    except Exception as e:
        logger.warning("Recipe '%s' cannot be loaded: %s", name, e)
        return None


def _check_package_installed(package_name: str) -> bool:
    """
    Check if a Python package is installed using importlib.metadata.
    
    This is more reliable than trying to import the package because:
    1. Package names often differ from import names (e.g., tavily-python -> tavily)
    2. importlib.metadata checks the actual installed packages
    3. No side effects from importing modules
    
    Args:
        package_name: The pip package name (e.g., 'tavily-python', 'pillow')
        
    Returns:
        True if package is installed, False otherwise
    """
    try:
        from importlib.metadata import distributions
        
        # Normalize package name for comparison (pip normalizes - and _ and case)
        normalized = package_name.lower().replace("-", "_").replace(".", "_")
        
        for dist in distributions():
            dist_name = dist.metadata.get("Name", "").lower().replace("-", "_").replace(".", "_")
            if dist_name == normalized:
                return True
        
        return False
    except Exception:
        # Fallback: try to import with common name transformations
        try:
            import_name = package_name.replace("-", "_")
            __import__(import_name)
            return True
        except ImportError:
            return False


def _check_dependencies(recipe_config: RecipeConfig) -> Dict[str, Any]:
    """Check if recipe dependencies are satisfied."""
    result = {
        "all_satisfied": True,
        "packages": [],
        "env": [],
        "tools": [],
        "external": [],
    }
    
    # Check Python packages
    for pkg in recipe_config.get_required_packages():
        available = _check_package_installed(pkg)
        result["packages"].append({"name": pkg, "available": available})
        if not available:
            result["all_satisfied"] = False
    
    # Check environment variables
    for env_var in recipe_config.get_required_env():
        available = env_var in os.environ
        result["env"].append({"name": env_var, "available": available})
        if not available:
            result["all_satisfied"] = False
    
    # Check external tools
    import shutil
    for ext in recipe_config.get_external_deps():
        ext_name = ext.get("name", ext) if isinstance(ext, dict) else ext
        available = shutil.which(ext_name) is not None
        result["external"].append({"name": ext_name, "available": available})
        # External tools are warnings, not errors
    
    return result


def _format_missing_deps(dep_result: Dict[str, Any]) -> List[str]:
    """Format missing dependencies as a list of strings."""
    missing = []
    
    for pkg in dep_result.get("packages", []):
        if not pkg.get("available", False):
            missing.append(pkg["name"])
    
    for env in dep_result.get("env", []):
        if not env.get("available", False):
            missing.append(f"${env['name']}")
    
    return missing


def _load_yaml_file(path: Path) -> Dict[str, Any]:
    """Load a YAML file if it exists."""
    if not path.exists():
        return {}
    try:
        import yaml
        from praisonaiagents.utils.text_file import open_text
        with open_text(path) as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _collect_workflow_declared_tools(recipe_config: RecipeConfig) -> set:
    """Union tools from requires, workflow agents and tasks, and approve lists."""
    tools: set = set(recipe_config.get_required_tools())
    if not recipe_config.path:
        return tools
    from praisonaiagents.tools.path_safety import resolve_within_root

    base = Path(recipe_config.path)
    workflow_raw = recipe_config.raw.get("workflow", "workflow.yaml")
    agents_raw = recipe_config.raw.get("agents", "agents.yaml")
    workflow_file = workflow_raw if isinstance(workflow_raw, str) else "workflow.yaml"
    agents_file = agents_raw if isinstance(agents_raw, str) else "agents.yaml"
    inline = workflow_raw if isinstance(workflow_raw, dict) else None
    candidate_names = dict.fromkeys((workflow_file, agents_file, "agents.yaml", "workflow.yaml"))
    files = []
    for rel in candidate_names:
        resolved = resolve_within_root(rel, str(base))
        if resolved is not None:
            files.append(_load_yaml_file(Path(resolved)))
    for data in (inline, *files):
        if not data:
            continue
        approve = data.get("approve", [])
        if isinstance(approve, str):
            tools.add(approve)
        elif isinstance(approve, list):
            tools.update(str(t) for t in approve)
        tools |= _agent_tool_names(data)
    return tools


def _tool_list(tools: Any) -> list:
    """The ``tools`` of an agent or task as a list; a single name is a list of one."""
    if isinstance(tools, (list, tuple, set, dict)):
        return list(tools)
    return [tools] if tools else []


def _is_single_agent(data: Dict[str, Any]) -> bool:
    """Whether the config runs as one agent, described by its top-level keys."""
    return not ("agents" in data and "tasks" in data) and "steps" not in data


def _agent_tool_names(data: Dict[str, Any]) -> set:
    """Tool names listed by the agents and tasks of a workflow config.

    Agents may be a mapping, a list, the classic ``roles:`` mapping or part of
    a step, and tasks a mapping or a list, inside an agent or beside them; the policy
    check must see the tools of every layout.
    """
    def entries(group: Any) -> list:
        cfgs = group.values() if isinstance(group, dict) else group if isinstance(group, list) else []
        return [cfg for cfg in cfgs if isinstance(cfg, dict)]

    agents = entries(data.get("agents")) + entries(data.get("roles"))
    tasks = [task for owner in (data, *agents) for task in entries(owner.get("tasks"))]
    pending, steps, seen = [data.get("steps")], [], set()
    while pending:  # a step may hold an agent, or further steps
        node = pending.pop()
        if id(node) in seen:  # a YAML alias may lead back to a step around it
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            steps.append(node)
        pending += node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    single = [data] if _is_single_agent(data) else []  # the config is then the agent itself
    return {str(tool) for cfg in (*single, *agents, *tasks, *steps) for tool in _tool_list(cfg.get("tools"))}


def _tool_name_key(name: Any) -> str:
    """A tool name without the differences that tool resolution ignores."""
    return str(name).strip().lower().replace("-", "_")


def _check_tool_policy(
    recipe_config: RecipeConfig,
    options: Optional[Dict[str, Any]] = None,
    workflow_config: Optional[Dict[str, Any]] = None,
    default_denied: Any = tuple(DEFAULT_DENIED_TOOLS),
    policy_pack: Optional[Any] = None,
) -> Optional[str]:
    """Check if recipe uses denied tools. Returns error message or None.

    With ``workflow_config``, the loaded workflow with its variables filled in,
    the tools of its agents and tasks are checked instead of those in the
    recipe's files.
    """
    options = options or {}
    allow_dangerous = bool(options.get("allow_dangerous_tools", False))
    if policy_pack is None and allow_dangerous:
        return None
    allowed = {_tool_name_key(t) for t in recipe_config.get_allowed_tools()}
    denied = {_tool_name_key(t) for t in recipe_config.get_denied_tools()}
    denied_by_default = {_tool_name_key(t) for t in default_denied}

    policy_explicit_denied: set = set()
    policy_allowed: set = set()
    strict_allowed: set = set()
    strict_mode = False
    if policy_pack is not None:
        from .policy import DEFAULT_ALLOWED_TOOLS

        pack_tools_cfg = policy_pack.config.get("tools") or {}
        policy_explicit_denied = {
            _tool_name_key(t) for t in (pack_tools_cfg.get("deny") or [])
        }
        policy_allowed = {_tool_name_key(t) for t in policy_pack.allowed_tools}
        mode = options.get("mode") or "dev"
        mode_cfg = policy_pack.get_mode_config(mode)
        strict_mode = bool(mode_cfg.get("strict_tool_enforcement", mode == "prod"))
        if strict_mode:
            strict_allowed = policy_allowed | {_tool_name_key(t) for t in DEFAULT_ALLOWED_TOOLS}

    if workflow_config is None:
        declared = _collect_workflow_declared_tools(recipe_config)
    else:
        declared = _agent_tool_names(workflow_config)
    
    effective_allowed = allowed | policy_allowed
    for tool in declared:
        # Every tool this name can resolve to, as in ToolResolver: also with
        # another case or dash, or as the short form of `name_tool` / `nameTool`.
        key = _tool_name_key(tool)
        names = {key, f"{key}_tool", f"{key}tool"}
        if policy_pack is not None and (names & policy_explicit_denied):
            return f"Tool '{tool}' is denied by policy '{policy_pack.name}'."
        if not allow_dangerous:
            if (refused := names & denied_by_default) and key not in effective_allowed and not refused <= effective_allowed:
                return f"Tool '{tool}' is denied by default. Use allow_dangerous_tools=True to override."
            if names & denied:
                return f"Tool '{tool}' is explicitly denied by recipe policy."
        if strict_mode and key not in strict_allowed and not (names & strict_allowed):
            return f"Tool '{tool}' is not in allowlist for policy '{policy_pack.name}' (strict mode)."
    
    return None


def _execute_recipe(
    recipe_config: RecipeConfig,
    merged_config: Dict[str, Any],
    session_id: str,
    options: Dict[str, Any],
    trace_emitter: Any = None,
    policy_pack: Any = None,
) -> Any:
    """Execute the recipe workflow."""
    try:
        from praisonai.templates import TemplateLoader
        from praisonai.templates.tool_override import create_tool_registry_with_overrides
        
        loader = TemplateLoader()
        
        # Load workflow config
        from praisonai.templates.loader import TemplateConfig as LoaderTemplateConfig
        
        # Create a TemplateConfig compatible with loader
        template_path = Path(recipe_config.path) if recipe_config.path else None
        
        # Determine workflow file - check for configured agents file if workflow not specified
        workflow_raw = recipe_config.raw.get("workflow", "workflow.yaml")
        agents_raw = recipe_config.raw.get("agents", "agents.yaml")

        # Handle case where "workflow" or "agents" is a dict/list (inline definition) vs string (file path)
        workflow_file = workflow_raw if isinstance(workflow_raw, (str, dict)) else "workflow.yaml"
        agents_file = agents_raw if isinstance(agents_raw, str) else "agents.yaml"

        # Resolve paths safely inside the recipe directory and fall back to agents_file when workflow is absent
        if template_path:
            from praisonaiagents.tools.path_safety import resolve_inside
            agents_path = Path(resolve_inside(str(template_path), agents_file))
            if isinstance(workflow_file, str):
                workflow_path = Path(resolve_inside(str(template_path), workflow_file))
                if not workflow_path.exists() and "workflow" not in recipe_config.raw and agents_path.exists():
                    workflow_file = agents_file
        
        loader_config = LoaderTemplateConfig(
            name=recipe_config.name,
            description=recipe_config.description,
            version=recipe_config.version,
            author=recipe_config.author,
            license=recipe_config.license,
            tags=recipe_config.tags,
            requires=recipe_config.requires,
            workflow_file=workflow_file,
            agents_file=agents_file,
            config_schema=recipe_config.config_schema,
            defaults=merged_config,
            skills=recipe_config.raw.get("skills", []),
            cli=recipe_config.raw.get("cli", {}),
            raw=recipe_config.raw,
            path=template_path,
        )
        
        workflow_config = loader.load_workflow_config(loader_config)
        policy_error = _check_tool_policy(
            recipe_config, options, workflow_config, policy_pack=policy_pack
        )
        if policy_error:
            raise RecipePolicyError(policy_error, recipe=recipe_config.name)

        effective_options = {
            **options,
            "non_interactive": _is_non_interactive(options, policy_pack),
        }
        
        # Build tool registry
        tool_registry = create_tool_registry_with_overrides(
            include_defaults=True,
            template_dir=recipe_config.path,
        )
        
        # Execute based on workflow type
        if "agents" in workflow_config and "tasks" in workflow_config:
            return _execute_praisonai_workflow(
                workflow_config, merged_config, tool_registry, effective_options
            )
        elif "steps" in workflow_config:
            # Pass the workflow file path only when it is a real file on disk
            workflow_file_path = (
                template_path / workflow_file
                if template_path and isinstance(workflow_file, str)
                else None
            )
            merged_config["_workflow_file"] = (
                str(workflow_file_path)
                if workflow_file_path and workflow_file_path.is_file()
                else None
            )
            return _execute_steps_workflow(
                workflow_config, merged_config, tool_registry, effective_options
            )
        else:
            # Simple agent execution
            return _execute_simple_agent(
                workflow_config, merged_config, tool_registry, effective_options,
                template_dir=recipe_config.path,
            )
            
    except (RecipeExecutionError, RecipePolicyError):
        raise
    except ImportError as e:
        raise RecipeError(f"Missing dependency for recipe execution: {e}")
    except Exception as e:
        raise RecipeError(f"Recipe execution failed: {e}")


def _checked(output: Any, error: Optional[str]) -> Any:
    """Return ``output``, or raise when the run failed, so it is not reported
    as a success. The error keeps the output for the ``RecipeResult``."""
    if error:
        raise RecipeExecutionError(
            f"Recipe execution failed: {error}", details={"output": output}
        )
    return output


_AGENT_DIRECT_FIELDS = (
    "toolsets",
    "base_url",
    "api_key",
    "auth",
    "memory",
    "knowledge",
    "planning",
    "rules",
    "context",
    "skills",
    "self_improve",
    "learn",
    "run_on",
    "tools_run_on",
    "tool_search",
    "sandbox",
    "retry",
    "reasoning_effort",
)

_TASK_DIRECT_FIELDS = (
    "output_json",
    "output_pydantic",
    "output",
    "async_execution",
    "max_retries",
    "skip_on_failure",
    "retry_delay",
    "on_error",
    "human_input",
    "human_review_prompt",
    "retain_full_context",
    "quality_check",
    "rerun",
    "input_file",
    "images",
    "next_tasks",
    "condition",
    "routing",
    "when",
    "then_task",
    "else_task",
    "output_variable",
    "memory",
    "knowledge",
    "web",
    "reflection",
    "planning",
    "caching",
    "autonomy",
    "config",
    "variables",
    "task_type",
    "is_start",
)


def _build_agent_from_config(
    agent_cfg: Dict[str, Any],
    *,
    tool_registry: Any,
    output_mode: Any,
    workflow_config: Dict[str, Any],
    template_dir: Optional[str] = None,
    default_name: str = "Agent",
    default_role: str = "",
    default_goal: str = "",
    ignore_mapping_tools: bool = False,
) -> tuple:
    """Build a single ``Agent`` from a YAML agent mapping, keeping all supported fields."""
    from praisonaiagents import Agent
    from praisonai._approval_spec import apply_file_approval, attach_file_permissions
    from praisonai.framework_adapters.base import yaml_guardrail
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter
    from praisonai.templates.tool_override import resolve_tools

    raw_tools = agent_cfg.get("tools")
    if ignore_mapping_tools and isinstance(raw_tools, dict):
        listed: list = []
    else:
        listed = _tool_list(raw_tools)

    agent_kwargs: Dict[str, Any] = {
        "name": agent_cfg.get("name", default_name),
        "role": agent_cfg.get("role", default_role),
        "goal": agent_cfg.get("goal", default_goal),
        "backstory": agent_cfg.get("backstory", ""),
        "tools": resolve_tools(listed, registry=tool_registry, template_dir=template_dir) or None,
        "llm": agent_cfg.get("llm") if agent_cfg.get("llm") is not None else agent_cfg.get("model"),
        "output": output_mode,
    }
    if agent_cfg.get("instructions") is not None:
        agent_kwargs["instructions"] = agent_cfg["instructions"]

    for field in _AGENT_DIRECT_FIELDS:
        if agent_cfg.get(field) is not None:
            agent_kwargs[field] = agent_cfg[field]

    guardrail = yaml_guardrail(agent_cfg)
    if guardrail not in (None, ""):
        agent_kwargs["guardrails"] = guardrail

    autonomy = PraisonAIAdapter._normalize_autonomy(agent_cfg.get("autonomy"))
    if autonomy is not None:
        agent_kwargs["autonomy"] = autonomy

    # Execution limits (flat YAML keys -> execution=)
    PraisonAIAdapter._translate_execution(agent_cfg, agent_kwargs)
    if agent_cfg.get("allow_code_execution") is not None or agent_cfg.get("code_execution_mode") is not None:
        exec_cfg = agent_kwargs.get("execution")
        if isinstance(exec_cfg, dict):
            exec_dict = dict(exec_cfg)
        elif exec_cfg is None:
            exec_dict = {}
        else:
            import dataclasses
            exec_dict = dataclasses.asdict(exec_cfg) if dataclasses.is_dataclass(exec_cfg) else {}
        if agent_cfg.get("allow_code_execution") is not None:
            exec_dict["code_execution"] = agent_cfg["allow_code_execution"]
        if agent_cfg.get("code_execution_mode") is not None:
            exec_dict["code_mode"] = agent_cfg["code_execution_mode"]
        agent_kwargs["execution"] = exec_dict

    # Caching (flat cache / prompt_caching -> caching=)
    caching = agent_cfg.get("caching")
    if caching is None:
        cache_val = agent_cfg.get("cache")
        prompt_caching = agent_cfg.get("prompt_caching")
        if prompt_caching is not None:
            caching = {
                "enabled": True if cache_val is None else bool(cache_val),
                "prompt_caching": prompt_caching,
            }
        elif cache_val is not None:
            caching = cache_val
    if caching is not None:
        agent_kwargs["caching"] = caching

    # Reflection (flat self_reflect / min_reflect / max_reflect / reflect_llm -> reflection=)
    reflection = agent_cfg.get("reflection")
    if reflection is None:
        self_reflect = agent_cfg.get("self_reflect")
        reflect_opts: Dict[str, Any] = {}
        if agent_cfg.get("reflect_llm") is not None:
            reflect_opts["llm"] = agent_cfg["reflect_llm"]
        if agent_cfg.get("min_reflect") is not None:
            reflect_opts["min_iterations"] = agent_cfg["min_reflect"]
        if agent_cfg.get("max_reflect") is not None:
            reflect_opts["max_iterations"] = agent_cfg["max_reflect"]
        if reflect_opts:
            reflection = False if self_reflect is False else reflect_opts
        elif self_reflect is not None:
            reflection = bool(self_reflect)
    if reflection is not None:
        agent_kwargs["reflection"] = reflection

    # Templates (flat system_template / prompt_template / response_template -> templates=)
    templates_cfg = agent_cfg.get("templates")
    flat_templates = {
        dst: agent_cfg[src]
        for src, dst in (
            ("system_template", "system"),
            ("prompt_template", "prompt"),
            ("response_template", "response"),
        )
        if agent_cfg.get(src) is not None
    }
    if flat_templates:
        templates_cfg = {**(templates_cfg if isinstance(templates_cfg, dict) else {}), **flat_templates}
    if templates_cfg is not None:
        agent_kwargs["templates"] = templates_cfg

    # Web (flat web_search / web_fetch -> web=)
    web_cfg = agent_cfg.get("web")
    if web_cfg is None and (agent_cfg.get("web_search") is not None or agent_cfg.get("web_fetch") is not None):
        web_cfg = {}
        if agent_cfg.get("web_search") is not None:
            web_cfg["search"] = bool(agent_cfg["web_search"])
        if agent_cfg.get("web_fetch") is not None:
            web_cfg["fetch"] = bool(agent_cfg["web_fetch"])
    if web_cfg is not None:
        agent_kwargs["web"] = web_cfg

    # Tool config (tool_config + flat tool_retry_policy / tool_timeout)
    tool_config = dict(agent_cfg["tool_config"]) if isinstance(agent_cfg.get("tool_config"), dict) else agent_cfg.get("tool_config")
    retry = agent_cfg.get("tool_retry_policy")
    if retry is not None:
        from praisonaiagents.config.feature_configs import ExecutionConfig
        from praisonaiagents.config.param_resolver import resolve_execution
        from praisonaiagents.tools.retry import retry_policy_from_yaml
        execution = agent_kwargs.get("execution")
        if execution is not None:
            execution = resolve_execution(execution, ExecutionConfig)
        if tool_config is None:
            tool_config = {}
        if isinstance(tool_config, dict):
            tool_config["retry_policy"] = retry_policy_from_yaml(
                retry, getattr(execution, "max_retry_limit", None)
            )
    tool_timeout = agent_cfg.get("tool_timeout")
    if isinstance(tool_timeout, (int, float)) and not isinstance(tool_timeout, bool) and tool_timeout > 0:
        if tool_config is None:
            tool_config = {}
        if isinstance(tool_config, dict):
            tool_config["timeout"] = tool_timeout
    if tool_config is not None:
        agent_kwargs["tool_config"] = tool_config

    if agent_cfg.get("allow_delegation"):
        agent_kwargs["allow_delegation"] = True

    agent = Agent(**agent_kwargs)
    attach_file_permissions(agent, agent_cfg, workflow_config)
    apply_file_approval(agent, agent_cfg.get("approval"))
    return agent, listed


def _build_agents_team(
    workflow_config: Dict[str, Any],
    tool_registry: Any,
    *,
    agent_output: Callable[[Dict[str, Any]], Any],
    team_output: Any = None,
    template_dir: Optional[str] = None,
    variables: Optional[Dict[str, Any]] = None,
) -> tuple:
    """Build the team of an agents/tasks workflow, for a recipe and a template.

    ``agent_output`` gives an agent's ``output=`` from its config. With
    ``variables``, they are filled into the task descriptions. Returns
    ``(team, tasks)``; the team is not started.
    """
    from praisonaiagents import Task, AgentTeam
    from praisonai.framework_adapters.base import yaml_guardrail
    from praisonai.templates.tool_override import resolve_tools

    def resolve(names: list) -> Optional[list]:
        return resolve_tools(names, registry=tool_registry, template_dir=template_dir) or None

    agents_cfg = workflow_config.get("agents", [])
    if isinstance(agents_cfg, dict):
        # The key is the name of an agent that has none
        agents_cfg = [{"name": k, **cfg} for k, cfg in agents_cfg.items() if isinstance(cfg, dict)]

    agents = []
    agent_map = {}  # name -> (agent, the tools it lists)
    for agent_cfg in agents_cfg:
        agent, listed = _build_agent_from_config(
            agent_cfg,
            tool_registry=tool_registry,
            output_mode=agent_output(agent_cfg),
            workflow_config=workflow_config,
            template_dir=template_dir,
        )
        agents.append((agent, listed))
        agent_map[agent_cfg.get("name") or "Agent"] = agents[-1]

    tasks = []
    pending_contexts = []
    for task_cfg in workflow_config.get("tasks", []):
        agent_name = task_cfg.get("agent")
        if agent_name is not None:
            if agent_name not in agent_map:
                available = ", ".join(repr(k) for k in agent_map) or "none"
                raise ValueError(
                    f"Task {task_cfg.get('name', 'Task')!r} references unknown agent "
                    f"{agent_name!r} (available agents: {available})"
                )
            agent, listed = agent_map[agent_name]
        else:
            agent, listed = agents[0] if agents else (None, [])

        description = task_cfg.get("description", "")
        if variables is not None:
            try:
                description = description.format(**variables)
            except (KeyError, IndexError, ValueError):  # other braces, such as JSON
                pass

        task_kwargs: Dict[str, Any] = {
            "name": task_cfg.get("name", "Task"),
            "description": description,
            "expected_output": task_cfg.get("expected_output", ""),
            "agent": agent,
            # A task gets its agent's tools too: do not offer one of them twice
            "tools": resolve([t for t in _tool_list(task_cfg.get("tools")) if t not in listed]),
        }
        output_file = task_cfg.get("output_file")
        if output_file is not None:
            task_kwargs["output_file"] = output_file
            if task_cfg.get("create_directory") is not None:
                task_kwargs["create_directory"] = bool(task_cfg["create_directory"])
            elif isinstance(output_file, str) and os.path.dirname(output_file):
                task_kwargs["create_directory"] = True
        elif task_cfg.get("create_directory") is not None:
            task_kwargs["create_directory"] = bool(task_cfg["create_directory"])

        task_guardrail = yaml_guardrail(task_cfg)
        if task_guardrail not in (None, ""):
            task_kwargs["guardrails"] = task_guardrail

        for field in _TASK_DIRECT_FIELDS:
            if task_cfg.get(field) is not None:
                task_kwargs[field] = task_cfg[field]

        task = Task(**task_kwargs)
        tasks.append(task)
        raw_ctx = task_cfg.get("depends_on") if task_cfg.get("depends_on") is not None else task_cfg.get("context")
        if raw_ctx is not None:
            pending_contexts.append((task, raw_ctx))

    if pending_contexts:
        task_map = {t.name: t for t in tasks if t.name}
        for task, raw_ctx in pending_contexts:
            items = [raw_ctx] if isinstance(raw_ctx, str) else list(raw_ctx)
            resolved_ctx = []
            for item in items:
                if isinstance(item, str):
                    if item not in task_map:
                        available = ", ".join(repr(k) for k in task_map) or "none"
                        raise ValueError(
                            f"Task {task.name!r} references unknown task "
                            f"{item!r} in context/depends_on (available tasks: {available})"
                        )
                    resolved_ctx.append(task_map[item])
                else:
                    resolved_ctx.append(item)
            task.context = resolved_ctx
            task._depends_on = resolved_ctx

    team = AgentTeam(
        agents=[agent for agent, _ in agents],
        tasks=tasks,
        process=workflow_config.get("process", "sequential"),
        manager_llm=workflow_config.get("manager_llm"),
        output=team_output,
    )
    return team, tasks


def _execute_praisonai_workflow(
    workflow_config: Dict[str, Any],
    config: Dict[str, Any],
    tool_registry: Any,
    options: Dict[str, Any],
) -> Any:
    """Execute a PraisonAI agents/tasks workflow."""
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

    # Use output= instead of verbose= (DRY: same as Workflow)
    output_mode = options.get("output")
    if not output_mode and options.get("verbose"):
        output_mode = "verbose"

    team, tasks = _build_agents_team(
        workflow_config, tool_registry,
        agent_output=lambda _: output_mode, variables=config,
    )
    if options.get("non_interactive", False):
        for agent in getattr(team, "agents", ()) or ():
            _apply_non_interactive(agent)
    output = team.start()
    error = PraisonAIAdapter._run_failure(output, tasks, ())
    if error and isinstance(output, dict):
        if output.get("task_errors"):
            error += f" ({'; '.join(output['task_errors'].values())})"
        # As text: the history, the server and a stream write the output as JSON.
        results = output.get("task_results") or {}
        output = {**output, "task_results": {
            i: getattr(result, "raw", result) for i, result in results.items()
        }}
    return _checked(output, error)


def _input_text(variables: Dict[str, Any]) -> str:
    """The run's input as text: ``--var`` values are, defaults and API values may not be."""
    value = variables.get("input")
    return "" if value is None else str(value)


def _execute_steps_workflow(
    workflow_config: Dict[str, Any],
    config: Dict[str, Any],
    tool_registry: Any,
    options: Dict[str, Any],
) -> Any:
    """
    Execute a steps-based workflow using praisonaiagents Workflow.
    
    This properly executes the workflow with all features:
    - include steps (modular recipes)
    - loop steps (parallel/sequential)
    - output_variable
    - agent & tool resolution (for both file-backed and inline workflows)
    - CLI variable overrides via --var
    """
    from praisonaiagents.workflows import YAMLWorkflowParser
    from praisonai._approval_spec import apply_workflow_approvals
    
    # Get the workflow file path from config if available
    workflow_file = config.get("_workflow_file")
    
    # Extract CLI variable overrides (everything except internal keys)
    extra_vars = {k: v for k, v in config.items() if not k.startswith("_")}
    
    def _enforce_workflow_non_interactive(wf: Any) -> None:
        if not options.get("non_interactive", False):
            return
        if hasattr(wf, "_collect_agents"):
            for agent in wf._collect_agents():
                _apply_non_interactive(agent)
        prev_prepare = getattr(wf, "_prepare_step_agent", None)

        def _prepare(agent: Any, *args: Any, **kwargs: Any) -> None:
            if prev_prepare is not None:
                prev_prepare(agent, *args, **kwargs)
            _apply_non_interactive(agent)

        wf._prepare_step_agent = _prepare

    parser = YAMLWorkflowParser(tool_registry=tool_registry)
    if workflow_file and Path(workflow_file).is_file():
        workflow = parser.parse_file(workflow_file, extra_vars=extra_vars)
    else:
        workflow = parser.parse_dict(workflow_config, extra_vars=extra_vars)
    apply_workflow_approvals(workflow)
    _enforce_workflow_non_interactive(workflow)
    workflow.allow_dangerous_tools = options.get("allow_dangerous_tools", False)
    # The input goes in as the run's input: start() sets ``{{input}}`` from
    # its argument, over a variable of that name.
    output = workflow.start(_input_text(workflow.variables))
    return _checked(output, _workflow_failure(output))


def _workflow_failure(output: Any) -> Optional[str]:
    """Why a steps workflow failed, or ``None`` when it did not."""
    if isinstance(output, dict) and output.get("status") == "failed":
        return output.get("error") or "the workflow failed"
    return None



def _execute_simple_agent(
    workflow_config: Dict[str, Any],
    config: Dict[str, Any],
    tool_registry: Any,
    options: Dict[str, Any],
    template_dir: Optional[str] = None,
) -> Any:
    """Execute a simple single-agent workflow."""
    # Use output= instead of verbose= (DRY: same as Workflow)
    output_mode = options.get("output")
    if not output_mode and options.get("verbose"):
        output_mode = "verbose"
    
    agent, _ = _build_agent_from_config(
        workflow_config,
        tool_registry=tool_registry,
        output_mode=output_mode,
        workflow_config=workflow_config,
        template_dir=template_dir,
        default_name="RecipeAgent",
        default_role="AI Assistant",
        default_goal="Complete the task",
        ignore_mapping_tools=True,
    )
    if options.get("non_interactive", False):
        _apply_non_interactive(agent)
    
    prompt = config.get("input", config.get("prompt", ""))
    if prompt:
        output = agent.chat(prompt)
        return _checked(output, "the agent gave no answer" if output is None else None)
    
    return {"message": "Recipe executed", "config": config}
