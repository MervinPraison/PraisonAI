"""Tools for Python code execution and analysis.

Usage:
from praisonaiagents.tools import python_tools
result = python_tools.execute_code("print('Hello, World!')")

or
from praisonaiagents.tools import execute_code, analyze_code, format_code
result = execute_code("print('Hello, World!')")
"""

import logging
import warnings
from typing import Dict, List, Optional, Any
from importlib import util
import io
from contextlib import redirect_stdout, redirect_stderr
import traceback
import subprocess
import tempfile
import os
import json
import sys
from ..approval import require_approval
from ..sandbox.protocols import ResourceLimits

logger = logging.getLogger(__name__)

def _safe_getattr(obj, name, *default):
    """getattr wrapper that blocks private and frame/code introspection names."""
    if type(name) is not str:
        raise AttributeError(
            f"Attribute name must be a plain str, got {type(name).__name__}"
        )
    if name.startswith('_') or name.startswith(_SANDBOX_BLOCKED_PREFIXES):
        raise AttributeError(
            f"Access to private/protected attribute '{name}' is restricted"
        )
    return getattr(obj, name, *default) if default else getattr(obj, name)


# Frame, code, generator, coroutine and traceback attribute families. getattr
# names are built at runtime, so the AST deny-list cannot see them.
_SANDBOX_BLOCKED_PREFIXES = ('f_', 'gi_', 'cr_', 'ag_', 'tb_', 'co_')

_SANDBOX_BLOCKED_ATTRS = frozenset({
    '__subclasses__', '__bases__', '__mro__', '__globals__',
    '__code__', '__class__', '__dict__', '__builtins__',
    '__import__', '__loader__', '__spec__', '__init_subclass__',
    '__set_name__', '__reduce__', '__reduce_ex__',
    '__traceback__', '__qualname__', '__module__',
    '__wrapped__', '__closure__', '__annotations__',
    '__self__',  # C builtins leak real builtins module (GHSA-4mr5-g6f9-cfrh)
    # Frame/code object introspection
    'gi_frame', 'gi_code', 'cr_frame', 'cr_code',
    'ag_frame', 'ag_code', 'tb_frame', 'tb_next',
    'f_globals', 'f_locals', 'f_builtins', 'f_code', 'f_back',
    'gi_yieldfrom', 'cr_await', 'ag_await',
    'co_consts', 'co_names',
    '__getattribute__', '__getattr__', '__setattr__', '__delattr__',
    '__dir__', '__get__', '__set__', '__delete__',
})

_SANDBOX_BLOCKED_CALLS = frozenset({
    'exec', 'eval', 'compile', '__import__',
    'open', 'input', 'breakpoint',
    'setattr', 'delattr', 'dir', 'vars',
    'format', 'format_map',
})


def _validate_code_ast(code: str):
    """Validate code using AST — catches attacks that bypass text checks.

    Returns error message string if dangerous, None if safe.
    """
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None  # let compile() handle syntax errors later

    for node in ast.walk(tree):
        # Block import statements
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return f"Import statements are not allowed"

        # Block attribute access to dangerous dunders
        if isinstance(node, ast.Attribute):
            if node.attr in _SANDBOX_BLOCKED_ATTRS:
                return (
                    f"Access to attribute '{node.attr}' is restricted"
                )

        # Block calls to dangerous builtins (bare name or attribute access)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _SANDBOX_BLOCKED_CALLS:
                return f"Call to '{func.id}' is not allowed"
            if isinstance(func, ast.Attribute) and func.attr in _SANDBOX_BLOCKED_CALLS:
                return f"Call to '{func.attr}' is not allowed"
                
        # Block dangerous constants (strings containing dunders)
        # Fallback for Python 3.7 ast.Str
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(attr in node.value for attr in _SANDBOX_BLOCKED_ATTRS):
                return f"String constant contains restricted attribute name"
        elif type(node).__name__ == 'Str':
            if any(attr in getattr(node, 's', '') for attr in _SANDBOX_BLOCKED_ATTRS):
                return f"String constant contains restricted attribute name"

    return None


def _make_resource_preexec(limits: ResourceLimits):
    """Build a POSIX preexec_fn that applies ResourceLimits via setrlimit.

    Caps address space (memory), process count, open files, file size and
    CPU time in the child process so untrusted code cannot exhaust host
    resources. CPU time is capped in seconds (derived from timeout_seconds)
    so sustained CPU-bound code is stopped by the kernel rather than only by
    the wall-clock timeout. Each RLIMIT_* constant is resolved defensively:
    constants absent on a given POSIX platform, and individual caps the
    platform rejects, are skipped without aborting the launch (the wall-clock
    timeout still applies as a backstop).
    """
    import resource

    def _limit():
        # CPU-time cap in whole seconds; derived from timeout_seconds so the
        # kernel terminates CPU-bound code near the wall-clock budget instead
        # of letting it saturate a core until the parent times out.
        cpu_seconds = max(1, int(limits.timeout_seconds)) if limits.timeout_seconds else 0
        caps = (
            ("RLIMIT_AS", limits.memory_mb, 1024 * 1024),
            ("RLIMIT_NPROC", limits.max_processes, 1),
            ("RLIMIT_NOFILE", limits.max_open_files, 1),
            ("RLIMIT_FSIZE", limits.disk_write_mb, 1024 * 1024),
            ("RLIMIT_CPU", cpu_seconds, 1),
        )
        for res_name, value, scale in caps:
            if not value:
                continue
            res = getattr(resource, res_name, None)
            if res is None:
                continue
            cap = value * scale
            try:
                resource.setrlimit(res, (cap, cap))
            except (ValueError, OSError):
                pass

    return _limit


def _execute_code_sandboxed(
    code: str,
    timeout: int = 30,
    max_output_size: int = 10000,
    limits: Optional[ResourceLimits] = None
) -> Dict[str, Any]:
    """Execute Python code in a subprocess sandbox.
    
    This function runs code in a separate Python subprocess with resource limits
    and restricted environment, providing better isolation than direct exec().
    """
    if limits is None:
        limits = ResourceLimits.minimal()

    ast_error = _validate_code_ast(code)
    if ast_error:
        return {
            'result': None,
            'stdout': '',
            'stderr': f'Security Error: {ast_error}',
            'success': False,
        }

    try:
        # Create temporary file for the code
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            # Create the wrapper code with proper escaping
            # Use repr() to safely embed the user code as a string literal
            wrapper_code = f"""
import sys
import io
import traceback
import json

def safe_execute():
    # Execute user code safely and return results as JSON
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    result = None
    
    try:
        # Redirect output
        sys.stdout = stdout_buffer
        sys.stderr = stderr_buffer
        
        # Get user code
        user_code = {repr(code)}
        
        # Security validation (same AST checks as direct execution)
        import ast
        try:
            tree = ast.parse(user_code)
        except SyntaxError:
            return {{
                "result": None,
                "stdout": "",
                "stderr": "Syntax Error in provided code",
                "success": False
            }}
        
        # Block dangerous patterns
        blocked_attrs = {set(_SANDBOX_BLOCKED_ATTRS)!r}
        blocked_calls = {set(_SANDBOX_BLOCKED_CALLS)!r}
        
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return {{
                    "result": None,
                    "stdout": "",
                    "stderr": "Import statements are not allowed in sandbox mode",
                    "success": False
                }}
            if isinstance(node, ast.Attribute) and node.attr in blocked_attrs:
                return {{
                    "result": None,
                    "stdout": "",
                    "stderr": f"Access to attribute '{{node.attr}}' is restricted",
                    "success": False
                }}
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in blocked_calls:
                    return {{
                        "result": None,
                        "stdout": "",
                        "stderr": f"Call to '{{func.id}}' is not allowed",
                        "success": False
                    }}
                if isinstance(func, ast.Attribute) and func.attr in blocked_calls:
                    return {{
                        "result": None,
                        "stdout": "",
                        "stderr": f"Call to '{{func.attr}}' is not allowed",
                        "success": False
                    }}
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if any(attr in node.value for attr in blocked_attrs):
                    return {{
                        "result": None,
                        "stdout": "",
                        "stderr": "String constant contains restricted attribute name",
                        "success": False
                    }}
            elif type(node).__name__ == 'Str':
                if any(attr in getattr(node, 's', '') for attr in blocked_attrs):
                    return {{
                        "result": None,
                        "stdout": "",
                        "stderr": "String constant contains restricted attribute name",
                        "success": False
                    }}
        
        # Create safe globals
        # Create a safe getattr that blocks dunder access (defense-in-depth)
        def _safe_getattr(obj, name, *default):
            if type(name) is not str:
                raise AttributeError(f"Attribute name must be a plain str, got {{type(name).__name__}}")
            if name.startswith('_') or name.startswith({_SANDBOX_BLOCKED_PREFIXES!r}):
                raise AttributeError(f"Access to attribute '{{name}}' is restricted")
            return getattr(obj, name, *default) if default else getattr(obj, name)
        
        safe_builtins = {{
                'print': print, 'len': len, 'range': range, 'enumerate': enumerate,
                'zip': zip, 'map': map, 'filter': filter, 'sum': sum, 'min': min,
                'max': max, 'abs': abs, 'round': round, 'sorted': sorted,
                'reversed': reversed, 'any': any, 'all': all, 'int': int,
                'float': float, 'str': str, 'bool': bool, 'list': list,
                'tuple': tuple, 'dict': dict, 'set': set, 'pow': pow,
                'divmod': divmod, 'isinstance': isinstance, 'type': type,
                'hasattr': hasattr, 'getattr': _safe_getattr,
                # Exceptions
                'Exception': Exception, 'ValueError': ValueError,
                'TypeError': TypeError, 'KeyError': KeyError,
                'IndexError': IndexError, 'RuntimeError': RuntimeError,
                'AttributeError': AttributeError, 'StopIteration': StopIteration,
                'ZeroDivisionError': ZeroDivisionError, 'OverflowError': OverflowError,
                # Class definition support
                '__build_class__': __builtins__['__build_class__'] if isinstance(__builtins__, dict) else getattr(__builtins__, '__build_class__', None),
        }}
        safe_globals = {{'__builtins__': safe_builtins}}
        
        # Execute user code (use safe_globals as both globals AND locals
        # so function defs can see each other)
        # Split off a trailing expression statement BEFORE executing so it runs
        # exactly once; exec-then-re-eval ran `print(x)` (and any trailing call)
        # twice.
        _last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            _last_expr = tree.body.pop()
        compiled_code = compile(tree, '<string>', 'exec')
        exec(compiled_code, safe_globals)
        
        # Try to get result from last expression
        if _last_expr is not None:
            result = eval(
                compile(ast.Expression(_last_expr.value), '<string>', 'eval'),
                safe_globals
            )
        
        return {{
            "result": str(result) if result is not None else None,
            "stdout": stdout_buffer.getvalue(),
            "stderr": stderr_buffer.getvalue(),
            "success": True
        }}
        
    except Exception as e:
        return {{
            "result": None,
            "stdout": stdout_buffer.getvalue(),
            "stderr": f"Error: {{str(e)}}",
            "success": False
        }}
    finally:
        # Restore stdout/stderr
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__

if __name__ == "__main__":
    result = safe_execute()
    print(json.dumps(result))
"""
            f.write(wrapper_code)
            temp_file = f.name

        # Configure subprocess with resource limits
        env = {}  # Clean environment (no access to parent process env vars)

        # Enforce the computed ResourceLimits in the child process. On POSIX we
        # apply them via setrlimit in a preexec_fn so untrusted code cannot
        # exhaust host memory/CPU/processes/files (see ResourceLimits.minimal()).
        preexec_fn = None
        if os.name == "posix":
            preexec_fn = _make_resource_preexec(limits)
        else:
            logger.warning(
                "Code sandbox: resource limits (memory/CPU/process/file caps) "
                "are only enforced on POSIX; on this platform only the "
                "wall-clock timeout applies."
            )

        # Run subprocess with timeout and resource limits
        process = subprocess.Popen(
            [sys.executable, temp_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            shell=False,  # Security: prevent shell injection
            text=True,
            cwd=tempfile.gettempdir(),  # Run in temp dir, not current dir
            preexec_fn=preexec_fn,
        )
        
        try:
            stdout, stderr = process.communicate(timeout=min(timeout, limits.timeout_seconds))
        except subprocess.TimeoutExpired:
            process.kill()
            return {
                'result': None,
                'stdout': '',
                'stderr': f'Execution timed out after {timeout} seconds',
                'success': False
            }
        
        # Parse result JSON from subprocess
        if process.returncode == 0 and stdout.strip():
            try:
                result_data = json.loads(stdout.strip())
                # Truncate output if too large
                if len(result_data.get('stdout', '')) > max_output_size:
                    tail_size = min(max_output_size // 5, 500)
                    output = result_data['stdout']
                    result_data['stdout'] = output[:max_output_size - tail_size] + f"\\n...[{len(output):,} chars, truncated]...\\n" + output[-tail_size:]
                return result_data
            except json.JSONDecodeError:
                pass
        
        return {
            'result': None,
            'stdout': stdout,
            'stderr': stderr or f'Process exited with code {process.returncode}',
            'success': False
        }
        
    except Exception as e:
        return {
            'result': None,
            'stdout': '',
            'stderr': f'Sandbox execution error: {str(e)}',
            'success': False
        }
    finally:
        # Clean up temporary file
        try:
            if 'temp_file' in locals():
                os.unlink(temp_file)
        except OSError:
            pass


# ──────────────────────────────────────────────────────────────────────
# Standalone execute_code — NO optional deps required (no black/pylint)
# ──────────────────────────────────────────────────────────────────────

@require_approval(risk_level="critical")
def execute_code(
    code: str,
    *legacy: Any,
    timeout: int = 30,
    max_output_size: int = 10000,
    **deprecated: Any,
) -> Dict[str, Any]:
    """Execute Python code in a subprocess sandbox with resource limits.

    Args:
        code: Python code to execute
        timeout: Maximum execution time in seconds (capped by the sandbox limits)
        max_output_size: Maximum output size in characters

    Returns:
        Dictionary with result, stdout, stderr, and success status
    """
    # How code runs is operator configuration (ExecutionConfig.code_mode). This
    # function is also a model tool, so no argument may choose a weaker mode.
    # Older callers passed every parameter positionally, in this order.
    if len(legacy) > 5:
        raise TypeError(f"execute_code() takes at most 6 positional arguments ({len(legacy) + 1} given)")
    given = dict(zip(("globals_dict", "locals_dict", "timeout", "max_output_size", "sandbox_mode"), legacy))
    timeout = given.pop("timeout", timeout)
    max_output_size = given.pop("max_output_size", max_output_size)
    deprecated.update(given)
    unknown = sorted(set(deprecated) - {"globals_dict", "locals_dict", "sandbox_mode"})
    if unknown:
        raise TypeError(f"execute_code() got unexpected keyword argument(s): {unknown}")
    if any(value not in (None, "sandbox") for value in deprecated.values()):
        warnings.warn(
            "execute_code(globals_dict=, locals_dict=, sandbox_mode=) is deprecated and "
            "ignored: the code always runs in the subprocess sandbox. Choose the mode with "
            "ExecutionConfig(code_mode=...).", DeprecationWarning, stacklevel=2)
    return _execute_code_sandboxed(code, timeout, max_output_size)


def _execute_code_in_process(code: str, timeout: int = 30, max_output_size: int = 10000) -> Dict[str, Any]:
    """Run code in this process, for an operator who chose it (``CodeAgent`` with ``sandbox=False``)."""
    return _execute_code_direct(code, timeout=timeout, max_output_size=max_output_size)


# The same "critical" approval as the execute_code tool.
_execute_code_in_process.__name__ = "execute_code"
_execute_code_in_process = require_approval(risk_level="critical")(_execute_code_in_process)


def execute_code_with_tools(
    code: str,
    allowed_tools: Optional[List[str]] = None,
    registry: Optional[Any] = None,
    timeout: int = 30,
    max_output_size: int = 10000,
    bridge: Optional[Any] = None,
    policy_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute model-generated code that may call the agent's registered tools.

    This is the *code-execution-with-tools* (code mode) bridge. By default it
    runs in-process with restricted builtins and injects thin proxies for the
    tools on ``allowed_tools``. Each proxy call resolves against the
    :class:`ToolRegistry`, enforces the allow-list, and passes through the
    existing ``require_approval`` gate. Only the script's stdout /
    last-expression value is returned — intermediate tool results stay out of
    the caller's context.

    When a ``bridge`` implementing :class:`~.tool_proxy.CodeToolBridge` is
    supplied, the code instead runs under that bridge's isolation (e.g. a
    subprocess/Docker sandbox) and its tool calls are serviced in the parent
    over the bridge's transport via :func:`~.tool_proxy.serve_tool_call` — same
    allow-list and approval gate, but with real process isolation. This is the
    opt-in *isolated-and-tool-capable* path; omitting ``bridge`` preserves the
    original in-process behaviour so existing callers are unaffected.

    Args:
        code: Python code to execute. May call allowed tools by bare name
            (e.g. ``fetch(...)``) or via ``tools.fetch(...)``.
        allowed_tools: Explicit per-run allow-list of tool names callable from
            code. Empty/None means no tools are exposed.
        registry: Optional ToolRegistry; defaults to the global registry.
        timeout: Maximum execution time in seconds.
        max_output_size: Maximum output size in characters.
        bridge: Optional :class:`~.tool_proxy.CodeToolBridge` transport. When
            given, the code runs under isolation and reaches tools over the
            bridge instead of in-process.

    Returns:
        Dictionary with result, stdout, stderr, and success status.
    """
    from .tool_proxy import ToolProxy, build_tool_namespace

    allowed = list(allowed_tools or [])
    if "tools" in allowed:
        raise ValueError(
            "'tools' is a reserved name in code mode and cannot be an "
            "allow-listed tool; rename the tool."
        )

    if bridge is not None:
        # Isolated-and-tool-capable path: the bridge runs the code under real
        # isolation and calls back into serve_tool_call (same allow-list +
        # approval gate) for each tool request. Core only defines the contract;
        # the transport is supplied by the caller. The invocation policy
        # (allow-list, registry) and limits are forwarded explicitly so the
        # isolated path is gated by exactly what this caller authorised — never
        # the transport's own defaults, and never a weaker path.
        run_kwargs: Dict[str, Any] = dict(
            allowed_tools=allowed,
            registry=registry,
            timeout=timeout,
            max_output_size=max_output_size,
        )
        # Only forward ``policy_hook`` when set so third-party CodeToolBridge
        # transports whose ``run_code`` predates this keyword remain compatible
        # (the shipped LocalProcessBridge accepts and honours it).
        if policy_hook is not None:
            run_kwargs["policy_hook"] = policy_hook
        return bridge.run_code(code, **run_kwargs)

    injected: Dict[str, Any] = {}
    if allowed:
        injected.update(
            build_tool_namespace(allowed, registry=registry, policy_hook=policy_hook)
        )
        injected["tools"] = ToolProxy(
            allowed, registry=registry, policy_hook=policy_hook
        )

    return _execute_code_direct(
        code,
        globals_dict=injected or None,
        timeout=timeout,
        max_output_size=max_output_size,
    )


def _execute_code_direct(
    code: str,
    globals_dict: Optional[Dict[str, Any]] = None,
    locals_dict: Optional[Dict[str, Any]] = None,
    timeout: int = 30,
    max_output_size: int = 10000,
) -> Dict[str, Any]:
    """Execute Python code directly in current process with restricted builtins.

    This is the legacy execution mode. It uses a 3-layer security sandbox:
      1. AST-based validation (blocks imports, dangerous dunders, eval/exec)
      2. Text-pattern blocklist (defense-in-depth)
      3. Restricted __builtins__ (only safe functions exposed)
    
    WARNING: This still runs in the same process and can access filesystem,
    network, and environment variables. Use sandbox_mode="sandbox" for better security.
    """
    try:
        # Create safe builtins - restricted set of functions
        safe_builtins = {
            # Basic functions
            'print': print,
            'len': len,
            'range': range,
            'enumerate': enumerate,
            'zip': zip,
            'map': map,
            'filter': filter,
            'sum': sum,
            'min': min,
            'max': max,
            'abs': abs,
            'round': round,
            'sorted': sorted,
            'reversed': reversed,
            'any': any,
            'all': all,
            # Type constructors
            'int': int,
            'float': float,
            'str': str,
            'bool': bool,
            'list': list,
            'tuple': tuple,
            'dict': dict,
            'set': set,
            # Math functions
            'pow': pow,
            'divmod': divmod,
            # Exceptions
            'Exception': Exception,
            'ValueError': ValueError,
            'TypeError': TypeError,
            'KeyError': KeyError,
            'IndexError': IndexError,
            'RuntimeError': RuntimeError,
            # Safe introspection (dunder-blocked wrapper)
            'isinstance': isinstance,
            'type': type,
            'hasattr': hasattr,
            'getattr': _safe_getattr,
            # Class definition support
            '__build_class__': __builtins__['__build_class__'] if isinstance(__builtins__, dict) else getattr(__builtins__, '__build_class__', None),
            # Disable dangerous functions
            '__import__': None,
            'eval': None,
            'exec': None,
            'compile': None,
            'open': None,
            'input': None,
            'globals': None,
            'locals': None,
            'vars': None,
        }

        # Set up execution environment with safe builtins
        if globals_dict is None:
            globals_dict = {'__builtins__': safe_builtins}
        else:
            # Override builtins in provided globals
            globals_dict['__builtins__'] = safe_builtins

        if locals_dict is None:
            locals_dict = {}

        # Security check 1: AST-based validation (cannot be bypassed
        # by string concatenation or runtime tricks)
        ast_error = _validate_code_ast(code)
        if ast_error:
            return {
                'result': None,
                'stdout': '',
                'stderr': f'Security Error: {ast_error}',
                'success': False
            }

        # Security check 2: text-based patterns (defense-in-depth)
        dangerous_patterns = [
            '__import__', 'import ', 'from ', 'exec', 'eval',
            'compile', 'open(', 'file(', 'input(', 'raw_input',
            '__subclasses__', '__bases__', '__globals__', '__code__',
            '__class__', '__self__', 'globals(', 'locals(', 'vars('
        ]

        code_lower = code.lower()
        for pattern in dangerous_patterns:
            if pattern.lower() in code_lower:
                return {
                    'result': None,
                    'stdout': '',
                    'stderr': f'Security Error: Code contains restricted pattern: {pattern}',
                    'success': False
                }

        # Capture output
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()

        try:
            # Split off a trailing expression statement BEFORE executing, so
            # it is evaluated exactly once. Executing the whole module and then
            # re-eval'ing the last expression ran it twice: `print(x)` printed
            # twice, and in code mode a trailing `my_tool(...)` called the tool
            # twice (doubling its side effects).
            import ast
            tree = ast.parse(code)
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = tree.body.pop()
            compiled_code = compile(tree, '<string>', 'exec')
            compiled_expr = (
                compile(ast.Expression(last_expr.value), '<string>', 'eval')
                if last_expr is not None else None
            )

            # Execute with output capture
            with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                exec(compiled_code, globals_dict, locals_dict)
                result = (
                    eval(compiled_expr, globals_dict, locals_dict)
                    if compiled_expr is not None else None
                )

            # Get output
            stdout = stdout_buffer.getvalue()
            stderr = stderr_buffer.getvalue()

            # Truncate output if too large (use smart format)
            if len(stdout) > max_output_size:
                tail_size = min(max_output_size // 5, 500)
                stdout = stdout[:max_output_size - tail_size] + f"\n...[{len(stdout):,} chars, showing first/last portions]...\n" + stdout[-tail_size:]
            if len(stderr) > max_output_size:
                tail_size = min(max_output_size // 5, 500)
                stderr = stderr[:max_output_size - tail_size] + f"\n...[{len(stderr):,} chars, showing first/last portions]...\n" + stderr[-tail_size:]

            return {
                'result': result,
                'stdout': stdout,
                'stderr': stderr,
                'success': True
            }

        except Exception as e:
            error_msg = f"Error executing code: {str(e)}"
            logger.error(error_msg)
            return {
                'result': None,
                'stdout': stdout_buffer.getvalue(),
                'stderr': error_msg,
                'success': False
            }

    except Exception as e:
        error_msg = f"Error executing code: {str(e)}"
        logger.error(error_msg)
        return {
            'result': None,
            'stdout': '',
            'stderr': error_msg,
            'success': False
        }


# ──────────────────────────────────────────────────────────────────────
# PythonTools class — requires optional deps (black, pylint, autopep8)
# Only instantiated when analyze_code/format_code/lint_code are needed.
# ──────────────────────────────────────────────────────────────────────

class PythonTools:
    """Tools for Python code analysis, formatting, and linting.

    Requires: pip install black pylint autopep8
    For code execution only, use the standalone execute_code() function.
    """

    def __init__(self):
        """Initialize PythonTools — checks for required packages."""
        self._check_dependencies()

    def _check_dependencies(self):
        """Check if required packages are installed."""
        missing = []
        for package in ['black', 'pylint', 'autopep8']:
            if util.find_spec(package) is None:
                missing.append(package)

        if missing:
            raise ImportError(
                f"Required packages not available. Please install: {', '.join(missing)}\n"
                f"Run: pip install {' '.join(missing)}"
            )

    def analyze_code(
        self,
        code: str
    ) -> Optional[Dict[str, Any]]:
        """Analyze Python code structure and quality.

        Args:
            code: Python code to analyze

        Returns:
            Dictionary with analysis results
        """
        try:
            # Import ast only when needed
            import ast

            # Parse code
            tree = ast.parse(code)

            # Analyze structure
            analysis = {
                'imports': [],
                'functions': [],
                'classes': [],
                'variables': [],
                'complexity': {
                    'lines': len(code.splitlines()),
                    'functions': 0,
                    'classes': 0,
                    'branches': 0
                }
            }

            # Analyze nodes
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for name in node.names:
                        analysis['imports'].append(name.name)
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ''
                    for name in node.names:
                        analysis['imports'].append(f"{module}.{name.name}")
                elif isinstance(node, ast.FunctionDef):
                    analysis['functions'].append({
                        'name': node.name,
                        'args': [
                            arg.arg for arg in node.args.args
                        ],
                        'decorators': [
                            ast.unparse(d) for d in node.decorator_list
                        ]
                    })
                    analysis['complexity']['functions'] += 1
                elif isinstance(node, ast.ClassDef):
                    analysis['classes'].append({
                        'name': node.name,
                        'bases': [
                            ast.unparse(base) for base in node.bases
                        ],
                        'decorators': [
                            ast.unparse(d) for d in node.decorator_list
                        ]
                    })
                    analysis['complexity']['classes'] += 1
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            analysis['variables'].append(target.id)
                elif isinstance(node, (ast.If, ast.While, ast.For)):
                    analysis['complexity']['branches'] += 1

            return analysis
        except Exception as e:
            error_msg = f"Error analyzing code: {str(e)}"
            logger.error(error_msg)
            return None

    def format_code(
        self,
        code: str,
        style: str = 'black',
        line_length: int = 88
    ) -> Optional[str]:
        """Format Python code according to style guide.

        Args:
            code: Python code to format
            style: Formatting style ('black' or 'pep8')
            line_length: Maximum line length

        Returns:
            Formatted code
        """
        package = {'black': 'black', 'pep8': 'autopep8', 'autopep8': 'autopep8'}.get(style)
        if package is None:
            raise ValueError(f"Unknown style {style!r}. Use 'black' or 'pep8'.")
        try:
            if util.find_spec(package) is None:
                error_msg = f"{package} package is not available. Please install it using: pip install {package}"
                logger.error(error_msg)
                return None

            if style == 'black':
                import black
                return black.format_str(
                    code,
                    mode=black.FileMode(
                        line_length=line_length
                    )
                )
            else:  # pep8
                import autopep8
                return autopep8.fix_code(
                    code,
                    options={
                        'max_line_length': line_length
                    }
                )
        except Exception as e:
            error_msg = f"Error formatting code: {str(e)}"
            logger.error(error_msg)
            return None

    def lint_code(
        self,
        code: str
    ) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        """Lint Python code for potential issues.

        lint_code uses its own settings, not the ones of the folder.

        Args:
            code: Python code to lint

        Returns:
            Dictionary with linting results
        """
        try:
            if util.find_spec('pylint') is None:
                error_msg = "pylint package is not available. Please install it using: pip install pylint"
                logger.error(error_msg)
                return None

            # pylint runs in its own process and in a new folder, with an empty
            # settings file, so the result depends only on the given code and the installed packages.
            import site
            start = "from pylint import run_pylint; run_pylint()"
            if site.ENABLE_USER_SITE:  # -I leaves out packages from pip install --user
                start = f"import site; site.addsitedir({site.getusersitepackages()!r}); {start}"
            with tempfile.TemporaryDirectory() as folder:
                for name, text in (("snippet.py", code), ("pylintrc", "")):
                    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                        f.write(text)
                done = subprocess.run(
                    [sys.executable, "-I", "-c", start, "--rcfile=pylintrc",
                     "--output-format=json", "snippet.py"],
                    cwd=folder, env={**os.environ, "PYLINTHOME": folder},
                    capture_output=True, encoding="utf-8", errors="replace", timeout=120,
                )
            if not done.stdout.strip():
                reason = done.stderr.strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
                raise RuntimeError(f"pylint did not run: {reason[0]}")

            # Process results
            results = {
                'errors': [],
                'warnings': [],
                'conventions': []
            }

            for item in json.loads(done.stdout):
                if item['type'] in ['error', 'fatal']:
                    results['errors'].append(item)
                elif item['type'] == 'warning':
                    results['warnings'].append(item)
                else:
                    results['conventions'].append(item)

            return results
        except subprocess.TimeoutExpired as e:
            # Agents run a tool again when its error says "timeout" or "timed out".
            raise RuntimeError("Error linting code: pylint did not finish within 120 seconds") from e
        except Exception as e:
            # An empty report would read as "no problems found".
            raise RuntimeError(f"Error linting code: {e}") from e

    def disassemble_code(
        self,
        code: str
    ) -> Optional[str]:
        """Disassemble Python code to bytecode.

        Args:
            code: Python code to disassemble

        Returns:
            Disassembled bytecode as string
        """
        try:
            # Import dis only when needed
            import dis

            # Compile code
            compiled_code = compile(code, '<string>', 'exec')

            # Capture disassembly
            output = io.StringIO()
            with redirect_stdout(output):
                dis.dis(compiled_code)

            return output.getvalue()
        except Exception as e:
            error_msg = f"Error disassembling code: {str(e)}"
            logger.error(error_msg)
            return None


# Lazy accessors for optional-dep tools (PythonTools requires black/pylint/autopep8)
# execute_code is already a standalone function above — always available.

# ──────────────────────────────────────────────────────────────────────
# Agent-facing code-execution tool factory
# ──────────────────────────────────────────────────────────────────────

def _build_unsafe_execute_code(
    allowed_tools: List[str], timeout: int = 30, registry: Optional[Any] = None,
    policy_hook: Optional[Any] = None,
):
    """Build the in-process ``execute_code`` tool for ``code_mode="unsafe"``.

    ``registry`` scopes which tools the allow-list can resolve. The agent passes
    a registry built from its own granted tools so code-mode cannot reach a
    globally-registered tool (e.g. a plugin entry-point tool) the agent was
    never given; omitting it falls back to the global registry.

    ``policy_hook`` is the agent's PolicyEngine / permission-deny / per-tool
    guardrail gate, applied to every tool call the code makes so code-mode is
    gated identically to the direct tool-call loop (not by approval alone).
    """

    @require_approval(risk_level="critical")
    def execute_code(code: str) -> Dict[str, Any]:
        """Execute Python code in this process and return its output.

        Runs with restricted builtins but WITHOUT process isolation, and the
        agent's allow-listed tools are callable from the code by bare name.

        Args:
            code: Python code to execute.

        Returns:
            Dict with ``result``, ``stdout``, ``stderr`` and ``success``.
        """
        return execute_code_with_tools(
            code, allowed_tools=allowed_tools, timeout=timeout, registry=registry,
            policy_hook=policy_hook,
        )

    return execute_code


def _build_isolated_execute_code(
    allowed_tools: List[str], timeout: int = 30, registry: Optional[Any] = None,
    policy_hook: Optional[Any] = None,
):
    """Build the ``execute_code`` tool for ``code_mode="isolated"``.

    Unlike ``unsafe`` (same process) this runs the model's code in a separate
    process via the shipped :class:`~.tool_proxy.LocalProcessBridge`, while the
    allow-listed tools are still serviced in *this* process under the same
    allow-list + approval gate. ``registry`` scopes which tools the allow-list
    can resolve, exactly as in unsafe mode. Because a bridge is supplied,
    ``timeout`` is enforced as a hard subprocess kill.
    """

    @require_approval(risk_level="critical")
    def execute_code(code: str) -> Dict[str, Any]:
        """Execute Python code in an isolated subprocess and return its output.

        The code runs with real process isolation; the agent's allow-listed
        tools are reachable from the code (by bare name or ``tools.name``) and
        are executed back in the parent under the approval gate. Only stdout /
        the last-expression value returns.

        Args:
            code: Python code to execute.

        Returns:
            Dict with ``result``, ``stdout``, ``stderr`` and ``success``.
        """
        from .tool_proxy import LocalProcessBridge

        return execute_code_with_tools(
            code,
            allowed_tools=allowed_tools,
            timeout=timeout,
            registry=registry,
            bridge=LocalProcessBridge(),
            policy_hook=policy_hook,
        )

    return execute_code


def build_code_execution_tools(
    code_mode: str = "safe",
    allowed_tools: Optional[List[str]] = None,
    timeout: int = 30,
    registry: Optional[Any] = None,
    policy_hook: Optional[Any] = None,
) -> List[Any]:
    """Return the code-execution tools for ``ExecutionConfig(code_execution=True)``.

    This is the production entry point that makes the ``code_execution`` flag
    real. Both modes expose a single tool literally named ``execute_code``, which
    is registered "critical" in :mod:`praisonaiagents.approval.registry`, so the
    tool the model gains is approval-gated by every preset except ``"full"``.

    ``code_mode`` decides what that tool actually does, so the security-shaped
    knob is not decorative:

    * ``"safe"`` (default) — subprocess isolation with resource limits and a
      clean environment (:func:`execute_code`). Tools
      are NOT reachable from the code: they live in the parent process.
    * ``"unsafe"`` — same-process execution with restricted builtins, no
      isolation, and the ``allowed_tools`` allow-list injected as callable
      proxies (each proxy call still passes the approval gate). Because the code
      runs in this process, ``timeout`` is NOT enforced in unsafe mode — a
      runaway loop can block the worker. This is why unsafe mode is opt-in and
      approval-gated "critical"; use ``"safe"`` (subprocess) when the timeout
      must be a hard guarantee.
    * ``"isolated"`` — subprocess isolation (like ``"safe"``) **and** the
      ``allowed_tools`` allow-list reachable from the code. The script runs in a
      separate process; each tool call is marshalled back to this parent and
      serviced under the same allow-list + approval gate (via the shipped
      :class:`~.tool_proxy.LocalProcessBridge`). Only the script's stdout /
      last-expression value returns; intermediate tool results stay out of
      context. This is the safe-and-tool-capable path.

    Args:
        code_mode: ``"safe"``, ``"unsafe"`` or ``"isolated"``.
        allowed_tools: Tool names callable from code; honoured in ``"unsafe"``
            and ``"isolated"`` modes. Empty/None exposes no tools.
        timeout: Per-execution timeout in seconds.

    Returns:
        A one-element list holding the ``execute_code`` tool.
    """
    if code_mode not in ("safe", "unsafe", "isolated"):
        raise ValueError(
            f"Unknown code_mode {code_mode!r}; expected 'safe', 'unsafe' or "
            f"'isolated'."
        )
    if code_mode == "unsafe":
        return [
            _build_unsafe_execute_code(
                list(allowed_tools or []), timeout=timeout, registry=registry,
                policy_hook=policy_hook,
            )
        ]
    if code_mode == "isolated":
        return [
            _build_isolated_execute_code(
                list(allowed_tools or []), timeout=timeout, registry=registry,
                policy_hook=policy_hook,
            )
        ]

    # Safe mode: the model gets a tool that takes only ``code``; the timeout
    # is the caller's, not the model's.
    def execute_code_timed(code: str) -> Dict[str, Any]:
        """Execute Python code in an isolated subprocess and return its output.

        Args:
            code: Python code to execute.

        Returns:
            Dict with ``result``, ``stdout``, ``stderr`` and ``success``.
        """
        return execute_code(code, timeout=timeout)

    execute_code_timed.__name__ = "execute_code"
    return [execute_code_timed]


def _get_python_tools():
    """Lazy-init PythonTools (requires black/pylint/autopep8)."""
    global _python_tools_instance
    if _python_tools_instance is None:
        _python_tools_instance = PythonTools()
    return _python_tools_instance

_python_tools_instance = None

def analyze_code(code: str) -> Optional[Dict[str, Any]]:
    """Analyze Python code structure and quality. Requires: pip install black pylint autopep8"""
    return _get_python_tools().analyze_code(code)

def format_code(code: str, style: str = 'black', line_length: int = 88) -> Optional[str]:
    """Format Python code. Requires: pip install black pylint autopep8"""
    return _get_python_tools().format_code(code, style, line_length)

def lint_code(code: str) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """Lint Python code. Uses its own settings, not the ones of the folder. Requires: pip install black pylint autopep8"""
    return _get_python_tools().lint_code(code)

def disassemble_code(code: str) -> Optional[str]:
    """Disassemble Python code to bytecode. Requires: pip install black pylint autopep8"""
    return _get_python_tools().disassemble_code(code)

if __name__ == "__main__":
    print("\n==================================================")
    print("PythonTools Demonstration")
    print("==================================================\n")

    print("1. Execute Python Code")
    print("------------------------------")
    code = """
def greet(name):
    return f"Hello, {name}!"

result = greet("World")
print(result)
"""
    print("Code to execute:")
    print(code)
    print("\nOutput:")
    result = execute_code(code)
    print(result["stdout"])
    print()

    print("2. Format Python Code")
    print("------------------------------")
    code = """
def messy_function(x,y,   z):
    if x>0:
     return y+z
    else:
     return y-z
"""
    print("Before formatting:")
    print(code)
    print("\nAfter formatting:")
    result = format_code(code)
    print(result)
    print()

    print("3. Lint Python Code")
    print("------------------------------")
    code = """
def bad_function():
    unused_var = 42
    return 'result'
"""
    print("Code to lint:")
    print(code)
    print("\nLinting results:")
    result = lint_code(code)
    print(result)
    print()

    print("4. Execute Code with Variables")
    print("------------------------------")
    code = """
x = 10
y = 20
result = x + y
print(f"The sum of {x} and {y} is {result}")
"""
    print("Code to execute:")
    print(code)
    print("\nOutput:")
    result = execute_code(code)
    print(result["stdout"])
    print()

    print("==================================================")
    print("Demonstration Complete")
    print("==================================================")
