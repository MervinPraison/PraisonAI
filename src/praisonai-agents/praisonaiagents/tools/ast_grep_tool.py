"""
AST-Grep Tool for PraisonAI Agents.

Provides AST-based structural code search and rewrite capabilities
using the ast-grep (sg) CLI tool. Gracefully handles cases where
ast-grep is not installed.

Features:
- Structural code search using AST patterns
- Structural code rewrite (dry-run by default)
- YAML rule scanning
- Graceful fallback when not installed
- Zero performance impact when not used (lazy loading)

Installation:
    pip install ast-grep-cli

Usage:
    from praisonaiagents import Agent
    from praisonaiagents.tools import ast_grep_search
    
    agent = Agent(
        name="coder",
        tools=[ast_grep_search],
    )
"""

import json
import os
import shutil
import subprocess
from praisonaiagents._logging import get_logger
from typing import Optional, List

from ..approval import require_approval
from .path_safety import may_read, read_filter, resolve_within_root, skip_globs, with_skipped_note

logger = get_logger(__name__)

# Availability cache for performance (checked once per process)
_availability_cache: Optional[bool] = None

# Bound the output returned to the model. ast-grep can emit millions of chars
# against a large tree; without a cap that floods the context window.
_MAX_OUTPUT_SIZE = 10000


def _workspace_spill_dir() -> Optional[str]:
    """Directory for overflow artifacts the agent can actually retrieve.

    The pointer emitted by :func:`bounded_with_pointer` tells the model to
    ``read_file``/``grep`` the artifact, but those tools reject paths outside
    the workspace. When the caller has not pinned an explicit
    ``PRAISONAI_TOOL_OUTPUT_DIR`` (which they own), spill into a workspace-local
    directory so the advertised retrieval path is reachable. Returns ``None`` to
    defer to ``_output_overflow``'s own resolution when the env var is set.
    """
    if os.environ.get("PRAISONAI_TOOL_OUTPUT_DIR"):
        return None
    workspace = resolve_within_root(".")
    if workspace is None:
        return None
    return os.path.join(workspace, ".praisonai_tool_output")


def _bound_output(output: str, kind: str) -> str:
    """Cap over-budget output, spilling the full buffer to a retrievable file.

    No-op with zero overhead when ``output`` fits inside ``_MAX_OUTPUT_SIZE``.
    """
    if len(output) <= _MAX_OUTPUT_SIZE:
        return output
    from ._output_overflow import spill, bounded_with_pointer
    path = spill(output, kind, spill_dir=_workspace_spill_dir())
    return bounded_with_pointer(output, _MAX_OUTPUT_SIZE, path)


def _exclude_unreadable(cmd: List[str], path: str) -> int:
    """Make *cmd* leave out the files under *path* that read rules cover; return their number."""
    def _files():
        for folder, dirs, names in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith(".")]  # as ast-grep does
            yield from (os.path.join(folder, n) for n in names if not n.startswith("."))

    globs, skipped = skip_globs(_files(), path)
    for glob in globs:
        cmd += ["--globs", glob]
    return skipped


def _run_sg(cmd: List[str], path: str, timeout: int) -> tuple:
    """Run *cmd* on *path*; return the process, the number of files left out and the matches.

    The matches are ``None`` when no read rules apply. Otherwise they are parsed
    from JSON, whatever the caller shows, and each file is checked again: the
    tree may have changed since the files to leave out were listed.
    """
    rules = read_filter.get() is not None
    skipped = _exclude_unreadable(cmd, path)
    if rules and '--json' not in cmd:
        cmd.append('--json')
    # `--` stops flag parsing so a path beginning with '-' is treated as a
    # literal path rather than silently consumed as a flag.
    result = subprocess.run(
        [*cmd, '--', path], capture_output=True, text=True, timeout=timeout)
    if not rules:
        return result, skipped, None
    return result, skipped, [
        m for m in json.loads(result.stdout.strip() or "[]")
        if os.path.isfile(m["file"]) and may_read(m["file"])]


def _matches_as_text(matches: List[dict]) -> str:
    """Render JSON matches as ``file:line:code``, below the diagnostic if a rule found them."""
    lines = []
    for m in matches:
        first = m["range"]["start"]["line"] + 1
        if "ruleId" in m:
            note = f"\n  = {m['note']}" if m.get("note") else ""
            lines.append(f"{m['file']}:{first}: {m.get('severity')}[{m['ruleId']}]: {m.get('message')}{note}")
        lines += [f"{m['file']}:{n}:{code}" for n, code in enumerate(m["lines"].split("\n"), first)]
    return "\n".join(dict.fromkeys(lines))


def is_ast_grep_available() -> bool:
    """Check if ast-grep (sg) CLI is available.
    
    Returns:
        True if sg binary is found in PATH, False otherwise.
        
    Note:
        Result is cached for performance. First call checks PATH,
        subsequent calls return cached result.
    """
    global _availability_cache
    
    if _availability_cache is not None:
        return _availability_cache
    
    # Check if sg binary is in PATH
    sg_path = shutil.which('sg')
    _availability_cache = sg_path is not None
    
    if _availability_cache:
        logger.debug(f"ast-grep found at: {sg_path}")
    else:
        logger.debug("ast-grep (sg) not found in PATH")
    
    return _availability_cache

def _get_not_installed_message() -> str:
    """Get helpful error message when ast-grep is not installed."""
    return (
        "ast-grep is not installed or not available in PATH.\n\n"
        "To install ast-grep, run:\n"
        "  pip install ast-grep-cli\n\n"
        "Or install via npm:\n"
        "  npm install -g @ast-grep/cli\n\n"
        "For more information, visit: https://ast-grep.github.io/"
    )

def ast_grep_search(
    pattern: str,
    lang: str,
    path: str = ".",
    json_output: bool = True,
) -> str:
    """Search code using AST patterns.
    
    Performs structural code search using ast-grep's pattern matching.
    Unlike regex, this understands code structure and won't match
    patterns in comments or strings.
    
    Args:
        pattern: AST pattern to search for. Use $VAR for single nodes,
            $$$ for multiple nodes. Example: "def $FN($$$)" matches
            all Python function definitions.
        lang: Programming language (python, javascript, typescript,
            rust, go, java, c, cpp, etc.)
        path: Directory or file to search in. Defaults to current directory.
        json_output: Whether to return JSON format. Defaults to True.
        
    Returns:
        Search results as JSON string (if json_output=True) or plain text.
        Returns error message if ast-grep is not installed.
        When read rules leave files out, the result says how many; in JSON a
        last entry with an empty ``file`` holds that text.
        
    Example:
        # Find all function definitions
        result = ast_grep_search("def $FN($$$)", lang="python", path="./src")
        
        # Find all console.log calls
        result = ast_grep_search("console.log($$$)", lang="javascript")
        
        # Find all async functions
        result = ast_grep_search("async def $FN($$$)", lang="python")
    """
    if not is_ast_grep_available():
        return _get_not_installed_message()
    
    if not pattern:
        return "Error: Pattern cannot be empty"
    
    safe_path = resolve_within_root(path or ".")
    if safe_path is None:
        return f"Error: path '{path}' is outside the workspace"
    
    try:
        cmd = ['sg', '--pattern', pattern, '--lang', lang]
        
        if json_output:
            cmd.append('--json')
        result, skipped, matches = _run_sg(cmd, safe_path, timeout=60)
        
        if result.returncode != 0 and result.stderr:
            return f"Error: {result.stderr}"
        
        output = result.stdout.strip()
        if matches is not None and json_output:
            if skipped:
                note = with_skipped_note("", skipped).strip()
                matches.append({"file": "", "lines": "", "text": note})
            output, skipped = json.dumps(matches, indent=2, ensure_ascii=False), 0
        elif matches is not None:
            output = _matches_as_text(matches)
        if not output:
            return with_skipped_note("No matches found", skipped)
        
        return with_skipped_note(_bound_output(output, "ast_grep_search"), skipped)
        
    except subprocess.TimeoutExpired:
        return "Error: Search timed out after 60 seconds"
    except subprocess.SubprocessError as e:
        return f"Error executing ast-grep: {e}"
    except Exception as e:
        logger.exception("Unexpected error in ast_grep_search")
        return f"Error: {e}"

@require_approval(risk_level="high")
def ast_grep_rewrite(
    pattern: str,
    replacement: str,
    lang: str,
    path: str = ".",
    dry_run: bool = True,
) -> str:
    """Rewrite code using AST patterns.
    
    Performs structural code transformation using ast-grep's pattern
    matching and rewriting. By default, runs in dry-run mode to show
    what would be changed without modifying files.
    
    Args:
        pattern: AST pattern to match. Use $VAR for single nodes,
            $$$ for multiple nodes.
        replacement: Replacement pattern. Can reference captured
            variables from the pattern.
        lang: Programming language (python, javascript, typescript,
            rust, go, java, c, cpp, etc.)
        path: Directory or file to rewrite. Defaults to current directory.
        dry_run: If True (default), show changes without modifying files.
            Set to False to actually modify files.
            
    Returns:
        Rewrite preview/results as string.
        Returns error message if ast-grep is not installed.
        
    Example:
        # Preview renaming a function (dry run)
        result = ast_grep_rewrite(
            "def old_name($$$)",
            "def new_name($$$)",
            lang="python",
            path="./src"
        )
        
        # Actually apply the rewrite
        result = ast_grep_rewrite(
            "console.log($MSG)",
            "logger.info($MSG)",
            lang="javascript",
            dry_run=False
        )
    """
    if not is_ast_grep_available():
        return _get_not_installed_message()
    
    if not pattern:
        return "Error: Pattern cannot be empty"
    
    if not replacement:
        return "Error: Replacement cannot be empty"
    
    safe_path = resolve_within_root(path or ".")
    if safe_path is None:
        return f"Error: path '{path}' is outside the workspace"
    
    try:
        cmd = [
            'sg', '--pattern', pattern,
            '--rewrite', replacement,
            '--lang', lang,
        ]
        
        if not dry_run:
            cmd.append('--update-all')
        
        # `--` stops flag parsing so a path beginning with '-' is treated as a
        # literal path rather than silently consumed as a flag.
        cmd.append('--')
        cmd.append(safe_path)
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        
        if result.returncode != 0:
            return f"Error: {result.stderr or result.stdout}".strip()
        
        # `sg --update-all` writes its receipt ("Applied N changes") to stderr
        # and leaves stdout empty. Gating stderr on a non-zero exit discarded the
        # only evidence the rewrite happened, so a successful destructive rewrite
        # reported "No changes made" and the agent would retry it.
        output = (result.stdout.strip() or result.stderr.strip())
        if not output:
            if dry_run:
                return "No matches found for rewrite"
            else:
                return "No changes made"
        
        prefix = "[DRY RUN] " if dry_run else ""
        return _bound_output(f"{prefix}{output}", "ast_grep_rewrite")
        
    except subprocess.TimeoutExpired:
        return "Error: Rewrite timed out after 120 seconds"
    except subprocess.SubprocessError as e:
        return f"Error executing ast-grep: {e}"
    except Exception as e:
        logger.exception("Unexpected error in ast_grep_rewrite")
        return f"Error: {e}"

def ast_grep_scan(
    path: str = ".",
    rule_file: Optional[str] = None,
) -> str:
    """Scan code using YAML lint rules.
    
    Runs ast-grep's rule-based scanning to find code patterns
    defined in YAML rule files. Useful for enforcing coding
    standards and finding anti-patterns.
    
    Args:
        path: Directory or file to scan. Defaults to current directory.
        rule_file: Optional path to a specific YAML rule file.
            If not provided, looks for sgconfig.yml in the path.
            
    Returns:
        Scan results as string.
        Returns error message if ast-grep is not installed.
        
    Example:
        # Scan with default rules
        result = ast_grep_scan(path="./src")
        
        # Scan with specific rule file
        result = ast_grep_scan(
            path="./src",
            rule_file="./rules/security.yml"
        )
    """
    if not is_ast_grep_available():
        return _get_not_installed_message()
    
    safe_path = resolve_within_root(path or ".")
    if safe_path is None:
        return f"Error: path '{path}' is outside the workspace"
    
    try:
        cmd = ['sg', 'scan']
        
        if rule_file:
            safe_rule = resolve_within_root(rule_file)
            if safe_rule is None:
                return f"Error: rule_file '{rule_file}' is outside the workspace"
            cmd.extend(['--rule', safe_rule])
        result, skipped, matches = _run_sg(cmd, safe_path, timeout=120)
        
        # scan returns non-zero if issues found, which is expected
        output = result.stdout.strip()
        if result.stderr and not output:
            return f"Error: {result.stderr}"
        if matches is not None:
            output = _matches_as_text(matches)
        
        if not output:
            return with_skipped_note("No issues found", skipped)
        
        return with_skipped_note(_bound_output(output, "ast_grep_scan"), skipped)
        
    except subprocess.TimeoutExpired:
        return "Error: Scan timed out after 120 seconds"
    except subprocess.SubprocessError as e:
        return f"Error executing ast-grep: {e}"
    except Exception as e:
        logger.exception("Unexpected error in ast_grep_scan")
        return f"Error: {e}"

# Convenience function to get all ast-grep tools
def get_ast_grep_tools() -> List:
    """Get all ast-grep tools as a list.
    
    Returns:
        List of ast-grep tool functions.
        
    Example:
        from praisonaiagents import Agent
        from praisonaiagents.tools.ast_grep_tool import get_ast_grep_tools
        
        agent = Agent(
            name="coder",
            tools=get_ast_grep_tools(),
        )
    """
    return [ast_grep_search, ast_grep_rewrite, ast_grep_scan]

__all__ = [
    'is_ast_grep_available',
    'ast_grep_search',
    'ast_grep_rewrite',
    'ast_grep_scan',
    'get_ast_grep_tools',
]
