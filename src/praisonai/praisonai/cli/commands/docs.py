"""
Docs command group for PraisonAI CLI.

Provides documentation commands including code execution validation.

Usage:
    praisonai docs run                    # Run all Python blocks from docs
    praisonai docs list                   # List discovered code blocks
    praisonai docs run --dry-run          # Extract only, no execution
    praisonai docs cli run-all            # Validate all CLI commands from docs
"""

from datetime import datetime
from pathlib import Path
from typing import Optional, List

import typer

app = typer.Typer(help="Documentation management and code validation")

# CLI subcommand group for validating CLI commands in documentation
cli_app = typer.Typer(help="Validate CLI commands from documentation")
app.add_typer(cli_app, name="cli")


def _get_default_docs_path() -> Path:
    """Get default docs path."""
    candidates = [
        Path.home() / "PraisonAIDocs" / "docs",
        Path("/Users/praison/PraisonAIDocs/docs"),
        Path.cwd() / "docs",
        Path(__file__).parent.parent.parent.parent.parent / "docs",
    ]
    
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    
    return Path.cwd()


def _get_default_report_dir() -> Path:
    """Get default report directory with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path.home() / "Downloads" / "reports" / "docs" / timestamp


@app.command("run")
def docs_run(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory",
    ),
    include: Optional[List[str]] = typer.Option(
        None,
        "--include", "-i",
        help="Include patterns (glob), can be specified multiple times",
    ),
    exclude: Optional[List[str]] = typer.Option(
        None,
        "--exclude", "-e",
        help="Exclude patterns (glob), can be specified multiple times",
    ),
    group: Optional[List[str]] = typer.Option(
        None,
        "--group", "-g",
        help="Run only specific groups (top-level dirs), can be repeated",
    ),
    folder: Optional[List[str]] = typer.Option(
        None,
        "--folder", "-f",
        help="Run only specific folders (nested paths like examples/agent-recipes), can be repeated",
    ),
    exclude_groups: Optional[List[str]] = typer.Option(
        ["js"],
        "--exclude-groups", "-xg",
        help="Exclude specific groups (default: js). Use --exclude-groups '' to include all",
    ),
    languages: str = typer.Option(
        "python",
        "--languages", "-l",
        help="Languages to execute (comma-separated)",
    ),
    timeout: int = typer.Option(
        60,
        "--timeout", "-t",
        help="Per-snippet timeout in seconds",
    ),
    max_snippets: Optional[int] = typer.Option(
        None,
        "--max-snippets",
        help="Maximum snippets to process",
    ),
    fail_fast: bool = typer.Option(
        False,
        "--fail-fast", "-x",
        help="Stop on first failure",
    ),
    mode: str = typer.Option(
        "lenient",
        "--mode", "-m",
        help="Mode: 'lenient' or 'strict' (strict fails on not_run)",
    ),
    no_stream: bool = typer.Option(
        False,
        "--no-stream",
        help="Don't stream output to terminal",
    ),
    report_dir: Optional[Path] = typer.Option(
        None,
        "--report-dir", "-r",
        help="Directory for reports (default: ./reports/docs/<timestamp>)",
    ),
    no_json: bool = typer.Option(
        False,
        "--no-json",
        help="Skip JSON report generation",
    ),
    no_md: bool = typer.Option(
        False,
        "--no-md",
        help="Skip Markdown report generation",
    ),
    no_csv: bool = typer.Option(
        False,
        "--no-csv",
        help="Skip CSV report generation",
    ),
    require_env: Optional[List[str]] = typer.Option(
        None,
        "--require-env",
        help="Required env vars (skip all if missing)",
    ),
    python: Optional[str] = typer.Option(
        None,
        "--python",
        help="Python executable to use (default: current interpreter)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Extract code blocks without executing them",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet", "-q",
        help="Minimal output",
    ),
):
    """
    Run Python code blocks from documentation files.
    
    Extracts code blocks from Mintlify docs, classifies them as runnable,
    executes them, and generates reports (JSON, Markdown, CSV).
    
    Examples:
        praisonai docs run
        praisonai docs run --docs-path /path/to/docs --timeout 120
        praisonai docs run --group models --group tools --max-snippets 10
        praisonai docs run --include "quickstart*" --fail-fast
    """
    # Lazy import to avoid loading at CLI startup
    from praisonai.suite_runner import DocsSource, SuiteExecutor, RunResult
    from praisonai.suite_runner.summary import summary_lines
    
    # Resolve paths
    docs = docs_path or _get_default_docs_path()
    output_dir = report_dir or _get_default_report_dir()
    
    if not docs.exists():
        typer.echo(f"❌ Docs path not found: {docs}")
        raise typer.Exit(2)
    
    # Parse languages
    lang_list = [lang.strip() for lang in languages.split(',') if lang.strip()]
    
    # Create source
    source = DocsSource(
        root=docs,
        languages=lang_list,
        include_patterns=list(include) if include else None,
        exclude_patterns=list(exclude) if exclude else None,
        groups=list(group) if group else None,
        folders=list(folder) if folder else None,
        exclude_groups=list(exclude_groups) if exclude_groups and exclude_groups != [''] else None,
    )
    
    # Discover items
    items = source.discover()
    
    # Create executor
    executor = SuiteExecutor(
        suite="docs",
        source_path=docs,
        timeout=timeout,
        fail_fast=fail_fast,
        stream_output=not no_stream,
        dry_run=dry_run,
        max_items=max_snippets,
        require_env=list(require_env) if require_env else None,
        report_dir=output_dir,
        generate_json=not no_json,
        generate_md=not no_md,
        generate_csv=not no_csv,
        python_executable=python,
        pythonpath_additions=source.get_pythonpath(),
        groups=list(group) if group else None,
    )
    
    # Status icons
    icons = {
        "passed": "✅",
        "failed": "❌",
        "skipped": "⏭️",
        "timeout": "⏱️",
        "not_run": "📝",
        "xfail": "⚠️",
    }
    
    def on_item_start(item, idx: int, total: int):
        if not quiet:
            typer.echo(f"\n[{idx}/{total}] {item.display_name}")
    
    def on_item_end(result: RunResult, idx: int, total: int):
        icon = icons.get(result.status, "?")
        duration = f"{result.duration_seconds:.2f}s" if result.duration_seconds else ""
        
        if quiet:
            typer.echo(f"{icon} {result.display_name}")
        else:
            msg = f"  {icon} {result.status.upper()}"
            if duration:
                msg += f" ({duration})"
            if result.skip_reason:
                msg += f" - {result.skip_reason[:50]}"
            if result.error_message and not no_stream:
                msg += f"\n     Error: {result.error_message[:100]}"
            typer.echo(msg)
    
    def on_output(line: str, stream: str):
        if not quiet and not no_stream:
            prefix = "  │ " if stream == "stdout" else "  │ [err] "
            typer.echo(f"{prefix}{line.rstrip()}")
    
    # Print header
    if not quiet:
        typer.echo("=" * 60)
        typer.echo("PraisonAI Docs Code Execution")
        typer.echo("=" * 60)
        typer.echo(f"Docs Path: {docs}")
        typer.echo(f"Timeout: {timeout}s")
        typer.echo(f"Mode: {mode}")
        if group:
            typer.echo(f"Groups: {', '.join(group)}")
        if folder:
            typer.echo(f"Folders: {', '.join(folder)}")
        typer.echo(f"Reports: {output_dir}")
        typer.echo(f"Items: {len(items)}")
    
    # Run
    report = executor.run(
        items=items,
        on_item_start=on_item_start,
        on_item_end=on_item_end,
        on_output=on_output if not no_stream else None,
    )
    
    # Update report with CLI args
    report.cli_args = [f"--docs-path={docs}", f"--timeout={timeout}"]
    if group:
        for g in group:
            report.cli_args.append(f"--group={g}")
    if folder:
        for f in folder:
            report.cli_args.append(f"--folder={f}")
    
    # Print summary
    totals = report.totals
    
    if not quiet:
        typer.echo("\n" + "=" * 60)
        typer.echo("SUMMARY")
        typer.echo("=" * 60)
        for line in summary_lines(totals):
            typer.echo(line)
        typer.echo("=" * 60)
        
        if output_dir.exists():
            typer.echo(f"\n📁 Reports saved to: {output_dir}")
    
    # Exit code
    if totals['failed'] > 0 or totals['timeout'] > 0:
        raise typer.Exit(1)
    
    # In dry-run mode, runnable items are intentionally marked not_run,
    # so a preview should not fail strict mode.
    if mode == "strict" and not dry_run and totals['not_run'] > 0:
        raise typer.Exit(1)
    
    raise typer.Exit(0)


@app.command("list")
def docs_list(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory",
    ),
    include: Optional[List[str]] = typer.Option(
        None,
        "--include", "-i",
        help="Include patterns (glob)",
    ),
    exclude: Optional[List[str]] = typer.Option(
        None,
        "--exclude", "-e",
        help="Exclude patterns (glob)",
    ),
    group: Optional[List[str]] = typer.Option(
        None,
        "--group", "-g",
        help="Filter by group (top-level dir)",
    ),
    languages: str = typer.Option(
        "python",
        "--languages", "-l",
        help="Languages to show (comma-separated)",
    ),
    show_code: bool = typer.Option(
        False,
        "--code", "-c",
        help="Show code preview",
    ),
    show_groups: bool = typer.Option(
        False,
        "--groups",
        help="Show available groups only (top-level dirs)",
    ),
    show_folders: bool = typer.Option(
        False,
        "--folders",
        help="Show available folders (including nested paths)",
    ),
):
    """
    List discovered code blocks from documentation.
    
    Examples:
        praisonai docs list
        praisonai docs list --groups
        praisonai docs list --group models --code
    """
    from praisonai.suite_runner import DocsSource
    
    docs = docs_path or _get_default_docs_path()
    
    if not docs.exists():
        typer.echo(f"❌ Docs path not found: {docs}")
        raise typer.Exit(2)
    
    # Parse languages
    lang_list = [lang.strip() for lang in languages.split(',') if lang.strip()]
    
    source = DocsSource(
        root=docs,
        languages=lang_list,
        include_patterns=list(include) if include else None,
        exclude_patterns=list(exclude) if exclude else None,
        groups=list(group) if group else None,
    )
    
    # Show groups only
    if show_groups:
        groups = source.get_groups()
        typer.echo(f"Available groups in {docs}:\n")
        for g in groups:
            typer.echo(f"  - {g}")
        return
    
    # Show folders (including nested paths)
    if show_folders:
        folders = source.get_folders(max_depth=3)
        typer.echo(f"Available folders in {docs}:\n")
        for f in folders:
            typer.echo(f"  - {f}")
        typer.echo(f"\nTotal: {len(folders)} folders")
        return
    
    items = source.discover()
    
    typer.echo(f"Found {len(items)} code blocks in {docs}\n")
    
    for idx, item in enumerate(items, 1):
        rel_path = item.source_path.relative_to(docs) if docs in item.source_path.parents else item.source_path
        
        status = "✅ Runnable" if item.runnable else "📝 Partial"
        
        typer.echo(f"{idx:3}. [{item.group}] {rel_path}:{item.line_start}-{item.line_end}")
        typer.echo(f"     {status} ({item.runnable_decision})")
        
        if show_code:
            preview = item.code[:100].replace('\n', ' ')
            if len(item.code) > 100:
                preview += "..."
            typer.echo(f"     Code: {preview}")
        
        typer.echo()


@app.command("stats")
def docs_stats(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory",
    ),
    group: Optional[List[str]] = typer.Option(
        None,
        "--group", "-g",
        help="Filter by group (top-level dir)",
    ),
    languages: str = typer.Option(
        "python",
        "--languages", "-l",
        help="Languages to show (comma-separated)",
    ),
):
    """
    Show statistics for documentation code blocks.
    
    Displays counts by group, runnable status, and agent-centric usage.
    
    Examples:
        praisonai docs stats
        praisonai docs stats --group models --group tools
    """
    from praisonai.suite_runner import DocsSource
    from praisonai.suite_runner.summary import print_stats
    
    docs = docs_path or _get_default_docs_path()
    
    if not docs.exists():
        typer.echo(f"❌ Docs path not found: {docs}")
        raise typer.Exit(2)
    
    lang_list = [lang.strip() for lang in languages.split(',') if lang.strip()]
    
    source = DocsSource(
        root=docs,
        languages=lang_list,
        groups=list(group) if group else None,
    )
    
    items = source.discover()
    
    print_stats("Documentation Code Block Statistics", docs, items)


@app.command("run-all")
def docs_run_all(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory",
    ),
    timeout: int = typer.Option(
        60,
        "--timeout", "-t",
        help="Per-snippet timeout in seconds",
    ),
    report_dir: Optional[Path] = typer.Option(
        None,
        "--report-dir", "-r",
        help="Directory for reports (default: ~/Downloads/reports/docs/<timestamp>)",
    ),
    parallel: bool = typer.Option(
        True,
        "--parallel/--sequential",
        help="Run groups in parallel (default: parallel)",
    ),
    max_workers: int = typer.Option(
        4,
        "--workers", "-w",
        help="Max parallel workers (default: 4)",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet", "-q",
        help="Minimal output",
    ),
    ci: bool = typer.Option(
        False,
        "--ci",
        help="CI-friendly output (no colors, proper exit codes)",
    ),
):
    """
    Run all documentation code blocks group-by-group.
    
    Executes all groups and generates a comprehensive report.
    Uses parallel execution by default for faster results.
    
    Examples:
        praisonai docs run-all
        praisonai docs run-all --sequential
        praisonai docs run-all --workers 8 --timeout 120
    """
    from praisonai.suite_runner import DocsSource
    from praisonai.suite_runner.run_all import run_all_groups
    
    docs = docs_path or _get_default_docs_path()
    output_dir = report_dir or _get_default_report_dir()
    
    if not docs.exists():
        typer.echo(f"❌ Docs path not found: {docs}")
        raise typer.Exit(2)
    
    run_all_groups(
        "docs", DocsSource, docs, output_dir,
        timeout=timeout, parallel=parallel, max_workers=max_workers, quiet=quiet, ci=ci,
        combined_report=True,
    )


def _get_default_sdk_package_path() -> Path:
    """Auto-detect the praisonaiagents package directory."""
    import importlib.util

    spec = importlib.util.find_spec("praisonaiagents")
    if spec is not None:
        if spec.submodule_search_locations:
            return Path(next(iter(spec.submodule_search_locations))).resolve()
        if spec.origin:
            return Path(spec.origin).resolve().parent

    repo_candidate = Path(__file__).resolve().parents[4] / "praisonai-agents" / "praisonaiagents"
    if repo_candidate.exists():
        return repo_candidate

    return Path.cwd() / "src" / "praisonai-agents" / "praisonaiagents"


def _get_default_sdk_output_path(package_name: str = "praisonaiagents") -> Path:
    """Resolve the default output directory for generated SDK reference docs."""
    return Path.home() / "PraisonAIDocs" / "docs" / "sdk" / "reference" / package_name


def _infer_docs_root(output_dir: Path) -> Path:
    """Infer Mintlify docs repository root for a reference output directory."""
    resolved = output_dir.resolve()
    ancestors = (resolved, *resolved.parents)
    for candidate in ancestors:
        if (candidate / "docs" / "docs.json").exists():
            return candidate
    for candidate in ancestors:
        if (candidate / "docs.json").exists():
            return candidate
    for candidate in resolved.parents:
        if candidate.name == "docs" and candidate.parent != candidate:
            return candidate.parent
    return resolved


def _load_reference_docs_generator():
    """Lazily import the published reference docs generator from praisonai-tools."""
    from praisonai_tools.docs_generator import generator as docs_gen

    return docs_gen


@app.command("generate")
def docs_generate(
    package: Optional[Path] = typer.Option(
        None,
        "--package", "-p",
        help="Path to praisonaiagents package (default: auto-detect)",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output directory for MDX files (default: ~/PraisonAIDocs/docs/sdk/reference/praisonaiagents)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview without writing files",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite existing files",
    ),
    module: Optional[str] = typer.Option(
        None,
        "--module", "-m",
        help="Generate docs for specific module only",
    ),
    update_nav: bool = typer.Option(
        False,
        "--update-nav",
        help="Update docs.json navigation",
    ),
):
    """
    Generate SDK reference documentation from Python source code.

    Delegates to the published Mintlify reference generator in
    ``praisonai_tools.docs_generator`` (granular modules/classes/functions layout).

    Examples:
        praisonai docs generate                    # Generate all reference docs
        praisonai docs generate --dry-run          # Preview without writing
        praisonai docs generate --module agent     # Generate only agent module
        praisonai docs generate --update-nav       # Also update docs.json
    """
    import time

    _ = force  # Published generator always overwrites existing files unless --dry-run
    start_time = time.time()

    pkg_path = (package or _get_default_sdk_package_path()).resolve()
    package_name = pkg_path.name
    out_path = (output or _get_default_sdk_output_path(package_name)).resolve()

    if not pkg_path.exists() or not pkg_path.is_dir():
        typer.echo(f"❌ Package path not found: {pkg_path}")
        raise typer.Exit(2)

    try:
        docs_gen = _load_reference_docs_generator()
    except ImportError:
        typer.echo(
            "❌ SDK docs generator requires 'praisonai-tools'. "
            "Install with: pip install praisonai-tools"
        )
        raise typer.Exit(2)

    docs_root = _infer_docs_root(out_path)
    layout = docs_gen.LayoutType.GRANULAR
    ref_gen = docs_gen.ReferenceDocsGenerator(
        docs_root=str(docs_root),
        source_root=str(pkg_path.parent),
        layout=layout,
    )

    pkg_config = dict(
        ref_gen.paths.get(package_name) or ref_gen.paths["praisonaiagents"]
    )
    pkg_config["source"] = pkg_path
    pkg_config["output"] = out_path
    pkg_config["import_prefix"] = package_name

    typer.echo("=" * 60)
    typer.echo("PraisonAI SDK Documentation Generator")
    typer.echo("=" * 60)
    typer.echo(f"Package: {pkg_path}")
    typer.echo(f"Output: {out_path}")
    typer.echo(f"Dry run: {dry_run}")
    if module:
        typer.echo(f"Module filter: {module}")
    typer.echo()

    parser = docs_gen.PythonDocParser(pkg_path, package_name)
    mdx_gen = docs_gen.MDXGenerator(
        out_path,
        package_name,
        pkg_config,
        layout=layout,
        docs_root=docs_root,
    )

    skip_modules = set(getattr(docs_gen, "SKIP_MODULES", ()))
    parsed_modules = []
    for mod_path in parser.get_modules():
        mod_short = mod_path.split(".")[-1] if "." in mod_path else mod_path
        if mod_short in skip_modules:
            continue
        if module and module not in mod_path:
            continue
        info = parser.parse_module(mod_path)
        if info:
            parsed_modules.append(info)

    mdx_gen._build_used_by_index(parsed_modules)

    generated_count = 0
    for info in parsed_modules:
        for generated_file in mdx_gen.generate_module_doc(info, dry_run=dry_run):
            generated_count += 1
            action = "Would generate" if dry_run else "Generated"
            typer.echo(f"  {action}: {generated_file.name}")

    if update_nav and mdx_gen.generated_files and not dry_run:
        ref_gen.update_docs_json(package_name, sorted(mdx_gen.generated_files))

    elapsed = time.time() - start_time
    typer.echo(f"\nGenerated {generated_count} files in {elapsed:.2f}s")

    if elapsed > 60:
        typer.echo("⚠️ Warning: Generation took longer than 60s target")


@app.command("serve")
def docs_serve(
    port: int = typer.Option(8000, "--port", "-p", help="Port to serve on"),
):
    """Serve documentation locally (not available)."""
    typer.echo(
        "Error: PraisonAI has no documentation server. "
        "Use your docs tool instead, for example 'mkdocs serve' or 'mint dev'.",
        err=True,
    )
    raise typer.Exit(1)


@app.command("report")
def docs_report(
    report_dir: Optional[Path] = typer.Argument(
        None,
        help="Report directory path (default: auto-detect latest)",
    ),
    base_dir: Optional[Path] = typer.Option(
        None,
        "--base-dir", "-b",
        help="Base reports directory (default: ~/Downloads/reports/docs)",
    ),
    limit: int = typer.Option(
        50,
        "--limit", "-n",
        help="Limit rows in tables (0 = no limit)",
    ),
    errors: bool = typer.Option(
        True,
        "--errors/--no-errors",
        help="Show error grouping section",
    ),
    wide: bool = typer.Option(
        False,
        "--wide/--no-wide",
        help="Wide output: full error messages and item lists",
    ),
    show_paths: bool = typer.Option(
        True,
        "--show-paths/--no-show-paths",
        help="Show affected item paths in error groups",
    ),
    match: Optional[List[str]] = typer.Option(
        None,
        "--match", "-m",
        help="Filter by status (repeatable: --match failed --match timeout)",
    ),
    group: Optional[List[str]] = typer.Option(
        None,
        "--group", "-g",
        help="Filter by group name (repeatable)",
    ),
    contains: Optional[str] = typer.Option(
        None,
        "--contains", "-c",
        help="Filter items whose error contains text (case-insensitive)",
    ),
    open_dir: bool = typer.Option(
        False,
        "--open",
        help="Show report artifacts listing",
    ),
    output_format: str = typer.Option(
        "table",
        "--format", "-f",
        help="Output format: table or json",
    ),
):
    """
    View execution report with failures and error grouping.
    
    Examples:
        praisonai docs report                    # View latest report
        praisonai docs report ./my-report        # View specific report
        praisonai docs report --wide --limit 0   # Full details
        praisonai docs report --match failed     # Only failures
        praisonai docs report --format json      # JSON output
    """
    # Lazy import to avoid loading at CLI startup
    from praisonai.suite_runner.report_viewer import view_report
    
    output, exit_code = view_report(
        report_dir=report_dir,
        suite="docs",
        base_dir=base_dir,
        limit=limit,
        show_errors=errors,
        wide=wide,
        show_paths=show_paths,
        match_statuses=match,
        match_groups=group,
        contains=contains,
        show_artifacts=open_dir,
        output_format=output_format,
    )
    
    typer.echo(output)
    raise typer.Exit(exit_code)


@app.command("api-md")
def docs_api_md(
    write: bool = typer.Option(
        True,
        "--write", "-w",
        help="Write api.md file (default)",
    ),
    check: bool = typer.Option(
        False,
        "--check", "-c",
        help="Check if api.md is up to date (exit 1 if not)",
    ),
    stdout: bool = typer.Option(
        False,
        "--stdout", "-s",
        help="Print to stdout instead of writing file",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output file path (default: repo_root/api.md)",
    ),
):
    """
    Generate or check the api.md API reference file.
    
    This command generates a comprehensive API reference document
    covering all public exports from praisonaiagents, praisonai, CLI, and TypeScript.
    
    Examples:
        praisonai docs api-md              # Generate api.md
        praisonai docs api-md --check      # Check if api.md is up to date
        praisonai docs api-md --stdout     # Print to stdout
    """
    from praisonai._dev.api_md import generate_api_md
    
    exit_code = generate_api_md(
        output_path=output,
        check=check,
        stdout=stdout
    )
    raise typer.Exit(exit_code)


# =============================================================================
# CLI Subcommand Group - Validate CLI commands from documentation
# =============================================================================

def _get_default_cli_report_dir() -> Path:
    """Get default report directory for CLI validation."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path.home() / "Downloads" / "reports" / "docs-cli" / timestamp


@cli_app.command("run-all")
def cli_run_all(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory (default: ~/PraisonAIDocs/docs/cli)",
    ),
    timeout: int = typer.Option(
        10,
        "--timeout", "-t",
        help="Per-command timeout in seconds",
    ),
    report_dir: Optional[Path] = typer.Option(
        None,
        "--report-dir", "-r",
        help="Directory for reports (default: ~/Downloads/reports/docs-cli/<timestamp>)",
    ),
    parallel: bool = typer.Option(
        True,
        "--parallel/--sequential",
        help="Run commands in parallel (default: parallel)",
    ),
    max_workers: int = typer.Option(
        4,
        "--workers", "-w",
        help="Max parallel workers (default: 4)",
    ),
    max_items: Optional[int] = typer.Option(
        None,
        "--max-items",
        help="Maximum commands to run",
    ),
    group: Optional[List[str]] = typer.Option(
        None,
        "--group", "-g",
        help="Run only specific groups (can be repeated)",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet", "-q",
        help="Minimal output",
    ),
    ci: bool = typer.Option(
        False,
        "--ci",
        help="CI-friendly output (no colors, proper exit codes)",
    ),
):
    """
    Validate all CLI commands from documentation.
    
    Discovers praisonai CLI commands in bash code blocks and validates
    them by running with --help to ensure they exist and work.
    
    Examples:
        praisonai docs cli run-all
        praisonai docs cli run-all --max-items 10
        praisonai docs cli run-all --group cli --workers 8
        praisonai docs cli run-all --ci --timeout 5
    """
    import subprocess
    import shlex
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from praisonai.suite_runner import CLIDocsSource, RunResult, RunReport, SuiteReporter
    from praisonai.suite_runner.summary import summary_lines
    
    # Resolve paths
    if docs_path:
        docs = Path(docs_path).resolve()
    else:
        # Default to CLI docs directory
        candidates = [
            Path.home() / "PraisonAIDocs" / "docs" / "cli",
            Path("/Users/praison/PraisonAIDocs/docs/cli"),
            Path.cwd() / "docs" / "cli",
        ]
        docs = None
        for candidate in candidates:
            if candidate.exists() and candidate.is_dir():
                docs = candidate
                break
        if not docs:
            docs = Path.cwd()
    
    output_dir = report_dir or _get_default_cli_report_dir()
    
    if not docs.exists():
        if ci:
            print(f"ERROR: Docs path not found: {docs}")
        else:
            typer.echo(f"❌ Docs path not found: {docs}")
        raise typer.Exit(2)
    
    # Discover CLI commands
    source = CLIDocsSource(
        root=docs,
        groups=group,
        help_only=True,
    )
    
    items = source.discover()
    
    if max_items:
        items = items[:max_items]
    
    if not items:
        if ci:
            print("No CLI commands found in documentation")
        else:
            typer.echo("⚠️ No CLI commands found in documentation")
        raise typer.Exit(0)
    
    # Get groups for reporting
    all_groups = sorted(set(item.group for item in items))
    
    # Header
    if ci:
        print("=" * 60)
        print("PraisonAI CLI Docs Validator")
        print("=" * 60)
        print(f"Docs path: {docs}")
        print(f"Commands: {len(items)}")
        print(f"Groups: {len(all_groups)}")
        print(f"Mode: {'parallel' if parallel else 'sequential'}")
        print(f"Workers: {max_workers}")
        print(f"Timeout: {timeout}s")
        print("=" * 60)
    else:
        typer.echo(f"📚 Docs path: {docs}")
        typer.echo(f"🔍 Found {len(items)} CLI commands in {len(all_groups)} groups")
        typer.echo(f"⚙️ Mode: {'parallel' if parallel else 'sequential'}, Workers: {max_workers}")
        typer.echo("=" * 60)
    
    # Run CLI commands
    results = []
    
    def run_cli_command(item) -> RunResult:
        """Run a single CLI command with --help."""
        import time
        start_time = time.time()
        
        # Get the test command (stored in title field, or add --help)
        test_cmd = item.title or (item.code + ' --help')
        
        if item.skip:
            return RunResult(
                item_id=item.item_id,
                suite='cli-docs',
                group=item.group,
                source_path=item.source_path,
                status='skipped',
                skip_reason=item.skip_reason,
                code_hash=item.code_hash,
            )
        
        try:
            # Use shell=False with shlex.split for safer execution
            args = shlex.split(test_cmd)
            result = subprocess.run(
                args,
                shell=False,  # Use shell=False for security
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            
            duration = time.time() - start_time
            
            if result.returncode == 0:
                return RunResult(
                    item_id=item.item_id,
                    suite='cli-docs',
                    group=item.group,
                    source_path=item.source_path,
                    status='passed',
                    exit_code=result.returncode,
                    duration_seconds=duration,
                    stdout=result.stdout[:1000] if result.stdout else None,
                    code_hash=item.code_hash,
                )
            else:
                return RunResult(
                    item_id=item.item_id,
                    suite='cli-docs',
                    group=item.group,
                    source_path=item.source_path,
                    status='failed',
                    exit_code=result.returncode,
                    duration_seconds=duration,
                    error_message=result.stderr[:500] if result.stderr else f"Exit code: {result.returncode}",
                    stdout=result.stdout[:500] if result.stdout else None,
                    code_hash=item.code_hash,
                )
        except subprocess.TimeoutExpired:
            return RunResult(
                item_id=item.item_id,
                suite='cli-docs',
                group=item.group,
                source_path=item.source_path,
                status='timeout',
                duration_seconds=timeout,
                error_message=f"Command timed out after {timeout}s",
                code_hash=item.code_hash,
            )
        except Exception as e:
            return RunResult(
                item_id=item.item_id,
                suite='cli-docs',
                group=item.group,
                source_path=item.source_path,
                status='failed',
                error_message=str(e),
                code_hash=item.code_hash,
            )
    
    # Execute commands
    if parallel and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
            futures = {pool.submit(run_cli_command, item): item for item in items}
            
            for i, future in enumerate(as_completed(futures), 1):
                item = futures[future]
                result = future.result()
                results.append(result)
                
                if not quiet:
                    icon = {'passed': '✅', 'failed': '❌', 'skipped': '⏭️', 'timeout': '⏱️'}.get(result.status, '❓')
                    if ci:
                        print(f"[{i}/{len(items)}] {result.status.upper()} {item.code[:60]}...")
                    else:
                        typer.echo(f"[{i}/{len(items)}] {icon} {item.code[:60]}...")
    else:
        for i, item in enumerate(items, 1):
            if not quiet:
                if ci:
                    print(f"[{i}/{len(items)}] Running: {item.code[:60]}...")
                else:
                    typer.echo(f"[{i}/{len(items)}] 🔄 {item.code[:60]}...")
            
            result = run_cli_command(item)
            results.append(result)
            
            if not quiet:
                icon = {'passed': '✅', 'failed': '❌', 'skipped': '⏭️', 'timeout': '⏱️'}.get(result.status, '❓')
                if ci:
                    print(f"  {result.status.upper()}")
                else:
                    typer.echo(f"  {icon} {result.status}")
    
    # Create report
    report = RunReport(
        results=results,
        suite='cli-docs',
        source_path=docs,
        groups_run=all_groups,
    )
    
    # Generate reports
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter = SuiteReporter(output_dir)
    reporter.save_logs(results)
    json_path = reporter.generate_json(report)
    md_path = reporter.generate_markdown(report)
    csv_path = reporter.generate_csv(report)
    
    # Summary
    totals = report.totals
    
    if ci:
        print("")
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        for line in summary_lines(totals, ci=True):
            print(line)
        print("=" * 60)
        print(f"Reports: {output_dir}")
    else:
        typer.echo("")
        typer.echo("=" * 60)
        typer.echo("SUMMARY")
        typer.echo("=" * 60)
        for line in summary_lines(totals):
            typer.echo(line)
        typer.echo("=" * 60)
        typer.echo(f"\n📄 JSON report: {json_path}")
        typer.echo(f"📄 Markdown report: {md_path}")
        typer.echo(f"📄 CSV report: {csv_path}")
        typer.echo(f"📁 Reports saved to: {output_dir}")
    
    # Exit code
    if totals.get('failed', 0) > 0 or totals.get('timeout', 0) > 0:
        raise typer.Exit(1)
    raise typer.Exit(0)


@cli_app.command("list")
def cli_list(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory",
    ),
    group: Optional[List[str]] = typer.Option(
        None,
        "--group", "-g",
        help="Filter by group",
    ),
    runnable_only: bool = typer.Option(
        False,
        "--runnable",
        help="Show only runnable commands",
    ),
    show_groups: bool = typer.Option(
        False,
        "--groups",
        help="Show available groups only",
    ),
):
    """
    List discovered CLI commands from documentation.
    
    Examples:
        praisonai docs cli list
        praisonai docs cli list --groups
        praisonai docs cli list --runnable
    """
    from praisonai.suite_runner import CLIDocsSource
    
    # Resolve path
    if docs_path:
        docs = Path(docs_path).resolve()
    else:
        candidates = [
            Path.home() / "PraisonAIDocs" / "docs" / "cli",
            Path("/Users/praison/PraisonAIDocs/docs/cli"),
        ]
        docs = None
        for candidate in candidates:
            if candidate.exists():
                docs = candidate
                break
        if not docs:
            docs = Path.cwd()
    
    source = CLIDocsSource(root=docs, groups=group)
    
    if show_groups:
        groups = source.get_groups()
        typer.echo(f"Available groups ({len(groups)}):")
        for g in groups:
            typer.echo(f"  - {g}")
        return
    
    items = source.discover()
    
    if runnable_only:
        items = [i for i in items if i.runnable]
    
    typer.echo(f"Found {len(items)} CLI commands:")
    typer.echo("")
    
    for item in items:
        status = "✅" if item.runnable else "⏭️"
        typer.echo(f"{status} [{item.group}] {item.code[:70]}...")
        if not item.runnable:
            typer.echo(f"   Skip: {item.runnable_decision}")


@cli_app.command("stats")
def cli_stats(
    docs_path: Optional[Path] = typer.Option(
        None,
        "--docs-path", "-p",
        help="Path to documentation directory",
    ),
):
    """
    Show statistics for CLI commands in documentation.
    
    Examples:
        praisonai docs cli stats
    """
    from praisonai.suite_runner import CLIDocsSource
    
    # Resolve path
    if docs_path:
        docs = Path(docs_path).resolve()
    else:
        candidates = [
            Path.home() / "PraisonAIDocs" / "docs" / "cli",
            Path("/Users/praison/PraisonAIDocs/docs/cli"),
        ]
        docs = None
        for candidate in candidates:
            if candidate.exists():
                docs = candidate
                break
        if not docs:
            docs = Path.cwd()
    
    source = CLIDocsSource(root=docs)
    stats = source.get_stats()
    
    typer.echo("CLI Commands Statistics")
    typer.echo("=" * 40)
    typer.echo(f"Total commands:    {stats['total']}")
    typer.echo(f"Runnable:          {stats['runnable']}")
    typer.echo(f"Skipped:           {stats['skipped']}")
    typer.echo("")
    typer.echo("By Group:")
    typer.echo("-" * 40)
    
    for group_name, group_stats in sorted(stats['by_group'].items()):
        typer.echo(f"  {group_name:<20} {group_stats['runnable']:>4}/{group_stats['total']:<4} runnable")


@cli_app.command("report")
def cli_report(
    report_dir: Optional[Path] = typer.Argument(
        None,
        help="Report directory path (default: auto-detect latest)",
    ),
    base_dir: Optional[Path] = typer.Option(
        None,
        "--base-dir", "-b",
        help="Base directory for auto-detection",
    ),
    limit: int = typer.Option(
        20,
        "--limit", "-n",
        help="Max items to show (0 = unlimited)",
    ),
    output_format: str = typer.Option(
        "table",
        "--format", "-f",
        help="Output format: table or json",
    ),
):
    """
    View CLI validation report.
    
    Examples:
        praisonai docs cli report
        praisonai docs cli report ./my-report
        praisonai docs cli report --format json
    """
    from praisonai.suite_runner.report_viewer import view_report
    
    output, exit_code = view_report(
        report_dir=report_dir,
        suite="docs-cli",
        base_dir=base_dir or (Path.home() / "Downloads" / "reports" / "docs-cli"),
        limit=limit,
        output_format=output_format,
    )
    
    typer.echo(output)
    raise typer.Exit(exit_code)


def _project_docs():
    from praisonaiagents.memory import DocsManager

    return DocsManager(workspace_path=str(Path.cwd()))


@app.command("create")
def docs_create(
    name: str = typer.Argument(..., help="Name, used as @doc:NAME in a prompt"),
    content: List[str] = typer.Argument(..., help="Text of the document"),
):
    """Create a project document for prompts (@doc:NAME)."""
    _project_docs().create_doc(
        name=name, content=" ".join(content), description=f"Doc created via CLI: {name}", scope="workspace"
    )
    typer.echo(f"Doc created: {name}")


@app.command("show")
def docs_show(name: Optional[str] = typer.Argument(None, help="Name of the document (default: list all)")):
    """Show a project document, or the names of all."""
    docs = _project_docs()
    if name is None:
        for entry in docs.list_docs():
            typer.echo(f"{entry['name']}\t{entry['description']}")
        return
    doc = docs.get_doc(name)
    if doc is None:
        typer.echo(f"Doc not found: {name}", err=True)
        raise typer.Exit(1)
    typer.echo(doc.content)


@app.command("delete")
def docs_delete(name: str = typer.Argument(..., help="Name of the document")):
    """Delete a project document (global documents stay)."""
    if not _project_docs().delete_doc(name, scope="workspace"):
        typer.echo(f"Project doc not found: {name}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Doc deleted: {name}")
