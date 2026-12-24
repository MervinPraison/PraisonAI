"""
CLI command for agent-centric compliance auditing.

Usage:
    praisonai audit agent-centric --scan /path/to/examples
    praisonai audit agent-centric --fix /path/to/examples
    praisonai audit agent-centric --check /path/to/examples
"""

import sys
from pathlib import Path
from typing import Optional

import typer

# A Typer app, not a plain click group: Typer 0.26+ ships its own copy of
# click and does not recognise the exit and error signals of the real one.
audit = typer.Typer(
    help="Audit commands for compliance checking.",
    no_args_is_help=True,
    add_completion=False,
)


@audit.callback()
def _audit_group():
    """Audit commands for compliance checking."""
    # The callback keeps ``agent-centric`` a subcommand; Typer would otherwise
    # collapse a single-command app into that command.


# ``path_type=str`` on every path: without it Typer 0.26+ turns an empty value
# into the current directory, and ``--fix "$UNSET"`` would rewrite files there.
@audit.command("agent-centric")
def agent_centric(
    scan_path: Optional[Path] = typer.Option(None, "--scan", exists=True, path_type=str, help="Scan path for compliance"),
    fix_path: Optional[Path] = typer.Option(None, "--fix", exists=True, path_type=str, help="Fix non-compliant files"),
    check_path: Optional[Path] = typer.Option(None, "--check", exists=True, path_type=str, help="Check and fail if non-compliant"),
    output_json: bool = typer.Option(False, "--json", help="Output as JSON"),
    line_limit: int = typer.Option(40, "--line-limit", help="Line limit for header scan (default: 40)"),
    only_examples: bool = typer.Option(False, "--only-examples", help="Only scan Python examples"),
    only_docs: bool = typer.Option(False, "--only-docs", help="Only scan documentation"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """
    Audit agent-centric compliance for examples and docs.
    
    Examples:
        praisonai audit agent-centric --scan ./examples
        praisonai audit agent-centric --fix ./examples --verbose
        praisonai audit agent-centric --check ./examples  # Fails if non-compliant
    """
    from praisonai.audit.agent_centric import AgentCentricAuditor, ComplianceStatus
    
    path = scan_path or fix_path or check_path
    if not path:
        typer.echo("Error: Must specify --scan, --fix, or --check with a path", err=True)
        sys.exit(1)
    
    auditor = AgentCentricAuditor(line_limit=line_limit, verbose=verbose)
    
    if fix_path:
        # Fix mode
        typer.echo(f"Fixing non-compliant files in: {fix_path}")
        report = auditor.scan(fix_path)
        
        fixed_count = 0
        for result in report.results:
            if result.status == ComplianceStatus.NON_COMPLIANT:
                success, reason = auditor.fix_file(result.file_path)
                if success:
                    fixed_count += 1
                    if verbose:
                        typer.echo(f"  Fixed: {result.file_path} - {reason}")
        
        typer.echo(f"\nFixed {fixed_count} files")
        
        # Re-scan to verify
        report = auditor.scan(fix_path)
        typer.echo(f"Compliance rate: {report.compliance_rate():.1f}%")
        
    else:
        # Scan or check mode
        report = auditor.scan(path)
        
        if output_json:
            typer.echo(auditor.to_json(report))
        else:
            typer.echo(f"\n{'='*60}")
            typer.echo("AGENT-CENTRIC COMPLIANCE REPORT")
            typer.echo(f"{'='*60}")
            typer.echo(f"Total files:    {report.total_files}")
            typer.echo(f"Compliant:      {report.compliant}")
            typer.echo(f"Non-compliant:  {report.non_compliant}")
            typer.echo(f"Skipped:        {report.skipped}")
            typer.echo(f"Compliance rate: {report.compliance_rate():.1f}%")
            
            if report.by_reason:
                typer.echo(f"\nBy Reason:")
                for reason, count in sorted(report.by_reason.items()):
                    typer.echo(f"  {reason}: {count}")
            
            if verbose and report.non_compliant > 0:
                typer.echo(f"\nNon-compliant files:")
                for r in report.results:
                    if r.status == ComplianceStatus.NON_COMPLIANT:
                        typer.echo(f"  {r.file_path}")
                        typer.echo(f"    Reason: {r.reason.value if r.reason else 'unknown'}")
        
        # Check mode - fail if non-compliant
        if check_path and report.non_compliant > 0:
            typer.echo(f"\n❌ FAILED: {report.non_compliant} non-compliant files found", err=True)
            sys.exit(1)
        elif check_path:
            typer.echo(f"\n✓ PASSED: All files are agent-centric compliant")
