"""
Group-by-group run of a whole suite, shared by `docs run-all` and `examples run-all`.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import List

import typer

from .executor import SuiteExecutor
from .models import RunReport, RunResult
from .reporter import SuiteReporter
from .summary import STATUS_ICONS

_RESULT_FIELDS = (
    'item_id', 'suite', 'group', 'status', 'exit_code', 'duration_seconds', 'start_time',
    'end_time', 'error_message', 'error_type', 'skip_reason', 'runnable_decision',
    'code_hash', 'block_index', 'line_start', 'line_end', 'language',
)


def _table_row(name: str, counts: dict) -> str:
    columns = ('total', 'passed', 'failed', 'skipped', 'timeout', 'xfail')
    return f"{name:<20}" + "".join(f" {counts[key]:>8}" for key in columns)


def _write_combined_report(
    suite: str, root: Path, output_dir: Path, groups: List[str], quiet: bool, ci: bool,
) -> None:
    """Join the group reports into report.json, report.md and report.csv in ``output_dir``."""
    results = []
    for group_name in groups:
        path = output_dir / group_name / 'report.json'
        if not path.exists():
            continue
        try:
            for r in json.loads(path.read_text(encoding='utf-8')).get('results', []):
                results.append(RunResult(
                    source_path=Path(r.get('source_path', '')),
                    **{key: r.get(key) for key in _RESULT_FIELDS},
                ))
        except json.JSONDecodeError as e:
            if not quiet:
                typer.echo(f"{'Warning:' if ci else '⚠️'} Could not parse {path}: {e}")

    if results:
        SuiteReporter(output_dir).generate_all(
            RunReport(results=results, suite=suite, source_path=root, groups_run=groups)
        )
        for name in ('report.json', 'report.md', 'report.csv'):
            typer.echo(f"{'' if ci else '📄 '}Consolidated {name}: {output_dir / name}")


def run_all_groups(
    suite: str,
    source_class: type,
    root: Path,
    output_dir: Path,
    *,
    timeout: int,
    parallel: bool,
    max_workers: int,
    quiet: bool,
    ci: bool,
    combined_report: bool = False,
) -> None:
    """
    Run every group of a suite, print the final table and write the reports.

    Args:
        suite: Suite name ("examples" or "docs").
        source_class: Source that discovers the items (ExamplesSource or DocsSource).
        root: Source directory.
        output_dir: Directory for final_summary.json and one report folder per group.
        timeout: Per-item timeout in seconds.
        parallel: Run the groups in parallel.
        max_workers: Maximum number of groups at the same time.
        quiet: Leave out the progress lines.
        ci: Plain-text output.
        combined_report: Also write one report over all groups.

    Raises:
        typer.Exit: Code 1 if an item failed or timed out, else 0.
    """
    all_groups = sorted(source_class(root=root).get_groups())

    typer.echo(f"Found {len(all_groups)} groups to process")
    typer.echo(f"Mode: {'parallel' if parallel else 'sequential'}")
    if ci:
        typer.echo(f"Workers: {max_workers}")
        typer.echo(f"Timeout: {timeout}s")
    typer.echo("=" * 60)

    def run_group(group_name: str, **callbacks) -> dict:
        """Run a single group and return summary."""
        items = source_class(root=root, groups=[group_name]).discover()
        if not items:
            return {
                'group': group_name,
                'total': 0, 'passed': 0, 'failed': 0,
                'skipped': 0, 'timeout': 0, 'not_run': 0, 'xfail': 0,
            }

        group_report_dir = output_dir / group_name
        group_report_dir.mkdir(parents=True, exist_ok=True)
        group_source = source_class(root=root, groups=[group_name])
        executor = SuiteExecutor(
            suite=suite,
            source_path=root,
            report_dir=group_report_dir,
            timeout=timeout,
            stream_output=False,
            groups=[group_name],
            pythonpath_additions=group_source.get_pythonpath(),
        )
        return {'group': group_name, **executor.run(items=items, **callbacks).totals}

    def failed_group(group_name: str, error: Exception) -> dict:
        """A group that stopped with an error counts as one failure, so the run does not exit 0."""
        typer.echo(f"{'FAIL' if ci else '❌'} {group_name}: Error - {error}")
        return {'group': group_name, 'total': 1, 'passed': 0, 'failed': 1,
                'skipped': 0, 'timeout': 0, 'not_run': 0, 'xfail': 0, 'error': str(error)}

    group_summaries = []
    if parallel and len(all_groups) > 1:
        # Threads: ProcessPoolExecutor cannot pickle nested functions
        with ThreadPoolExecutor(max_workers=min(max_workers, len(all_groups))) as pool:
            futures = {pool.submit(run_group, g): g for g in all_groups}
            for future in as_completed(futures):
                group_name = futures[future]
                try:
                    totals = future.result()
                except Exception as e:
                    group_summaries.append(failed_group(group_name, e))
                    continue
                group_summaries.append(totals)
                if quiet:
                    continue
                if ci:
                    typer.echo(
                        f"PASS {group_name}: PASS:{totals['passed']} FAIL:{totals['failed']} "
                        f"SKIP:{totals['skipped']} TIMEOUT:{totals['timeout']} XFAIL:{totals['xfail']}"
                    )
                else:
                    typer.echo(
                        f"✅ {group_name}: ✅{totals['passed']} ❌{totals['failed']} "
                        f"⏭️{totals['skipped']} ⏱️{totals['timeout']} ⚠️{totals['xfail']}"
                    )
    else:
        # Sequential execution with real-time output
        callbacks = {} if quiet else {
            'on_item_start': lambda item, idx, total: typer.echo(
                f"  [{idx}/{total}] {item.display_name} ", nl=False
            ),
            'on_item_end': lambda result, idx, total: typer.echo(STATUS_ICONS.get(result.status, '❓')),
        }
        for group_name in all_groups:
            if not quiet:
                typer.echo(f"\n{'=' * 60}\nGROUP: {group_name}\n{'=' * 60}")
            try:
                totals = run_group(group_name, **callbacks)
            except Exception as e:
                group_summaries.append(failed_group(group_name, e))
                continue
            group_summaries.append(totals)
            if quiet:
                continue
            if not totals['total']:
                typer.echo("  No items found, skipping")
            else:
                typer.echo(
                    f"\n  Summary: ✅{totals['passed']} ❌{totals['failed']} ⏭️{totals['skipped']} "
                    f"⏱️{totals['timeout']} 📝{totals['not_run']} ⚠️{totals['xfail']}"
                )

    overall = {
        key: sum(g[key] for g in group_summaries)
        for key in ('passed', 'failed', 'skipped', 'timeout', 'not_run', 'total', 'xfail')
    }

    # Final report
    typer.echo("\n" + "=" * 80)
    typer.echo("FINAL REPORT - ALL GROUPS")
    typer.echo("=" * 80)
    if not ci:
        typer.echo()
    typer.echo(f"{'Group':<20} {'Total':>8} {'Passed':>8} {'Failed':>8} {'Skip':>8} {'Timeout':>8} {'XFail':>8}")
    typer.echo("-" * 80)
    for totals in sorted(group_summaries, key=lambda x: x['group']):
        typer.echo(_table_row(totals['group'], totals))
    typer.echo("-" * 80)
    typer.echo(_table_row('TOTAL', overall))

    # Save final summary
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / 'final_summary.json'
    with open(summary_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'overall': overall,
            'groups': group_summaries,
        }, f, indent=2)

    if combined_report:
        _write_combined_report(suite, root, output_dir, all_groups, quiet, ci)

    if ci:
        typer.echo(f"Final summary: {summary_path}")
        typer.echo(f"Group reports: {output_dir}")
    else:
        typer.echo(f"\n📁 Final summary saved to: {summary_path}")
        typer.echo(f"📁 Individual group reports in: {output_dir}")

    raise typer.Exit(1 if overall['failed'] or overall['timeout'] else 0)
