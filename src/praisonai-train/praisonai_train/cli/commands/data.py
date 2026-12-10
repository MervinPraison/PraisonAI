"""Dataset commands for praisonai-train: ``generate`` and ``validate``.

Both are YAML-driven (``--config file.yaml``) to match ``praisonai-train llm``,
with a few common flags as overrides. Generation streams to JSONL with dedup and
optional incremental snapshots; validation runs the research-backed QC filter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from praisonai_train.cli.commands.train import app


def _apply_replacement_mode(tmp_name: str, out_path: str) -> None:
    """Give an atomically-replaced temp file the permissions a normal write would.

    ``tempfile.mkstemp`` always creates its file 0600, and ``os.replace`` makes
    that the destination's final mode — silently stripping group/other read
    access that a plain ``open(path, "w")`` would have granted (via umask), which
    can lock downstream validation/training jobs out of a shared corpus. Restore
    the expected mode before the replace: reuse the destination's existing mode
    when overwriting, otherwise fall back to 0644 masked by the process umask —
    exactly what ``open`` would have produced for a fresh file.
    """
    import os

    try:
        mode = os.stat(out_path).st_mode & 0o777
    except OSError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    try:
        os.chmod(tmp_name, mode)
    except OSError:
        pass


def _resolve_replace_target(out_path: str) -> str:
    """Follow a symlink destination so the atomic replace updates its target.

    ``os.replace(tmp, out_path)`` replaces the symlink *itself*, leaving its
    target holding the stale corpus — downstream jobs reading through the link
    would then see the old data after a successful command. Resolve the link to
    its real path (only the final component; parent dirs are left to the OS) so
    the swap lands on the file consumers actually read. Non-symlinks and broken
    links are returned unchanged.
    """
    import os

    try:
        if os.path.islink(out_path):
            target = os.readlink(out_path)
            if not os.path.isabs(target):
                target = os.path.join(os.path.dirname(out_path), target)
            return os.path.realpath(target)
    except OSError:
        pass
    return out_path


def _load_cfg(config: Optional[str], **overrides) -> dict:
    cfg: dict = {}
    if config:
        import yaml
        cfg = yaml.safe_load(Path(config).read_text()) or {}
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


class _Progress:
    """Default progress reporter for the ``generate`` command.

    Uses a ``tqdm`` bar when tqdm is importable (it's already an optional dep of
    the training path — never added as a hard requirement here), otherwise falls
    back to printing ``done/total`` every ``every`` requests. Pass ``self.update``
    as ``generate_dataset(..., progress_callback=...)``.
    """

    def __init__(self, total: Optional[int], every: int = 500) -> None:
        self.total = total
        self.every = max(1, every)
        self._bar = None
        self._last = 0
        try:
            from tqdm import tqdm  # optional; guarded so it's never a hard dep
            self._bar = tqdm(total=total, unit="req", desc="generating")
        except Exception:
            self._bar = None

    def update(self, done: int, total: int, kept: int) -> None:
        if self._bar is not None:
            self._bar.update(done - self._last)
            self._last = done
            self._bar.set_postfix(kept=kept)
            return
        # Plain fallback: throttle so large runs don't flood stdout.
        if done and (done % self.every == 0 or done == total):
            typer.echo(f"  ...{done}/{total} requests ({kept} kept)")

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


@app.command("generate")
def generate_data(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="YAML config"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output JSONL"),
    recipe: Optional[str] = typer.Option(None, "--recipe", "-r", help="Recipe name (e.g. tamil)"),
    deployment: Optional[str] = typer.Option(None, "--deployment", "-d", help="Teacher model/deployment"),
    num: Optional[int] = typer.Option(None, "--num", "-n", help="Examples to generate"),
    concurrency: Optional[int] = typer.Option(None, "--concurrency", help="Parallel requests"),
    start_offset: Optional[int] = typer.Option(None, "--start-offset", help="Prompt offset (parallel runs)"),
    snapshot_every: Optional[int] = typer.Option(None, "--snapshot-every", help="Snapshot every N rows"),
):
    """Generate a synthetic instruction dataset from a teacher LLM.

    Example: praisonai-train generate --config gen.yaml
             praisonai-train generate -r tamil -d gpt-4o -n 1000 -o out.jsonl
    """
    from praisonai_train.data import generate_dataset

    cfg = _load_cfg(config, output=output, recipe=recipe, deployment=deployment,
                    concurrency=concurrency, start_offset=start_offset,
                    snapshot_every=snapshot_every)
    if num is not None:
        cfg["num_examples"] = num
    out_path = cfg.get("output")
    if not out_path or not cfg.get("num_examples"):
        typer.echo("error: 'output' and 'num_examples' (or --num) are required", err=True)
        raise typer.Exit(1)
    # dedup across existing files listed in config so re-runs never repeat.
    snap_every = cfg.get("snapshot_every")
    snap_dir = cfg.get("snapshot_dir", "snapshots")

    # Write to a sibling temp file and atomically replace the destination only on
    # success (mirrors the `dedup` command). A run that yields no rows — every
    # teacher request failed, bad credentials/recipe, no JSON-mode support — must
    # never destroy an existing corpus: the original file is left untouched and
    # the temp file is removed. A self-referential dedup_from is also read before
    # it could be emptied.
    import os
    import tempfile

    progress = _Progress(cfg.get("num_examples"))
    gen = generate_dataset(cfg, progress_callback=progress.update)
    kept = 0
    # Resolve a symlink destination to its real target so the atomic replace
    # updates the file consumers read through the link, not the link itself.
    replace_target = _resolve_replace_target(out_path)
    out_dir = Path(replace_target).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_dir), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", buffering=1) as fh:
            for row in gen:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                kept += 1
                if snap_every and kept % snap_every == 0:
                    Path(snap_dir).mkdir(parents=True, exist_ok=True)
                    snap = Path(snap_dir) / f"{Path(out_path).stem}_{kept}.jsonl"
                    snap.write_text(Path(tmp_name).read_text())
                    typer.echo(f"  snapshot: {snap} ({kept} rows)")
        # Only replace the destination when at least one row was produced, so the
        # all-failures path leaves any existing file intact.
        if kept:
            _apply_replacement_mode(tmp_name, replace_target)
            os.replace(tmp_name, replace_target)
        else:
            os.unlink(tmp_name)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    finally:
        progress.close()
    typer.echo(f"generated {kept} unique examples -> {out_path}")
    if kept == 0:
        typer.echo("error: no rows generated — check endpoint/api_key/deployment "
                   "and provider JSON-mode support", err=True)
        raise typer.Exit(1)


@app.command("dedup")
def dedup_data(
    inputs: list[str] = typer.Argument(None, help="Input JSONL file(s) to dedup across"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="YAML config"),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Write deduped JSONL here"),
    method: Optional[str] = typer.Option(None, "--method", help="near-dup engine: minhash|sliding"),
    threshold: Optional[float] = typer.Option(None, "--threshold", help="near-dup Jaccard (0-1)"),
    exact_only: bool = typer.Option(False, "--exact-only", help="Skip near-dup, exact only"),
):
    """Deduplicate rows ACROSS many batch files with one shared MinHash+LSH index.

    Unlike ``validate`` (per-file), this removes duplicates that span files — the
    common case when merging parallel/incremental generation batches.

    Example: praisonai-train dedup batch_*.jsonl --out merged.jsonl
             praisonai-train dedup --config dedup.yaml
    """
    from praisonai_train.data import global_dedup

    cfg = _load_cfg(config)
    if method is not None:
        cfg["near_dup_method"] = method
    if threshold is not None:
        cfg["near_dup_jaccard"] = threshold
    if exact_only:
        cfg["near_dup"] = False
    sources = list(inputs) if inputs else (cfg.get("inputs") or ([cfg["input"]] if cfg.get("input") else []))
    if not sources:
        typer.echo("error: provide input JSONL path(s) or 'inputs'/'input' in config", err=True)
        raise typer.Exit(1)
    out_path = out or cfg.get("output")
    if not out_path:
        typer.echo("error: provide --out or 'output' in config", err=True)
        raise typer.Exit(1)

    total_in = 0
    for src in sources:
        with open(src) as fh:
            total_in += sum(1 for ln in fh if ln.strip())

    # Write to a sibling temp file and atomically replace the destination only on
    # success. This means (a) an --out that aliases an input is never truncated
    # before its rows are read, and (b) a malformed line mid-stream aborts without
    # leaving a partial file that a downstream job could mistake for a result.
    import os
    import tempfile

    kept = 0
    # Resolve a symlink destination so the atomic replace updates its target.
    replace_target = _resolve_replace_target(out_path)
    out_dir = Path(replace_target).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_dir), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            for row in global_dedup(sources, cfg):
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
        _apply_replacement_mode(tmp_name, replace_target)
        os.replace(tmp_name, replace_target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    removed = total_in - kept
    typer.echo(f"\n─── cross-file dedup: {len(sources)} file(s) ───")
    typer.echo(f"  in={total_in}  kept={kept}  removed={removed} "
               f"({100 * removed / max(total_in, 1):.1f}% dup)")
    typer.echo(f"  wrote {kept} unique rows -> {out_path}")


@app.command("from-trials")
def from_trials(
    report: str = typer.Argument(..., help="Serialised trials report JSON"),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Output JSONL"),
    all_attempts: bool = typer.Option(False, "--all", help="Include failed/unscored attempts"),
    include_saturated: bool = typer.Option(
        False, "--include-saturated", help="Include all-pass / zero-pass cases"),
    fmt: str = typer.Option("messages", "--format", help="messages (ShareGPT) | alpaca"),
    qc: bool = typer.Option(False, "--qc", help="Run rows through the QC filter"),
):
    """Export passing agent trials to a trainer-ready SFT dataset (+ provenance).

    Rejection sampling on the verifier: keeps verifier-passed attempts from
    frontier cases (0 < pass_rate < 1) and writes ShareGPT ``conversations`` the
    existing trainer consumes directly. A ``{out}.meta.json`` sidecar traces every
    line to its case id, attempt index and score.

    Example: praisonai-train data from-trials trials.json -o data/train.jsonl
             praisonai-train llm --dataset data/train.jsonl
    """
    from praisonai_train.data import export_trials

    out_path = out or f"{Path(report).stem}.jsonl"
    summary = export_trials(
        report, out_path,
        only_passed=not all_attempts,
        frontier_only=not include_saturated,
        format=fmt,
        qc=qc,
    )
    typer.echo(f"\n─── from-trials: {report} ───")
    typer.echo(f"  {summary}")
    typer.echo(f"  wrote {summary.written} rows -> {out_path}")
    typer.echo(f"  provenance -> {out_path}.meta.json")
    if summary.written == 0:
        if summary.qc_drops:
            # QC removed every emitted row: name the actual reasons rather than
            # guessing. ``low_script_purity`` here means the target-script floor
            # rejected the trajectory — see 'script_range' in validate.yaml.
            typer.echo(f"error: no rows exported — QC dropped all rows: "
                       f"{summary.qc_drops}", err=True)
        else:
            typer.echo("error: no rows exported — check --all/--include-saturated or "
                       "whether the report has passing, tool-free attempts", err=True)
        raise typer.Exit(1)


@app.command("from-docs")
def from_docs_cmd(
    files: list[str] = typer.Argument(..., help="PDF, .txt, .md, .rst or .html files"),
    out: str = typer.Option(..., "--out", "-o", help="Output JSONL"),
    fmt: str = typer.Option("qa", "--format", help="qa (instruction/input/output) | sft (messages)"),
    model: str = typer.Option("llama3.2", "--model", "-m", help="Chat model on the endpoint"),
    endpoint: Optional[str] = typer.Option(
        None, "--endpoint", help="OpenAI-compatible base URL (default: OPENAI_BASE_URL or local Ollama)"),
    pairs: int = typer.Option(3, "--pairs", help="Q&A pairs asked per chunk"),
    chunk_size: int = typer.Option(3000, "--chunk-size", help="Characters per chunk"),
    overlap: int = typer.Option(200, "--overlap", help="Characters shared by neighbouring chunks"),
    max_rows: Optional[int] = typer.Option(None, "--max-rows", help="Stop after N rows"),
    min_grounded: float = typer.Option(0.6, "--min-grounded", help="Share of the answer's words that must be in the chunk"),
    system: Optional[str] = typer.Option(None, "--system", help="System prompt added to sft rows"),
):
    """Turn documents into Q&A training data with any OpenAI-compatible model.

    Local Ollama by default; set OPENAI_BASE_URL / OPENAI_API_KEY (or --endpoint)
    for another server. Answers not found in the document are dropped. The rows
    load directly in `praisonai-train llm` SFT; a provenance file is written to
    OUT.meta.json.

    Example: praisonai-train from-docs manual.pdf notes.md -o data.jsonl --model llama3.2
             praisonai-train llm -c config.yaml   # dataset: [{name: data.jsonl}]
    """
    import os
    import tempfile

    from praisonai_train.data import from_docs

    def progress(done: int, total: int) -> None:
        typer.echo(f"  chunk {done}/{total}", err=True)

    try:
        rows, stats = from_docs.build_rows(
            files, fmt=fmt, model=model, endpoint=endpoint, pairs_per_chunk=pairs,
            chunk_size=chunk_size, overlap=overlap, max_rows=max_rows,
            min_grounded=min_grounded, system=system, on_chunk=progress)
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(f"\n─── from-docs: {len(files)} file(s) ───")
    typer.echo(f"  chunks={stats['chunks']}  rows={stats['rows']}  duplicates={stats['duplicates']}  "
               f"ungrounded={stats['ungrounded']}  failed_chunks={stats['failed_chunks']}")
    if not rows:
        typer.echo("error: no rows generated; nothing written. Try a larger model, "
                   "a lower --min-grounded, or more text.", err=True)
        raise typer.Exit(1)
    target = _resolve_replace_target(out)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(Path(target).parent), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _apply_replacement_mode(tmp, target)
    os.replace(tmp, target)
    Path(f"{out}.meta.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    typer.echo(f"  wrote {len(rows)} rows -> {out}")
    typer.echo(f"  provenance -> {out}.meta.json")


@app.command("validate")
def validate_data(
    dataset: Optional[str] = typer.Argument(None, help="Dataset JSONL to validate"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="YAML config"),
    out: Optional[str] = typer.Option(None, "--out", "-o", help="Write filtered JSONL here"),
    no_near_dup: bool = typer.Option(False, "--no-near-dup", help="Skip the O(n^2) near-dup pass"),
):
    """Quality-check a dataset (dedup, boilerplate/refusal, script purity, diversity).

    Script purity is off unless the config sets 'script_range' to the target
    Unicode block of your language (e.g. [2944, 3071] for Tamil, [65, 591] for
    Latin); outputs below 'script_drop' are then dropped as 'low_script_purity'.
    See praisonai_train/setup/validate.yaml.

    Example: praisonai-train validate data.jsonl --out clean.jsonl
             praisonai-train validate --config qc.yaml
    """
    from praisonai_train.data import score

    cfg = _load_cfg(config)
    path = dataset or cfg.get("input")
    if not path:
        typer.echo("error: provide a dataset path or 'input' in config", err=True)
        raise typer.Exit(1)
    if no_near_dup:
        cfg["near_dup"] = False
    rows, bad = [], 0
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
                typer.echo(f"  ⚠ skipping malformed JSON on line {lineno}", err=True)
    if bad:
        typer.echo(f"  ⚠ skipped {bad} malformed line(s)", err=True)
    result = score(rows, cfg)

    typer.echo(f"\n─── QC: {path} ───")
    typer.echo(f"  in={result['in']}  kept={result['kept_n']} "
               f"({100 * result['kept_n'] / max(result['in'], 1):.1f}%)")
    typer.echo(f"  drops: {result['drops']}")
    typer.echo(f"  flags: {result['flags']}")
    typer.echo(f"  metrics: {result['metrics']}")
    if result["warnings"]:
        for w in result["warnings"]:
            typer.echo(f"  ⚠ {w}")
    else:
        typer.echo("  ✓ no diversity warnings")

    out_path = out or cfg.get("output")
    if out_path:
        # Write to a sibling temp file and atomically replace the destination only
        # when at least one row survived QC (mirrors `dedup`/`generate`). This means
        # (a) an --out that aliases the input is never truncated to 0 bytes when
        # everything is dropped — the existing corpus is left intact — and (b) a
        # crash mid-write can't leave a partial file a downstream job mistakes for
        # a result.
        import os
        import tempfile

        replace_target = _resolve_replace_target(out_path)
        out_dir = Path(replace_target).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(out_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                for r in result["kept"]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if result["kept_n"]:
                _apply_replacement_mode(tmp_name, replace_target)
                os.replace(tmp_name, replace_target)
            else:
                os.unlink(tmp_name)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        typer.echo(f"  wrote {result['kept_n']} filtered rows -> {out_path}")
    if result["kept_n"] == 0:
        typer.echo("error: no rows kept — all rows were dropped by QC "
                   f"({result['drops']}); any existing --out was left intact", err=True)
        raise typer.Exit(1)
