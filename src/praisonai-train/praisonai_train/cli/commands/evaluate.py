"""``praisonai-train eval`` -- did the fine-tune get better, measured.

Compare base and tuned models on the same evaluation rows and score them
against the reference answers. Generation uses the training chat template,
its stop tokens and greedy decoding.

    praisonai-train eval -c config.yaml
    praisonai-train eval -c config.yaml -d lora_model --base -n 100
    praisonai-train eval -c config.yaml --data heldout.jsonl --system "Route tickets."

Metrics live in ``praisonai_train.train.eval_metrics`` (shared with the
vision trainer); the row and report flow in ``praisonai_train.train.llm.eval``.
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Optional

import typer

from praisonai_train.cli.commands.train import app

logger = logging.getLogger(__name__)


def _out():
    from praisonai_train.cli.output.console import get_output_controller
    return get_output_controller()


def load_generator(cfg, weights, *, base=False):
    """Load `weights` the way ``infer`` does; returns (generate, count_tokens,
    close). `base` reloads the starting checkpoint with the training chat
    template, so both models see the same prompt format."""
    from praisonai_train.train.llm.trainer import TrainModel

    conf = dict(cfg, final_model_dir=str(weights))
    tm = TrainModel.for_export(conf)
    tm.attach_loaded(*tm.load_model()).prepare_for_inference()
    if base:
        tm.use_training_template()

    def generate(messages, max_new_tokens):
        return tm.generate_text(messages, max_new_tokens=max_new_tokens, temperature=0.0)

    def count_tokens(text):
        return len(tm.hf_tokenizer.encode(text or "", add_special_tokens=False))

    def close():
        tm.model = None
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return generate, count_tokens, close


@app.command("eval")
def eval_command(
    config: Path = typer.Option(..., "--config", "-c", exists=True,
                                help="The training config: dataset, model_name, template, precision."),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", "-d",
        help="The trained adapter or model. Default: the config's final_model_dir, else lora_model."),
    base: bool = typer.Option(False, "--base",
                              help="Also run the base model (model_name) and print base -> tuned."),
    data: Optional[str] = typer.Option(
        None, "--data", help="Evaluation rows from a JSON/JSONL file or a Hugging Face dataset. "
                             "Default: the config's dataset."),
    split: Optional[str] = typer.Option(
        None, "--split", help="Dataset split to read (e.g. test)."),
    n: int = typer.Option(50, "-n", "--n", min=1, help="Rows to evaluate."),
    sample: bool = typer.Option(False, "--sample",
                                help="Random sample from --data, --split, or a config without val_split_ratio."),
    seed: Optional[int] = typer.Option(
        None, "--seed", help="Sampling seed. A reconstructed validation split uses the training seed."),
    system: Optional[str] = typer.Option(
        None, "--system", "-s", help="System message to send first (as in infer)."),
    max_new_tokens: Optional[int] = typer.Option(
        None, "--max-new-tokens",
        help="Default: the config's max_new_tokens, else twice the reference length."),
    max_seq_length: Optional[int] = typer.Option(None, "--max-seq-length"),
    load_in_4bit: Optional[bool] = typer.Option(
        None, "--load-in-4bit/--no-load-in-4bit",
        help="Override the precision. Default: the training config's."),
    strict_json: bool = typer.Option(
        False, "--strict-json",
        help="Score a ```json fenced answer as invalid JSON (for a model trained to "
             "emit bare JSON). Default: the fence is allowed."),
    out: Path = typer.Option(Path("eval.json"), "--out", "-o", help="Where to write the report."),
):
    """Score a fine-tune on evaluation rows, optionally against its base model."""
    import yaml

    from praisonai_train.cli.commands.run import base_model_of
    from praisonai_train.train.llm import eval as ev

    cfg = yaml.safe_load(config.read_text()) or {}
    if "model" in cfg and "model_name" not in cfg:
        cfg["model_name"] = cfg["model"]
    tuned_dir = model_dir or Path(cfg.get("final_model_dir") or "lora_model")
    if not tuned_dir.exists():
        _out().print_error(f"No trained model at {tuned_dir}",
                           remediation="Pass --model-dir to the folder training saved.")
        raise typer.Exit(1)
    if max_seq_length is not None:
        cfg["max_seq_length"] = max_seq_length
    cfg.setdefault("max_seq_length", 2048)
    if load_in_4bit is not None:
        cfg["load_in_4bit"] = load_in_4bit
    if not cfg.get("model_name"):
        cfg["model_name"] = base_model_of(tuned_dir)
    base_source = cfg["model_name"]
    if base and (not base_source or Path(base_source).expanduser().resolve() == tuned_dir.resolve()):
        _out().print_error("--base needs a checkpoint distinct from the tuned model",
                           remediation="Set model_name to the original base checkpoint in the config.")
        raise typer.Exit(1)

    try:
        examples, source, warnings = ev.eval_examples(
            cfg, n=n, data=data, split=split, system=system, sample=sample, seed=seed)
    except (ValueError, ImportError, OSError) as exc:
        _out().print_error(f"Could not read the eval rows: {exc}")
        raise typer.Exit(1) from exc
    for w in warnings:
        typer.echo(f"WARNING: {w}")
    if not examples:
        _out().print_error("No rows to evaluate (none had an assistant answer).")
        raise typer.Exit(1)
    typer.echo(f"Evaluating {len(examples)} rows from {source}.")

    budget = max_new_tokens or cfg.get("max_new_tokens")
    plan = ([("base", base_source, True)] if base else []) + [("tuned", tuned_dir, False)]
    results = {}
    for name, weights, is_base in plan:
        typer.echo(f"Loading {name}: {weights}")
        try:
            generate, count_tokens, close = load_generator(cfg, weights, base=is_base)
        except ImportError as exc:
            _out().print_error("Inference dependencies not installed",
                               remediation='pip install "praisonai-train[cuda]"')
            raise typer.Exit(1) from exc
        try:
            results[name] = ev.evaluate(examples, generate, max_new_tokens=budget,
                                        count_tokens=count_tokens,
                                        allow_fence=not strict_json)
        finally:
            close()

    report = ev.build_report(examples, results, source=source, warnings=warnings)
    report.update(config=str(config), model_dir=str(tuned_dir),
                  base_model=base_source if base else None)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    typer.echo(ev.format_report(report["models"]))
    typer.echo(f"\nWrote {out}")
    failed = [m for m, r in results.items() if r["errors"]]
    for m in failed:
        typer.echo(f"WARNING: {m}: {len(results[m]['errors'])} row(s) failed to generate "
                   f"(scored as empty); see errors in {out}.")
    if any(len(results[m]["errors"]) == len(examples) for m in failed):
        raise typer.Exit(1)
