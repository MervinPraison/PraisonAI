"""``praisonai-train checkpoints`` and ``generate`` — what to do after a run.

Two questions every fine-tune ends with, neither of which had an answer:

* **What did it save?** After an interrupted run there was no way to find the
  checkpoints without `ls`, and ``export --model-dir`` requires you to already
  know the path.
* **Did it work?** ``TrainModel.inference()`` has existed for a while with no
  caller anywhere in the package, and ``serve --benchmark`` measures tokens per
  second without showing a single token. The only way to see output was to
  write Python.

    praisonai-train checkpoints
    praisonai-train checkpoints -d outputs --json
    praisonai-train infer -d lora_model "Summarise this release."
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import typer

from praisonai_train.cli.commands.train import app

_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


def _out():
    from praisonai_train.cli.output.console import get_output_controller
    return get_output_controller()


def find_checkpoints(root: Path):
    """Saved checkpoints under `root`, newest step first.

    Matches `checkpoint-<n>` exactly, so a directory a user happened to call
    `checkpoint-final` is not reported as step 0.
    """
    if not root.is_dir():
        return []
    found = []
    for child in sorted(root.iterdir()):
        m = _CHECKPOINT.match(child.name)
        if not m or not child.is_dir():
            continue
        size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
        found.append({"step": int(m.group(1)), "path": str(child), "bytes": size})
    return sorted(found, key=lambda c: c["step"], reverse=True)


@app.command("checkpoints")
def checkpoints(
    model_dir: Path = typer.Option(Path("outputs"), "--model-dir", "-d",
                                   help="Directory the run wrote to."),
    as_json: bool = typer.Option(False, "--json", "-j"),
):
    """List the checkpoints a run saved."""
    found = find_checkpoints(model_dir)
    if as_json:
        typer.echo(json.dumps(found, indent=2))
        return
    if not found:
        _out().print_error(
            f"No checkpoints in {model_dir}",
            remediation="Set save_steps in the config, or pass --model-dir to "
                        "the directory the run used (output_dir).")
        raise typer.Exit(1)
    for c in found:
        typer.echo(f"  checkpoint-{c['step']:<8} {c['bytes'] / 1e9:6.2f} GB  {c['path']}")
    typer.echo(f"\n{len(found)} checkpoint(s); newest is step {found[0]['step']}.")


def base_model_of(model_dir) -> Optional[str]:
    """The model a saved folder was trained from: the adapter's base, or the
    folder itself for full/merged weights. None when neither file is there."""
    model_dir = Path(model_dir)
    adapter = model_dir / "adapter_config.json"
    if adapter.is_file():
        try:
            return json.loads(adapter.read_text()).get("base_model_name_or_path")
        except (OSError, ValueError):
            return None
    return str(model_dir) if (model_dir / "config.json").is_file() else None


def infer_messages(prompt, system=None):
    """The chat sent by ``infer``: an optional system turn, then the prompt."""
    messages = [{"role": "system", "content": system}] if system else []
    return messages + [{"role": "user", "content": prompt}]


@app.command("infer")
def infer(
    prompt: str = typer.Argument(..., help="What to send the model."),
    model_dir: Path = typer.Option(Path("lora_model"), "--model-dir", "-d",
                                   exists=True, help="A trained adapter or model."),
    max_new_tokens: int = typer.Option(256, "--max-new-tokens"),
    temperature: float = typer.Option(0.7, "--temperature"),
    max_seq_length: int = typer.Option(2048, "--max-seq-length"),
    load_in_4bit: Optional[bool] = typer.Option(
        None, "--load-in-4bit/--no-load-in-4bit",
        help="Override the precision. Default: the training config's, else 4-bit."),
    system: Optional[str] = typer.Option(
        None, "--system", "-s",
        help="System message to send first. Use the one the model was trained with: "
             "a model trained with a system prompt answers like the base model without it."),
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", exists=True,
        help="The training config: reuses its chat template switches (enable_thinking...), "
             "loader and precision."),
):
    """Generate once from a model you just trained."""
    try:
        from transformers import TextStreamer
        from praisonai_train.train.llm.trainer import TrainModel
    except ImportError as exc:
        _out().print_error(
            "Inference dependencies not installed",
            remediation='pip install "praisonai-train[cuda]"')
        raise typer.Exit(1) from exc

    cfg = {}
    if config is not None:
        import yaml
        cfg = yaml.safe_load(config.read_text()) or {}
    cfg.update(final_model_dir=str(model_dir), max_seq_length=max_seq_length)
    if load_in_4bit is not None:  # explicit flag wins; otherwise the config's
        cfg["load_in_4bit"] = load_in_4bit   # precision and its default apply
    cfg.setdefault("model_name", base_model_of(model_dir))
    # Same loader, processor unwrap, router-logit switch and template kwargs
    # as training: a multimodal/MoE model reloads the way it was trained.
    tm = TrainModel.for_export(cfg)
    tm.attach_loaded(*tm.load_model()).prepare_for_inference()
    # Streamed rather than returned in one lump: the first token is the answer
    # to "is this model alive", and on a large model it arrives long before the
    # last one.
    tm.generate_text(infer_messages(prompt, system), max_new_tokens=max_new_tokens,
                     temperature=temperature,
                     streamer=TextStreamer(tm.hf_tokenizer, skip_prompt=True,
                                           skip_special_tokens=True))