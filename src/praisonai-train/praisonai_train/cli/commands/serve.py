"""``praisonai-train serve`` — run (or benchmark) a trained GGUF model with MTP.

Serves a trained Gemma-4 model through llama.cpp's OpenAI-compatible endpoint,
automatically fetching the matching stock Multi-Token-Prediction drafter for
lossless self-speculative decoding. Non Gemma-4 families fall back to plain
serving with a clear message.

    praisonai-train serve --gguf model.gguf
    praisonai-train serve -d lora_model --benchmark
    praisonai-train serve --gguf model.gguf --no-mtp-draft --port 9000
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import List, Optional

import typer
from typer.core import TyperGroup

from praisonai_train.cli.commands.train import app


class _ServeGroup(TyperGroup):
    """`serve` runs the server by default; `serve lora ...` is a subcommand group."""

    def parse_args(self, ctx, args):
        if not args or args[0] not in self.commands:
            args = ["run", *args]
        return super().parse_args(ctx, args)


serve_app = typer.Typer(cls=_ServeGroup, help="Serve a trained model (llama.cpp, vLLM or SGLang) "
                        "or hot-swap LoRA adapters: serve [OPTIONS] | serve lora load|unload")
lora_app = typer.Typer(help="Load or unload a LoRA adapter in a RUNNING vLLM / SGLang server")
serve_app.add_typer(lora_app, name="lora")
app.add_typer(serve_app, name="serve")


def _find_gguf(model_dir: Path) -> Optional[Path]:
    """Best-effort: locate a single target GGUF inside a model directory.

    Skips MTP drafter files (``mtp-*`` / files under an ``MTP/`` dir) so we don't
    accidentally serve the drafter as the target.
    """
    candidates = [
        p for p in sorted(model_dir.rglob("*.gguf"))
        if not p.name.lower().startswith("mtp-") and "MTP" not in p.parts
    ]
    return candidates[0] if candidates else None


def _recover_model_name(cfg: dict, base_model: Optional[str], model_dir: Optional[Path]) -> Optional[str]:
    """Recover the base model name (drives MTP resolution), mirroring train_export."""
    model_name = base_model or cfg.get("model_name") or cfg.get("model")
    if not model_name and model_dir is not None:
        cfg_json = model_dir / "config.json"
        if cfg_json.exists():
            try:
                model_name = json.loads(cfg_json.read_text()).get("_name_or_path")
            except (json.JSONDecodeError, OSError):
                model_name = None
    return model_name


@serve_app.command("run")
def train_serve(
    model_dir: Optional[str] = typer.Option(
        None, "--model-dir", "-d", help="Directory of the trained model (GGUF auto-detected)"),
    gguf: Optional[str] = typer.Option(
        None, "--gguf", help="Path to the target GGUF to serve"),
    config: Optional[str] = typer.Option(
        None, "--config", "-c", help="Optional config.yaml (for base model / MTP knobs)"),
    base_model: Optional[str] = typer.Option(
        None, "--base-model", help="Base model id (for MTP drafter selection)"),
    mtp_draft: bool = typer.Option(
        True, "--mtp-draft/--no-mtp-draft",
        help="Use the stock MTP drafter (auto: on if the family supports it)"),
    spec_draft_n_max: Optional[int] = typer.Option(
        None, "--spec-draft-n-max",
        help="Max tokens the MTP drafter proposes per step (default: 3 for Qwen4 on one "
             "GPU, else 2; use 2 on CPU/Apple Silicon, 1 across several GPUs)"),
    port: Optional[int] = typer.Option(None, "--port", help="Server port (default 8080 llama.cpp, 8000 vLLM, 30000 SGLang)"),
    ngl: int = typer.Option(99, "--ngl", help="Number of layers to offload to GPU"),
    benchmark: bool = typer.Option(
        False, "--benchmark", help="Run a one-shot speed benchmark instead of serving"),
    model: Optional[str] = typer.Argument(
        None, help="vllm/sglang: base model id or merged model folder to serve"),
    engine: str = typer.Option(
        "llamacpp", "--engine", help="llamacpp (GGUF, default), vllm or sglang"),
    lora: Optional[List[str]] = typer.Option(
        None, "--lora", help="vllm/sglang: adapter as name=path (repeatable)"),
    max_lora_rank: Optional[int] = typer.Option(
        None, "--max-lora-rank", help="vllm/sglang: default is read from the adapters' adapter_config.json"),
    gpu_memory_utilization: Optional[float] = typer.Option(
        None, "--gpu-memory-utilization",
        help="vllm: fraction of GPU memory (--gpu-memory-utilization); sglang: --mem-fraction-static"),
    allow_hot_swap: bool = typer.Option(
        False, "--allow-hot-swap", help="vllm/sglang: allow `serve lora load/unload` on this server "
        "(vLLM: sets VLLM_ALLOW_RUNTIME_LORA_UPDATING=True; SGLang: needs SGLANG_ADMIN_API_KEY)"),
    skip_base_check: bool = typer.Option(
        False, "--skip-base-check", help="vllm/sglang: serve adapters even if their base model differs"),
    host: str = typer.Option("127.0.0.1", "--host", help="vllm/sglang: bind address (0.0.0.0 opens it to the network; the hot-swap endpoints have no auth)"),
    extra_arg: Optional[List[str]] = typer.Option(
        None, "--extra-arg", help="vllm/sglang: one more engine flag, passed as is (repeatable)"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="vllm/sglang: print the exact command and stop"),
):
    """Serve or benchmark a trained GGUF model with MTP fast inference.

    Determines the target GGUF (from --gguf or --model-dir), recovers the base
    model name (from --config / --base-model / config.json), fetches the matching
    stock MTP drafter when supported, then serves via llama-server (OpenAI API) or
    runs a one-shot llama-cli benchmark.
    """
    from praisonai_train.cli.output.console import get_output_controller
    from praisonai_train.train import _llamacpp, _mtp

    output = get_output_controller()

    if engine != "llamacpp":
        _serve_engine(output, engine, model, lora or [], port=port,
                      host=host, max_lora_rank=max_lora_rank, gpu=gpu_memory_utilization,
                      allow_hot_swap=allow_hot_swap, check_base=not skip_base_check,
                      extra=[a for e in (extra_arg or []) for a in shlex.split(e)],
                      dry_run=dry_run)
        return

    # ---- Resolve the target GGUF ---------------------------------------- #
    model_dir_path = Path(model_dir) if model_dir else None
    if gguf:
        target = Path(gguf)
        if not target.exists():
            output.print_error(
                f"GGUF not found: {gguf}",
                remediation="Pass --gguf pointing at your exported model .gguf.",
            )
            raise typer.Exit(1)
    elif model_dir_path:
        if not model_dir_path.exists():
            output.print_error(
                f"Model directory not found: {model_dir}",
                remediation="Pass --model-dir pointing at your trained/exported model.",
            )
            raise typer.Exit(1)
        target = _find_gguf(model_dir_path)
        if target is None:
            output.print_error(
                f"No .gguf found under {model_dir}",
                remediation="Export to GGUF first (praisonai-train export gguf ...) or pass --gguf.",
            )
            raise typer.Exit(1)
    else:
        output.print_error(
            "Nothing to serve: provide --gguf or --model-dir.",
            remediation="e.g. praisonai-train serve --gguf model.gguf",
        )
        raise typer.Exit(1)

    # ---- Load optional config, recover model name ----------------------- #
    cfg: dict = {}
    if config:
        import yaml
        cfg = yaml.safe_load(Path(config).read_text()) or {}
    model_name = _recover_model_name(cfg, base_model, model_dir_path)

    if spec_draft_n_max is None:
        spec_draft_n_max = _mtp.default_draft_n_max(model_name)

    # ---- Decide on the MTP drafter -------------------------------------- #
    draft_path: Optional[Path] = None
    if mtp_draft:
        if not model_name:
            output.print_warning(
                "Could not determine the base model name, so MTP support can't be "
                "checked — serving without a drafter. Pass --base-model to enable MTP."
            )
        elif not _mtp.is_mtp_supported(model_name, discover=True):
            output.print_warning(
                f"No published MTP drafter found for '{model_name}'. "
                "Serving without a drafter."
            )
        else:
            try:
                dest = (model_dir_path or target.parent)
                typer.echo(f"Fetching stock MTP drafter for {model_name} ...")
                draft_path = _mtp.fetch_drafter(model_name, dest)
                typer.echo(f"  drafter -> {draft_path}")
            except Exception as exc:  # optional speed-up: hub/network/disk errors
                output.print_warning(   # must not stop the target model serving
                    f"Could not fetch the MTP drafter ({exc}). Serving without it."
                )
                draft_path = None

    # ---- Serve or benchmark --------------------------------------------- #
    try:
        if benchmark:
            typer.echo(
                f"Benchmarking {target}"
                + (f" with MTP drafter {draft_path.name}" if draft_path else " (no MTP)")
                + " ..."
            )
            result = _llamacpp.benchmark(
                str(target),
                draft_gguf=str(draft_path) if draft_path else None,
                spec_draft_n_max=spec_draft_n_max,
                ngl=ngl,
            )
            tps = result.get("tokens_per_sec")
            acc = result.get("accept_rate")
            typer.echo(
                f"tokens/sec: {tps:.1f}" if isinstance(tps, (int, float))
                else "tokens/sec: (unparsed)"
            )
            if acc is not None:
                typer.echo(f"draft acceptance: {acc * 100:.1f}%")
            typer.echo(f"MTP: {'on' if result.get('mtp') else 'off'}")
        else:
            proc = _llamacpp.serve(
                str(target),
                draft_gguf=str(draft_path) if draft_path else None,
                spec_draft_n_max=spec_draft_n_max,
                port=port or 8080,
                ngl=ngl,
            )
            typer.echo(f"llama-server running (pid {proc.pid}). Press Ctrl-C to stop.")
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                typer.echo("\nStopped.")
    except (ValueError, RuntimeError) as exc:
        output.print_error(str(exc))
        raise typer.Exit(1)


def _serve_engine(output, engine, model, loras, *, port, host, max_lora_rank, gpu,
                  allow_hot_swap, check_base, extra, dry_run):
    from praisonai_train.train import _serve_engines as se

    try:
        if not model:
            raise ValueError(f"Nothing to serve: give a model, e.g. praisonai-train serve "
                             f"--engine {engine} Qwen/Qwen3-0.6B --lora name=./adapter")
        plan = se.prepare(engine, model, se.parse_lora_specs(loras), host=host,
                          port=port, max_lora_rank=max_lora_rank,
                          gpu_memory_utilization=gpu, allow_hot_swap=allow_hot_swap,
                          check_base=check_base, extra_args=extra)
        if dry_run:
            typer.echo(plan.display())
            return
        proc = se.start(plan)
    except (ValueError, RuntimeError) as exc:
        output.print_error(str(exc))
        raise typer.Exit(1)
    typer.echo(f"{engine} server running (pid {proc.pid}). Press Ctrl-C to stop.")
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        typer.echo("\nStopped.")


def _lora_call(fn, *args):
    from praisonai_train.cli.output.console import get_output_controller
    try:
        typer.echo(fn(*args) or "ok")
    except RuntimeError as exc:
        get_output_controller().print_error(str(exc))
        raise typer.Exit(1)


@lora_app.command("load")
def lora_load_cmd(
    url: str = typer.Option("http://localhost:8000", "--url", help="Running server base URL"),
    name: str = typer.Option(..., "--name", help="Adapter name clients will request"),
    path: str = typer.Option(..., "--path", help="Adapter folder (as the server sees it)"),
    engine: str = typer.Option("vllm", "--engine", help="vllm or sglang"),
):
    """Load an adapter into a running server (it must allow hot-swap)."""
    from praisonai_train.train import _serve_engines as se
    _lora_call(se.lora_load, url, engine, name, path)


@lora_app.command("unload")
def lora_unload_cmd(
    url: str = typer.Option("http://localhost:8000", "--url", help="Running server base URL"),
    name: str = typer.Option(..., "--name", help="Adapter name to remove"),
    engine: str = typer.Option("vllm", "--engine", help="vllm or sglang"),
):
    """Unload an adapter from a running server."""
    from praisonai_train.train import _serve_engines as se
    _lora_call(se.lora_unload, url, engine, name)
