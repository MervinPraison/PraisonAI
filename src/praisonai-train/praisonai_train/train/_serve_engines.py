"""vLLM / SGLang serving with LoRA hot-swap.

Builds the real server command for a base (or merged) model plus LoRA adapters,
checks each adapter against the base model, and loads or unloads adapters in a
running server over HTTP. Neither engine is imported: vLLM runs as the ``vllm``
binary and SGLang as ``python -m sglang.launch_server``, so this module costs
nothing at import time.

Flags and endpoints (vLLM docs "LoRA Adapters", SGLang docs "LoRA Serving"):

* vLLM   ``vllm serve MODEL --enable-lora --lora-modules name=path --max-lora-rank R``;
  runtime ``POST /v1/load_lora_adapter`` / ``/v1/unload_lora_adapter`` need the server
  started with ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True``. Chat with ``model: <adapter name>``.
* SGLang ``python -m sglang.launch_server --model-path MODEL --enable-lora
  --lora-paths name=path --max-lora-rank R``; runtime ``POST /load_lora_adapter`` /
  ``/unload_lora_adapter`` need an admin key (``SGLANG_ADMIN_API_KEY``); ``SGLANG_PYTHON`` names a venv's python that has SGLang. Chat with
  ``model: <base>:<adapter name>``.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ENGINES = ("vllm", "sglang")
ADMIN_KEY_ENV = "SGLANG_ADMIN_API_KEY"
# vLLM rejects ranks outside this set (LoRAConfig.max_lora_rank).
_VLLM_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)

_INSTALL_HINTS = {
    "vllm": 'vLLM is not installed. Install it: pip install "praisonai-train[vllm]"  '
            "(or: pip install vllm; needs a CUDA GPU on Linux).",
    "sglang": 'SGLang is not installed. Install it: pip install "praisonai-train[sglang]"  '
              '(or: pip install "sglang[all]"; needs a CUDA GPU on Linux).',
}


@dataclass
class ServePlan:
    engine: str
    argv: List[str]
    env: Dict[str, str] = field(default_factory=dict)  # extra variables, never secrets

    def display(self) -> str:
        env = "".join(f"{k}={shlex.quote(v)} " for k, v in self.env.items())
        return env + " ".join(shlex.quote(a) for a in self.argv)


# ---- adapters ----------------------------------------------------------- #
def read_adapter_info(path) -> Tuple[str, int]:
    """Return ``(base_model_name_or_path, r)`` from an adapter's adapter_config.json."""
    cfg = Path(path) / "adapter_config.json"
    if not cfg.is_file():
        raise ValueError(f"No adapter_config.json in {path}: not a LoRA adapter folder.")
    try:
        data = json.loads(cfg.read_text())
        return str(data["base_model_name_or_path"]), int(data["r"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{cfg} lacks base_model_name_or_path or r ({exc}).") from exc


def parse_lora_specs(specs: Sequence[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name.strip() or not path.strip():
            raise ValueError(f"Bad --lora '{spec}': use name=path.")
        name = name.strip()
        if any(name == n for n, _ in out):
            raise ValueError(f"Adapter name '{name}' given twice.")
        out.append((name, path.strip()))
    return out


def _norm_model(name: str) -> str:
    n = name.rstrip("/").split("/")[-1].lower()
    return re.sub(r"(-unsloth)?(-bnb)?-(4bit|8bit)$", "", n)


def base_models_match(a: str, b: str) -> bool:
    """Same model ignoring org (Qwen/ vs unsloth/), case and -bnb-4bit suffix."""
    return _norm_model(a) == _norm_model(b)


def round_rank(engine: str, rank: int) -> int:
    if engine != "vllm":
        return rank
    for allowed in _VLLM_RANKS:
        if allowed >= rank:
            return allowed
    raise ValueError(f"LoRA rank {rank} is above what vLLM supports ({_VLLM_RANKS[-1]}).")


def _model_identity(model: str) -> Optional[str]:
    """For a local merged folder, the base it was made from; else the id itself."""
    p = Path(model)
    if p.is_dir():
        try:
            return json.loads((p / "config.json").read_text()).get("_name_or_path") or None
        except (OSError, ValueError):
            return None
    return model


# ---- command ------------------------------------------------------------ #
def prepare(engine: str, model: str, loras: Sequence[Tuple[str, str]], *,
            host: str = "127.0.0.1", port: Optional[int] = None,
            max_lora_rank: Optional[int] = None,
            gpu_memory_utilization: Optional[float] = None,
            allow_hot_swap: bool = False, check_base: bool = True,
            extra_args: Sequence[str] = ()) -> ServePlan:
    """Validate adapters and build the server command. Pure: starts nothing."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Use one of: {', '.join(ENGINES)}.")
    ranks: List[int] = []
    identity = _model_identity(model) if check_base else None
    for name, path in loras:
        if not Path(path).exists():
            continue  # a Hub id: the engine downloads it, nothing to read here
        base, r = read_adapter_info(path)
        ranks.append(r)
        if identity and not base_models_match(base, identity):
            raise ValueError(
                f"Adapter '{name}' was trained on base model {base}, but you are serving "
                f"{model}. Serve the matching base or pass --skip-base-check.")
    need = max(ranks) if ranks else None
    if max_lora_rank is not None:
        if need is not None and max_lora_rank < need:
            raise ValueError(f"--max-lora-rank {max_lora_rank} is below an adapter's rank {need}.")
        rank = max_lora_rank
    elif need is not None:
        rank = round_rank(engine, need)
    else:
        rank = None
    if allow_hot_swap and rank is None and engine == "sglang":
        raise ValueError("SGLang needs --max-lora-rank when it starts with no adapter "
                         "(adapters loaded later must fit).")
    if port is None:
        port = 8000 if engine == "vllm" else 30000
    enable_lora = bool(loras) or allow_hot_swap
    env: Dict[str, str] = {}

    if engine == "vllm":
        argv = [_vllm_bin(), "serve", model, "--host", host, "--port", str(port)]
        if enable_lora:
            argv.append("--enable-lora")
        if loras:
            argv.append("--lora-modules")
            argv += [f"{n}={p}" for n, p in loras]
        if enable_lora and rank is not None:
            argv += ["--max-lora-rank", str(rank)]
        if gpu_memory_utilization is not None:
            argv += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
        if allow_hot_swap:
            env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    else:
        if allow_hot_swap and not os.environ.get(ADMIN_KEY_ENV):
            raise ValueError(f"SGLang hot-swap endpoints need an admin key: export {ADMIN_KEY_ENV} "
                             "before serving (and before `serve lora load`).")
        argv = [_sglang_python(), "-m", "sglang.launch_server", "--model-path", model,
                "--host", host, "--port", str(port)]
        if enable_lora:
            argv.append("--enable-lora")
        if loras:
            argv.append("--lora-paths")
            argv += [f"{n}={p}" for n, p in loras]
        if enable_lora and rank is not None:
            argv += ["--max-lora-rank", str(rank)]
        if enable_lora and not loras:
            argv += ["--lora-target-modules", "all"]
        if gpu_memory_utilization is not None:
            argv += ["--mem-fraction-static", str(gpu_memory_utilization)]
    argv += list(extra_args)
    return ServePlan(engine, argv, env)


def _sglang_python() -> str:
    """Interpreter that runs SGLang: $SGLANG_PYTHON (a venv that has it) or this one."""
    return os.environ.get("SGLANG_PYTHON") or sys.executable


def _vllm_bin() -> str:
    found = shutil.which("vllm")
    if found:
        return found
    sibling = Path(sys.executable).parent / "vllm"
    return str(sibling) if sibling.exists() else "vllm"


def ensure_installed(engine: str) -> None:
    """Raise RuntimeError naming the install command when the engine is absent."""
    if engine == "vllm":
        ok = bool(shutil.which("vllm")) or (Path(sys.executable).parent / "vllm").exists() \
            or importlib.util.find_spec("vllm") is not None
    elif os.environ.get("SGLANG_PYTHON"):
        probe = subprocess.run(
            [_sglang_python(), "-c", "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('sglang') else 1)"],
            capture_output=True)
        ok = probe.returncode == 0
        if not ok:
            raise RuntimeError(f"SGLANG_PYTHON={_sglang_python()} cannot import sglang. "
                               + _INSTALL_HINTS["sglang"])
    else:
        ok = importlib.util.find_spec("sglang") is not None
    if not ok:
        raise RuntimeError(_INSTALL_HINTS[engine])


def start(plan: ServePlan) -> "subprocess.Popen":
    ensure_installed(plan.engine)
    return subprocess.Popen(plan.argv, env={**os.environ, **plan.env})


# ---- hot swap ----------------------------------------------------------- #
_PATHS = {
    "vllm": ("/v1/load_lora_adapter", "/v1/unload_lora_adapter"),
    "sglang": ("/load_lora_adapter", "/unload_lora_adapter"),
}


def _fetch_server(url: str, path: str, *, timeout: float, **kwargs):
    from httpx import InvalidURL, RequestError
    from praisonaiagents.tools.url_safety import UnsafeURLError, safe_fetch

    # The operator supplies the base URL. Keep private endpoints usable and
    # limit each operation to that endpoint.
    target = url.rstrip("/") + path
    try:
        return safe_fetch(target, allow_local=True, max_redirects=0, timeout=timeout, **kwargs)
    except (InvalidURL, RequestError, UnsafeURLError) as exc:
        raise RuntimeError(f"Cannot reach the server at {url}: {exc}. Is it running?") from exc


def _post(url: str, engine: str, path: str, body: dict, timeout: float = 120) -> str:
    headers = {}
    key = os.environ.get(ADMIN_KEY_ENV)
    if engine == "sglang" and key:
        headers["Authorization"] = f"Bearer {key}"
    response = _fetch_server(url, path, method="POST", json=body, headers=headers, timeout=timeout)
    detail = response.content.decode("utf-8", "replace").strip()
    if response.is_success:
        return detail

    status = response.status_code
    if engine == "vllm" and status == 404:
        hint = ("The server has no runtime LoRA endpoint: start it with "
                "`serve --allow-hot-swap` (VLLM_ALLOW_RUNTIME_LORA_UPDATING=True).")
    elif engine == "sglang" and status in (401, 403):
        hint = f"SGLang needs the admin key: export {ADMIN_KEY_ENV} on both sides."
    else:
        hint = ""
    raise RuntimeError(f"{response.request.url} answered HTTP {status}. {detail[:300]} {hint}".strip())


def lora_load(url: str, engine: str, name: str, path: str) -> str:
    return _post(url, engine, _PATHS[engine][0], {"lora_name": name, "lora_path": path})


def lora_unload(url: str, engine: str, name: str) -> str:
    return _post(url, engine, _PATHS[engine][1], {"lora_name": name})


def list_models(url: str, timeout: float = 30) -> List[str]:
    """Model ids a running server lists at /v1/models (base model plus adapters on vLLM)."""
    response = _fetch_server(url, "/v1/models", timeout=timeout)
    if not response.is_success:
        raise RuntimeError(
            f"Cannot reach the server at {url}: HTTP {response.status_code} {response.reason_phrase}. Is it running?"
        )
    return [m["id"] for m in response.json().get("data", [])]
