"""Start local LLM fine-tuning from praisonai-train itself.

Runs the trainer in the ``praison_env`` conda environment when conda has it,
otherwise with this Python. The trainer reads the config file the caller
writes first (``config_path``; ``./config.yaml`` when none is given). Same steps as the legacy ``praisonai train`` dispatcher,
without needing praisonai-code or the praisonai wrapper.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from praisonai_train.train import backend
from praisonai_train.train.llm.methods import TRAINING_METHODS
from praisonai_train.train.llm.env_flags import unsloth_env
from praisonai_train.train.tasks import normalise, require

logger = logging.getLogger(__name__)

# Name markers of the classic vision checkpoints (Qwen2-VL, Llama-3.2-Vision...).
# A fallback only: an explicit `vision:` key decides first, and the model's
# config.json overrides a marker that turns out to name a text-only model.
_VISION_MARKERS = ("-vl-", "-vl", "vl-", "-vision-", "-vision", "vision-", "visionmodel")
# Config keys that only make sense for image training: setting one asks for it.
_VISION_DATA_KEYS = ("image_column", "vision_instruction")
# config.json keys that mark an image-token multimodal checkpoint.
_IMAGE_TOKEN_KEYS = ("image_token_id", "image_token_index", "image_token",
                     "vision_start_token_id", "mm_tokens_per_image")
_CONDA_ENV = "praison_env"
_PROBE_TIMEOUT_S = 120
_FSDP2_EXPORTS = ("merged_save_dir", "huggingface_save", "huggingface_save_gguf", "ollama_save")


class TrainingDepsMissing(ImportError):
    """The local fine-tuning stack (unsloth) is not installed."""


# Non-LLM tasks (embedding, reranker, ...) come from the task registry:
# each declares its `task:` names and trainer module (train/tasks.py).


def _bool_or_none(value) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off", ""):
        return False
    return None


def _offline() -> bool:
    return any(_bool_or_none(os.environ.get(k)) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def read_model_config(model_name: str, config: Mapping) -> Optional[dict]:
    """The model's raw ``config.json`` as a dict, or None when it cannot be read.

    A local folder is read directly; a Hub id fetches only ``config.json``
    through ``huggingface_hub`` (cache only when HF_HUB_OFFLINE is set). No
    torch or transformers import, and every failure (no package, offline,
    gated, 404, bad JSON) returns None so routing falls back to the name.
    """
    if not model_name:
        return None
    path = None
    if os.path.isdir(model_name):
        path = os.path.join(model_name, "config.json")
        if not os.path.isfile(path):
            return None
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            return None
        try:
            path = hf_hub_download(
                repo_id=model_name, filename="config.json",
                revision=config.get("revision") or None,
                token=config.get("hf_token") or None,
                local_files_only=_offline(),
            )
        except Exception as exc:  # offline, gated, missing repo, bad id
            logger.debug("config.json of %s not readable: %s", model_name, exc)
            return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.debug("config.json at %s not parsed: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def is_image_model_config(model_config: Optional[Mapping]) -> bool:
    """True when ``config.json`` describes a checkpoint that takes images.

    A ``vision_config`` block, or a ``*ForConditionalGeneration`` architecture
    that declares an image token. Whisper/T5 are ConditionalGeneration too,
    but declare no image token, so they stay text.
    """
    if not model_config:
        return False
    if model_config.get("vision_config"):
        return True
    archs = model_config.get("architectures") or []
    if not any(str(a).endswith("ForConditionalGeneration") for a in archs):
        return False
    scopes = [model_config, model_config.get("text_config") or {}]
    return any(isinstance(s, Mapping) and s.get(k) is not None
               for s in scopes for k in _IMAGE_TOKEN_KEYS)


def wants_vision_trainer(config: Mapping,
                         read_config: Optional[Callable[[str, Mapping], Optional[dict]]] = None
                         ) -> bool:
    """Route to train_vision.py (image training) or the LLM trainer.

    1. ``vision: true|false`` in the config decides.
    2. An image-only key (``image_column``, ``vision_instruction``) asks for it.
    3. A name without a vision marker trains as text. Newer natively
       multimodal models (Qwen3.5, Qwen4, Gemma 4) are trained as text by the
       LLM trainer unless image training is asked for, so config.json alone
       never moves them.
    4. A name with a marker goes to the vision trainer, unless its readable
       config.json shows the checkpoint takes no images.
    """
    explicit = _bool_or_none(config.get("vision"))
    if explicit is not None:
        return explicit
    if any(config.get(key) for key in _VISION_DATA_KEYS):
        return True
    model = str(config.get("model_name", ""))
    if not any(marker in model.lower() for marker in _VISION_MARKERS):
        return False
    model_config = (read_config or read_model_config)(model, config)
    if model_config is None:
        return True
    return is_image_model_config(model_config)


def _task(config: Mapping) -> str:
    return normalise(config.get("task"))


def trainer_invocation(config: Mapping) -> List[str]:
    """Arguments after ``python -u`` that start the right trainer for the model."""
    spec = require(_task(config))
    if spec:
        return ["-m", spec.trainer, "train"]
    if wants_vision_trainer(config):
        import praisonai_train

        root = os.path.dirname(os.path.abspath(praisonai_train.__file__))
        return [os.path.join(root, "train_vision.py"), "train"]
    return ["-m", "praisonai_train.train.llm.trainer", "train"]


def _nvidia_smi_list() -> str:
    """``nvidia-smi -L`` output, or "" when it cannot run."""
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                              timeout=_PROBE_TIMEOUT_S).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _valid_device(entry: str) -> bool:
    """One CUDA_VISIBLE_DEVICES entry CUDA accepts: an index >= 0 or a UUID."""
    if entry.startswith(("GPU-", "MIG-")):
        return True
    return entry.isdigit()


def visible_gpu_count() -> int:
    """CUDA GPUs this launch can use, without importing torch.

    ``CUDA_VISIBLE_DEVICES`` when set (what torchrun's ranks will see),
    otherwise ``nvidia-smi -L``; 0 when neither answers. Like CUDA, the list is
    read up to its first invalid entry: ``"0,-1,1"`` is one GPU.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        count = 0
        for entry in visible.split(","):
            if not _valid_device(entry.strip()):
                break
            count += 1
        return count
    return sum(1 for line in _nvidia_smi_list().splitlines() if line.startswith("GPU "))


def _mig_in_use() -> bool:
    """True when ``nvidia-smi -L`` lists MIG instances (one per process only)."""
    return any(line.strip().startswith("MIG ") for line in _nvidia_smi_list().splitlines())


def distributed_plan(config: Mapping, gpu_count: Optional[int] = None
                     ) -> Optional[Tuple[int, Dict[str, str]]]:
    """``(processes, extra env)`` for a multi-GPU run, or None for one process.

    ``num_gpus: N`` (N > 1) runs N data-parallel ranks under torchrun;
    ``fsdp2: true`` also sets ``UNSLOTH_FSDP2=1`` so unsloth shards the model
    with its native FSDP2 (unsloth/fsdp2_launch.py), on ``num_gpus`` or every
    visible GPU. Raises ValueError for a launch that cannot work.
    """
    fsdp2 = bool(_bool_or_none(config.get("fsdp2")))
    wanted = config.get("num_gpus")
    if not fsdp2 and wanted in (None, 1, "1"):
        return None
    what = "fsdp2: true" if fsdp2 else f"num_gpus: {wanted}"
    if backend.resolve(config, cuda=lambda: True) != "cuda":
        raise ValueError(f"{what} needs NVIDIA (CUDA) GPUs; MLX and CPU train on one device.")
    if require(_task(config)) or wants_vision_trainer(config):
        raise ValueError(f"{what} runs the LLM trainer only (not task: or vision training).")
    method = str(config.get("method", "sft")).lower()
    if TRAINING_METHODS.get(method, {}).get("multi_gpu") is False:
        raise ValueError(f"method '{method}' does not support {what}.")
    if _bool_or_none(config.get("fast_inference")):
        # unsloth/models/rl.py refuses vLLM rollouts under FSDP2; DDP would
        # start one vLLM engine per rank on the same GPUs.
        raise ValueError(f"{what} cannot run with fast_inference (vLLM); set fast_inference: false.")
    exports = [k for k in _FSDP2_EXPORTS if _bool_or_none(config.get(k)) or
               (k == "merged_save_dir" and config.get(k))]
    # An exported UNSLOTH_FSDP2 reaches every rank too: unsloth shards anyway.
    sharded = fsdp2 or os.environ.get("UNSLOTH_FSDP2", "").strip().lower() in (
        "1", "true", "yes", "on", "native")
    if sharded and exports:
        # Merging needs the whole model in one process; the trainer runs it on
        # rank 0 only, which an FSDP2-sharded model cannot do.
        raise ValueError(f"fsdp2 (fsdp2: true or UNSLOTH_FSDP2) saves the LoRA adapter "
                         f"only; drop {exports} and export from the saved adapter in a "
                         "single-GPU run.")
    if _mig_in_use():
        raise ValueError(f"{what} cannot run on MIG instances: CUDA gives each process one "
                         "MIG device, so torchrun's ranks cannot share them. Train on one "
                         "MIG instance, or disable MIG for multi-GPU training.")
    gpus = visible_gpu_count() if gpu_count is None else gpu_count
    try:
        nproc = gpus if wanted is None else int(wanted)
    except (TypeError, ValueError):
        raise ValueError(f"num_gpus must be a whole number, got {wanted!r}.") from None
    if nproc < 2:
        raise ValueError(f"{what} needs at least 2 GPUs, got {nproc} (visible: {gpus}).")
    if nproc > gpus:
        raise ValueError(f"num_gpus: {nproc} asks for more GPUs than visible: only {gpus}.")
    return nproc, ({"UNSLOTH_FSDP2": "1"} if fsdp2 else {})


def _stream(command: List[str], env: Mapping[str, str]) -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, env=dict(env))
    for line in process.stdout:
        print(line, end="")
    process.stdout.close()
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, command)


def _conda_has_env() -> bool:
    return _CONDA_ENV in subprocess.check_output(["conda", "env", "list"]).decode("utf-8")


def _conda_env_ready() -> bool:
    """True when ``praison_env`` exists, creating it once if conda is present."""
    try:
        if _conda_has_env():
            print(f"Conda environment '{_CONDA_ENV}' found.")
            return True
        print(f"Conda environment '{_CONDA_ENV}' not found. Setting it up...")
        from praisonai_train.setup.setup_conda_env import main as setup_conda_env

        setup_conda_env()
        return _conda_has_env()
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Conda not available or failed to check environment.")
        return False


def _conda_env_has_unsloth() -> bool:
    """True when an EXISTING ``praison_env`` can import unsloth.

    Used when this Python lacks unsloth: the trainer runs in the conda env, so
    that env is what must have it. It never creates the env (a multi-GB
    install is not a side effect of a missing package; ``praisonai-train``'s
    conda setup does that on request).
    """
    # The env runs `python -m praisonai_train...`, so it needs this package
    # too: an env made by the installer alone passed an unsloth-only probe and
    # then failed with ModuleNotFoundError.
    probe = ("import importlib.util as u,sys; "
             "sys.exit(0 if u.find_spec('unsloth') and u.find_spec('praisonai_train') else 1)")
    try:
        if not _conda_has_env():
            return False
        result = subprocess.run(
            ["conda", "run", "--name", _CONDA_ENV, "python", "-c", probe],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_PROBE_TIMEOUT_S)
        return result.returncode == 0
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False


def launch(config: Mapping, config_path=None) -> None:
    """Run the trainer for ``config``; raises ``CalledProcessError`` if it fails.

    Embedding training uses the current Python with the embedding extra.
    LLM and vision training need unsloth where the trainer runs. When this Python lacks it, a
    ``praison_env`` conda env that has it still trains (it used to be refused
    before conda was ever checked); only when neither has it is
    ``TrainingDepsMissing`` raised.
    """
    invocation = trainer_invocation(config)
    if config_path is not None:
        invocation = [*invocation, "--config", str(config_path)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", **unsloth_env(config)}
    plan = distributed_plan(config)
    if plan:  # torchrun's launcher, as a module: no torchrun script on PATH needed
        nproc, extra = plan
        invocation = ["-m", "torch.distributed.run", "--standalone",
                      f"--nproc-per-node={nproc}", *invocation]
        env.update(extra)
    spec = require(_task(config))
    if spec and not spec.needs_unsloth:
        _stream([sys.executable, "-u", *invocation], env)
        return
    conda_cmd = ["conda", "run", "--no-capture-output", "--name", _CONDA_ENV,
                 "python", "-u", *invocation]
    if (importlib.util.find_spec("unsloth") is not None
            and backend.resolve(config, cuda=lambda: False) == "mlx"):
        # A Mac training on MLX: praison_env is a Linux/CUDA setup, never used here.
        _stream([sys.executable, "-u", *invocation], env)
        return
    if importlib.util.find_spec("unsloth") is None:
        if not _conda_env_has_unsloth():
            raise TrainingDepsMissing(
                f"unsloth is not installed in this Python ({sys.executable}), and no "
                f"'{_CONDA_ENV}' conda environment has both unsloth and praisonai-train "
                f"(add it with: conda run -n {_CONDA_ENV} pip install praisonai-train)")
        print(f"unsloth not in this Python; training in conda environment '{_CONDA_ENV}'...")
        _stream(conda_cmd, env)  # no fallback: this Python cannot train
        return
    if _conda_env_ready():
        try:
            print("Attempting to run training using conda environment...")
            _stream(conda_cmd, env)
            return
        except subprocess.CalledProcessError as exc:
            print(f"Conda run failed with error: {exc}")
            print("Falling back to direct Python execution...")
    else:
        print("Conda environment not available, using direct Python execution...")
    _stream([sys.executable, "-u", *invocation], env)
