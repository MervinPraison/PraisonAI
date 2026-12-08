"""Start local LLM fine-tuning from praisonai-train itself.

Runs the trainer in the ``praison_env`` conda environment when conda has it,
otherwise with this Python. The trainer reads ``./config.yaml``, which the
caller writes first. Same steps as the legacy ``praisonai train`` dispatcher,
without needing praisonai-code or the praisonai wrapper.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
from typing import Callable, List, Mapping, Optional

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


class TrainingDepsMissing(ImportError):
    """The local fine-tuning stack (unsloth) is not installed."""


# `task:` values that train a sentence-embedding model instead of a chat model.
EMBEDDING_TASKS = frozenset({"embedding", "embeddings", "sentence-embedding"})
# `task:` values that train a reranker (cross-encoder).
RERANKER_TASKS = frozenset({"reranker", "rerank", "cross-encoder", "crossencoder"})
_EMBEDDING_TRAINER = "praisonai_train.train.embedding.trainer"
# `task:` value -> trainer module run with `python -m <module> train`.
TASK_MODULES = {
    **{t: _EMBEDDING_TRAINER for t in EMBEDDING_TASKS},
    **{t: "praisonai_train.train.reranker.trainer" for t in RERANKER_TASKS},
}
# Task trainers that run on plain sentence-transformers, so unsloth is not
# required where they run (the embedding trainer uses it when present).
_NO_UNSLOTH_TASKS = EMBEDDING_TASKS | RERANKER_TASKS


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
    return str(config.get("task") or "").strip().lower()


def trainer_invocation(config: Mapping) -> List[str]:
    """Arguments after ``python -u`` that start the right trainer for the model."""
    module = TASK_MODULES.get(_task(config))
    if module:
        return ["-m", module, "train"]
    if wants_vision_trainer(config):
        import praisonai_train

        root = os.path.dirname(os.path.abspath(praisonai_train.__file__))
        return [os.path.join(root, "train_vision.py"), "train"]
    return ["-m", "praisonai_train.train.llm.trainer", "train"]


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


def launch(config: Mapping) -> None:
    """Run the trainer for ``config``; raises ``CalledProcessError`` if it fails.

    Embedding training uses the current Python with the embedding extra.
    LLM and vision training need unsloth where the trainer runs. When this Python lacks it, a
    ``praison_env`` conda env that has it still trains (it used to be refused
    before conda was ever checked); only when neither has it is
    ``TrainingDepsMissing`` raised.
    """
    invocation = trainer_invocation(config)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if _task(config) in _NO_UNSLOTH_TASKS:
        _stream([sys.executable, "-u", *invocation], env)
        return
    conda_cmd = ["conda", "run", "--no-capture-output", "--name", _CONDA_ENV,
                 "python", "-u", *invocation]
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
