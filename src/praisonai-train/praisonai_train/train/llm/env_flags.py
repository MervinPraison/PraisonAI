"""`env:` (UNSLOTH_* flags) and `vllm_standby` as environment for the trainer.

unsloth reads these from os.environ when it is imported, so they are applied before
that import: locally, in every torchrun rank (the launcher passes its environment on)
and on a remote host (exported ahead of the run command).
"""

import re

_ENV_NAME = re.compile(r"UNSLOTH_[A-Z0-9_]+")
STANDBY = "UNSLOTH_VLLM_STANDBY"


def unsloth_env(config):
    """The UNSLOTH_* variables a config asks for, as strings; ValueError if not allowed."""
    raw = config.get("env")
    if raw is not None and not isinstance(raw, dict):
        raise ValueError("config 'env' must be a mapping of UNSLOTH_* flags, e.g. "
                         "env: {UNSLOTH_COMPILE_DISABLE: 1}.")
    out = {}
    for key, value in (raw or {}).items():
        if not isinstance(key, str) or not _ENV_NAME.fullmatch(key):
            raise ValueError(f"env: {key!r} refused; only UNSLOTH_* names (upper case) are "
                             f"allowed, e.g. UNSLOTH_COMPILE_DISABLE.")
        if isinstance(value, bool):
            value = "1" if value else "0"
        elif not isinstance(value, (str, int, float)):
            raise ValueError(f"env: {key} must be a string, number or true/false.")
        value = str(value)
        if "\0" in value:
            raise ValueError(f"env: {key} must not contain NUL.")
        out[key] = value
    if config.get("vllm_standby") is True:
        if out.get(STANDBY, "1") != "1":
            raise ValueError(f"vllm_standby: true contradicts env: {STANDBY}={out[STANDBY]}.")
        out[STANDBY] = "1"
    return out


def config_env(path):
    """Read the training environment from a YAML config before a process starts."""
    import yaml

    try:
        with open(path, encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read training config {path}: {exc}") from exc
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("Training config must be a mapping.")
    return unsloth_env(config)
