"""`env:` (UNSLOTH_* flags) and `vllm_standby` as environment for the trainer.

unsloth reads these from os.environ when it is imported, so they are applied before
that import: locally, in every torchrun rank (the launcher passes its environment on)
and on a remote host (exported ahead of the run command).
"""

import os

PREFIX = "UNSLOTH_"
STANDBY = "UNSLOTH_VLLM_STANDBY"


def unsloth_env(config):
    """The UNSLOTH_* variables a config asks for, as strings; ValueError if not allowed."""
    raw = config.get("env")
    if raw is not None and not isinstance(raw, dict):
        raise ValueError("config 'env' must be a mapping of UNSLOTH_* flags, e.g. "
                         "env: {UNSLOTH_COMPILE_DISABLE: 1}.")
    out = {}
    for key, value in (raw or {}).items():
        if not str(key).startswith(PREFIX) or not str(key).replace("_", "").isalnum() \
                or str(key) != str(key).upper():
            raise ValueError(f"env: {key!r} refused; only UNSLOTH_* names (upper case) are "
                             f"allowed, e.g. UNSLOTH_COMPILE_DISABLE.")
        if isinstance(value, bool):
            value = "1" if value else "0"
        elif not isinstance(value, (str, int, float)):
            raise ValueError(f"env: {key} must be a string, number or true/false.")
        out[str(key)] = str(value)
    if config.get("vllm_standby") is True:
        if out.get(STANDBY, "1") != "1":
            raise ValueError(f"vllm_standby: true contradicts env: {STANDBY}={out[STANDBY]}.")
        out[STANDBY] = "1"
    return out


def apply_from_file(path):
    """Set the flags of the YAML config at `path` in this process (before unsloth loads)."""
    import yaml
    try:
        with open(path) as fh:
            config = yaml.safe_load(fh) or {}
        flags = unsloth_env(config) if isinstance(config, dict) else {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}  # load_config reports it with the full message
    os.environ.update(flags)
    return flags


def remote_env(config_path):
    """The flags in the YAML at `config_path`, for the remote run command."""
    import yaml
    with open(config_path) as fh:
        config = yaml.safe_load(fh) or {}
    return unsloth_env(config) if isinstance(config, dict) else {}
