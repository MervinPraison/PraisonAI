"""Quantization-aware training (QAT) and the torchao export.

unsloth fake-quantizes the base weights while training (``qat_scheme``) so the
model survives being quantized afterwards, and ``save_pretrained_torchao``
writes the quantized checkpoint. Nothing here imports unsloth or torchao.
"""
import os

# unsloth/models/_utils.py `_prepare_model_for_qat` (2026.12.4); "phone-deployment" is an alias of "int8-int4".
QAT_SCHEMES = ("int4", "int8", "int8-int4", "phone-deployment", "cactus",
               "fp8-int4", "fp8-fp8", "nvfp4", "mxfp8")


def validate_qat_scheme(value):
    """None or a scheme unsloth knows; anything else fails before a model loads."""
    if value is None or value in QAT_SCHEMES:
        return value
    raise ValueError(f"qat_scheme '{value}' is not supported. Choose one of: "
                     + ", ".join(QAT_SCHEMES))


def qat_options(config):
    """Check qat_scheme and torchao_save_dir together (config load time)."""
    scheme = config.get("qat_scheme")
    validate_qat_scheme(scheme)
    if config.get("torchao_save_dir") and scheme is None:
        raise ValueError("torchao_save_dir needs qat_scheme: the torchao export uses the "
                         "scheme the model was trained with (for example qat_scheme: int4).")
    return scheme


def route_qat(config, load_kwargs, peft_kwargs):
    """Send qat_scheme to the call unsloth accepts it on.

    FastLanguageModel.from_pretrained takes it only with full_finetuning; with
    LoRA it belongs to get_peft_model. An explicit peft_kwargs value wins.
    """
    if "qat_scheme" not in load_kwargs:
        return
    full = config.get("full_finetuning")
    if isinstance(full, str):
        full = full.strip().lower() in ("1", "true", "yes", "on")
    if full:
        return
    scheme = load_kwargs.pop("qat_scheme")
    peft_kwargs.setdefault("qat_scheme", scheme)


def save_torchao(model, tokenizer, target):
    """Write the torchao checkpoint and return the folder it landed in.

    unsloth writes a merged LoRA model to ``<target>-torchao`` and a full model
    to ``target`` itself, so the folder is looked up, not assumed.
    """
    save = getattr(model, "save_pretrained_torchao", None)
    if save is None:
        raise RuntimeError("This model has no save_pretrained_torchao: train it with "
                           "qat_scheme set (needs unsloth with torchao installed).")
    target = str(target)
    for folder in (target, target + "-torchao"):
        if os.path.isdir(folder) and os.listdir(folder):
            raise FileExistsError(f"{folder} is not empty; pick another torchao_save_dir.")
    save(target, tokenizer)
    for folder in (target + "-torchao", target):
        if os.path.isdir(folder) and os.listdir(folder):
            return folder
    raise RuntimeError(f"torchao export wrote nothing under {target}")
