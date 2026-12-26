"""Small helpers shared by the text and the vision trainer.

``torch`` and ``log`` are passed in: each trainer imports torch lazily, and the
text trainer prints its DEBUG lines only with PRAISON_DEBUG=1.
"""

import sys


def flag(value, default=False):
    """Coerce a config flag to bool. Accepts real YAML booleans and the string
    forms ('true'/'false') that older configs use, so `train: true` and
    `train: "true"` both work instead of crashing on `.lower()`."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def print_system_info(torch, log):
    log("DEBUG: PyTorch version:", torch.__version__)
    log("DEBUG: CUDA version:", torch.version.cuda)
    if torch.cuda.is_available():
        log("DEBUG: CUDA Device Capability:", torch.cuda.get_device_capability())
    else:
        log("DEBUG: CUDA is not available")
    log("DEBUG: Python Version:", sys.version)
    log("DEBUG: Python Path:", sys.executable)


def check_gpu(torch, log):
    # get_device_properties(0) raises a raw CUDA error on a CPU-only box, which
    # train: false entry points (e.g. export) may run on.
    if not torch.cuda.is_available():
        print("NOTE: No CUDA GPU available.")
        return
    gpu_stats = torch.cuda.get_device_properties(0)
    log(f"DEBUG: GPU = {gpu_stats.name}. Max memory = {round(gpu_stats.total_memory/(1024**3),3)} GB.")


def check_ram(total_bytes, log):
    ram_gb = total_bytes / 1e9
    log(f"DEBUG: Your runtime has {ram_gb:.1f} gigabytes of available RAM")
    if ram_gb < 20:
        log("DEBUG: Not using a high-RAM runtime")
    else:
        log("DEBUG: You are using a high-RAM runtime!")


def configured_response_markers(config):
    """``response_markers: [user_opener, assistant_opener]`` from the config, or None."""
    given = config.get("response_markers")
    if not given:
        return None
    if not (isinstance(given, (list, tuple)) and len(given) == 2
            and all(isinstance(m, str) and m for m in given)):
        raise ValueError("response_markers must be two non-empty strings: "
                         "[user turn opener, assistant turn opener].")
    return tuple(given)
