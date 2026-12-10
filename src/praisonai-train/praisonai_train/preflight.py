"""Check the environment before the GPU time is spent.

The floors were pip metadata only. `pyproject.toml` declares `torch>=2.6.0`,
`transformers>=4.52.4`, `trl>=0.18.2` and so on, but nothing checked them at
runtime — and pip is routinely bypassed. `pip install --no-deps`, a conda
environment assembled by hand, `setup_conda_env.sh` pinning its own torch: all
produce an environment whose versions were never enforced.

praisonai-train does inherit unsloth's own import-time checks, but only once
`from unsloth import FastLanguageModel` runs, deep inside a lazy helper. By
then the CLI has parsed arguments and the user sees a raw traceback rather than
a CLI-shaped error naming the package to upgrade.
"""

from __future__ import annotations

import logging
import shlex

logger = logging.getLogger(__name__)

# The shared training stack floors in the llm extra. GGUF is checked when
# loading a GGUF model. A test keeps both in sync with pyproject.toml.
# The shared values are unsloth 2026.12.5's own lower bounds (torch is
# ours and higher). Only floors: upper bounds stay unsloth's, so a deliberate
# `pip install --no-deps transformers>=5.26` (qwen4_moe) is not refused here.
FLOORS = {
    "torch": "2.6.0",
    "transformers": "4.52.4",
    "unsloth": "2026.12.5",
    "unsloth_zoo": "2026.12.4",
    "trl": "0.18.2",
    "peft": "0.18.0",
    "accelerate": "0.34.1",
    "bitsandbytes": "0.45.5",
    "datasets": "3.4.1",
    "sentencepiece": "0.2.0",
    "huggingface_hub": "0.34.0",
}
GGUF_MIN_VERSION = "0.10.0"


def _parse(version: str) -> tuple:
    """Compare release segments only.

    A dev or rc suffix on a matching release counts as satisfying the floor:
    refusing `2.6.0rc1` when the floor is `2.6.0` blocks people testing
    upstream, and unsloth's own checks are release-level too.
    """
    out = []
    for part in str(version).split(".")[:4]:
        digits = ""
        for ch in part:
            if not ch.isdigit():
                break
            digits += ch
        out.append(int(digits) if digits else 0)
    return tuple(out)


def satisfies(installed: str, floor: str) -> bool:
    if not installed:
        return False
    return _parse(installed) >= _parse(floor)


def installed_version(package: str) -> "str | None":
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:
        return None


def check(floors=None) -> list:
    """Packages that are missing or too old, as (name, installed, floor).

    `installed` is None when the package is absent, which needs a different
    remedy from a version that is merely behind.
    """
    problems = []
    for package, floor in (floors or FLOORS).items():
        found = installed_version(package)
        if found is None:
            problems.append((package, None, floor))
        elif not satisfies(found, floor):
            problems.append((package, found, floor))
    return problems


def describe(problems) -> str:
    """One actionable message naming exactly what to install."""
    missing = [p for p in problems if p[1] is None]
    stale = [p for p in problems if p[1] is not None]
    lines = []
    if missing:
        lines.append("Missing: " + ", ".join(p[0] for p in missing))
    for package, found, floor in stale:
        lines.append(f"{package} {found} is older than the required {floor}")
    specs = " ".join(f'"{p[0]}>={p[2]}"' for p in problems)
    lines.append(f"Install with: pip install -U {specs}")
    return "\n".join(lines)


def build_tool_problems(include_dir=None, env=None, which=None) -> list:
    """What Triton needs to compile its CUDA helpers at the first kernel.

    Triton builds a small C extension on first use, which needs ``Python.h``
    and a C compiler. A host with neither ``python3.x-dev`` nor sudo crashes
    there, minutes into a run. Returns human-readable problems (empty = fine).
    ``CPATH`` / ``C_INCLUDE_PATH`` directories also count as header locations.
    """
    import os
    import shutil
    import sysconfig

    env = os.environ if env is None else env
    which = shutil.which if which is None else which
    dirs = [include_dir or sysconfig.get_paths().get("include") or ""]
    for var in ("CPATH", "C_INCLUDE_PATH"):
        dirs += [d for d in (env.get(var) or "").split(os.pathsep) if d]
    problems = []
    if not any(d and os.path.exists(os.path.join(d, "Python.h")) for d in dirs):
        problems.append(
            "Python.h not found (Triton compiles a C helper at the first GPU kernel). Fix one of: "
            "(1) use a uv-managed Python, which ships headers: uv python install 3.12 && uv venv -p 3.12; "
            "(2) apt install python3-dev; "
            "(3) export CPATH=<dir containing Python.h>")
    cc = env.get("CC")
    if not ((cc and which(cc.split()[0])) or which("gcc") or which("cc") or which("clang")):
        problems.append("No C compiler (gcc/cc/clang) on PATH; Triton needs one. "
                        "Install build-essential (or gcc).")
    return problems


_TRUE = {"1", "true", "yes", "on"}


def _cache_dirs(env) -> list:
    """Names and paths of the caches used for compiled helpers."""
    import os

    triton_home = env.get("TRITON_HOME") or os.path.expanduser("~")
    return [
        ("TRITON_CACHE_DIR",
         env.get("TRITON_CACHE_DIR") or os.path.join(triton_home, ".triton", "cache")),
        ("UNSLOTH_COMPILE_LOCATION",
         env.get("UNSLOTH_COMPILE_LOCATION") or "unsloth_compiled_cache"),
    ]


def _kernels_installed() -> bool:
    """True when the `kernels` package (hub kernels for unsloth/transformers) is here."""
    import importlib.util

    try:
        return importlib.util.find_spec("kernels") is not None
    except (ImportError, ValueError) as exc:
        logger.debug("kernels lookup failed: %s", exc)
        return False


def _kernels_cache(env) -> str:
    """Where `kernels` keeps downloaded kernels: KERNELS_CACHE, else the Hub cache."""
    import os

    for name in ("KERNELS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(name):
            return env[name]
    home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.expanduser(os.path.join("~", ".cache")),
        "huggingface")
    return os.path.join(home, "hub")


def _has_hub_kernels(cache) -> bool:
    import os

    try:
        return any(n.startswith("models--kernels-community--") for n in os.listdir(cache))
    except OSError:
        return False


def _noexec(path, statvfs) -> bool:
    """True when the nearest existing folder of ``path`` is on a noexec mount."""
    import os

    flag = getattr(os, "ST_NOEXEC", None)
    if flag is None:  # not Linux: statvfs has no such flag
        return False
    path = os.path.abspath(path)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent
    try:
        return bool(statvfs(path).f_flag & flag)
    except OSError as exc:
        logger.debug("statvfs(%s) failed: %s", path, exc)
        return False


def environment_problems(
    model_name=None, env=None, statvfs=None, is_cached=None, *, revision=None, cache_dir=None
) -> list:
    """Setup problems that otherwise surface minutes into a run.

    - A cache folder on a noexec mount (common for /workspace or /dev/shm on
      rented pods): Triton and unsloth compile helpers there and the loader
      refuses to run them.
    - ``HF_HUB_OFFLINE`` set while the requested model or adapter config is missing
      from the local cache.
    """
    import os

    env = os.environ if env is None else env
    statvfs = getattr(os, "statvfs", None) if statvfs is None else statvfs
    problems = []
    if statvfs is not None:
        for name, path in _cache_dirs(env):
            if _noexec(path, statvfs):
                problems.append(
                    f"{name} ({path}) is on a noexec mount; compiled helpers there may "
                    f"fail to load. Set {name} to a folder on an exec mount."
                )
    offline = str(env.get("HF_HUB_OFFLINE", "")).lower() in _TRUE
    # Hub kernels (kernels-community/activation...) are .so files loaded from
    # the Hub cache: a noexec HF_HOME (/dev/shm on rented pods) fails with
    # "failed to map segment", and offline mode blocks their download.
    if _kernels_installed():
        kernels_cache = _kernels_cache(env)
        if statvfs is not None and _noexec(kernels_cache, statvfs):
            problems.append(
                f"The hub kernels cache ({kernels_cache}) is on a noexec mount; the kernels "
                f"package loads compiled .so files from it (kernels-community/*), which fails "
                f"with 'failed to map segment'. Set KERNELS_CACHE (or HF_HOME) to a folder "
                f"on an exec mount; model weights can stay where they are.")
        if offline and not _has_hub_kernels(kernels_cache):
            problems.append(
                f"HF_HUB_OFFLINE is set and no kernels-community kernel is cached in "
                f"{kernels_cache}; unsloth/transformers fetch hub kernels such as "
                f"kernels-community/activation at train start and offline mode blocks it. "
                f"Unset HF_HUB_OFFLINE (cached weights still load from the cache).")
    if offline and model_name and not os.path.isdir(os.path.expanduser(str(model_name))):
        cached = (is_cached or _hub_cached)(str(model_name), revision=revision, cache_dir=cache_dir)
        if cached is False:
            command = ["hf", "download", str(model_name)]
            if revision:
                command.extend(("--revision", str(revision)))
            if cache_dir:
                command.extend(("--cache-dir", str(cache_dir)))
            problems.append(
                f"HF_HUB_OFFLINE is set but no model or adapter config for {model_name} "
                f"(revision {revision or 'main'}) was not found in the local Hugging Face cache. "
                f"Unset HF_HUB_OFFLINE before populating the cache: {shlex.join(command)}"
            )
    return problems


def _hub_cached(repo_id: str, *, revision=None, cache_dir=None):
    """True/False when the cache can be read; None when huggingface_hub is absent."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        return any(
            isinstance(try_to_load_from_cache(
                repo_id, filename, revision=revision, cache_dir=cache_dir
            ), str)
            for filename in ("config.json", "adapter_config.json")
        )
    except Exception as exc:  # an invalid repo id: let the real load report it
        logger.debug("cache lookup for %s failed: %s", repo_id, exc)
        return None


# PyTorch wheel index by GPU generation and driver; the first row that fits
# wins: (min_compute_cap, min_driver_cuda, index). Mirrors TORCH_INDEX_TABLE in
# setup/setup_conda_env.sh (a test keeps the two equal). Blackwell (sm_100+)
# has kernels only in cu128 and newer.
_TORCH_INDEX_TABLE = (
    ("10.0", "13.0", "cu130"),
    ("10.0", "12.8", "cu128"),
    ("0.0", "12.6", "cu126"),
    ("0.0", "12.4", "cu124"),
)


def _pick_torch_index(driver_cuda, compute_cap=None) -> "str | None":
    """The PyTorch wheel index when the driver and GPU are known and compatible."""
    driver = _parse(driver_cuda or "")
    cap = _parse(compute_cap or "")
    if not driver[0] or not cap[0]:
        return None
    # The older-card rows are never a fallback for Blackwell.
    blackwell = cap[0] >= 10
    for row_cap, row_driver, index in _TORCH_INDEX_TABLE:
        minimum_cap = _parse(row_cap)
        if blackwell == (minimum_cap[0] >= 10) and cap >= minimum_cap and driver >= _parse(row_driver):
            return index
    return None


def cuda_driver_problem(torch_cuda, driver_cuda, torch_version=None,
                        compute_cap=None) -> "str | None":
    """Explain a CUDA major-version mismatch when PyTorch cannot use the GPU.

    Names a compatible wheel index for the driver when a matching PyTorch
    index exists: pip's default resolve takes PyPI's newest torch, which may
    target a newer CUDA than the driver.
    """
    torch_major = _parse(torch_cuda or "")[0]
    driver_major = _parse(driver_cuda or "")[0]
    # NVIDIA supports minor-version compatibility within the same major family.
    if not driver_major or torch_major <= driver_major:
        return None
    index = _pick_torch_index(driver_cuda, compute_cap)
    if index:
        fix = (f"Use compatible PyTorch wheels from https://download.pytorch.org/whl/{index} "
               "in this training environment, or run setup-conda-env to resolve the training stack. "
               f"Updating the driver for CUDA {torch_major} can also resolve the mismatch.")
    else:
        fix = (f"Update the driver for CUDA {torch_major}, or select a PyTorch wheel that "
               "supports both the GPU architecture and installed driver. "
               "See https://pytorch.org/get-started/previous-versions/.")
    return (
        f"This PyTorch ({torch_version or 'installed'}) is built for CUDA {torch_cuda}, but the "
        f"NVIDIA driver reports CUDA {driver_cuda}, so torch.cuda.is_available() is False. "
        + fix
    )


def _nvidia_compute_cap(smi, run) -> "str | None":
    """One GPU capability for a known, single-generation wheel selection."""
    import re
    import subprocess

    try:
        out = run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                  capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi compute_cap query failed: %s", exc)
        return None
    caps = (out.stdout or "").splitlines()
    if out.returncode or not caps or not all(re.fullmatch(r"\s*\d+\.\d+\s*", cap) for cap in caps):
        return None
    families = {_parse(cap.strip())[0] >= 10 for cap in caps}
    return caps[0].strip() if len(families) == 1 else None


def torch_driver_problem(which=None, run=None) -> "str | None":
    """Probe the installed torch and nvidia-smi for :func:`cuda_driver_problem`.

    Only asks nvidia-smi when torch is a CUDA build that sees no GPU. Any
    failure to probe returns None.
    """
    import re
    import shutil
    import subprocess

    try:
        import torch
    except Exception as exc:
        logger.debug("Could not import PyTorch for CUDA diagnostics: %s", exc)
        return None
    torch_cuda = getattr(getattr(torch, "version", None), "cuda", None)
    if not isinstance(torch_cuda, str):
        return None  # CPU / ROCm build or a stub: not a driver mismatch
    try:
        if torch.cuda.is_available():
            return None
    except Exception as exc:
        logger.debug("torch.cuda.is_available() failed: %s", exc)
    smi = (which or shutil.which)("nvidia-smi")
    if smi is None:
        return None
    try:
        out = (run or subprocess.run)([smi], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi failed: %s", exc)
        return None
    found = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", out.stdout or "")
    if out.returncode != 0 or not found:
        return None
    driver_cuda = found.group(1)
    if _parse(torch_cuda)[0] <= _parse(driver_cuda)[0]:
        return None
    return cuda_driver_problem(
        torch_cuda, driver_cuda, getattr(torch, "__version__", None),
        compute_cap=_nvidia_compute_cap(smi, run or subprocess.run),
    )


def cuda_arch_problem(capability, arch_list, torch_version=None) -> "str | None":
    """A message when this PyTorch has no kernels for the GPU, else None.

    ``capability`` is ``torch.cuda.get_device_capability()`` (e.g. (10, 3) on
    B300), ``arch_list`` is ``torch.cuda.get_arch_list()``. A build runs on the
    GPU when it ships an ``sm_XY`` cubin of the same major and an equal or
    lower minor, an arch-specific ``sm_XYa`` of exactly this GPU, or ``compute_XY``
    PTX at or below it. A cu126 build (or an older ``praison_env``) on
    Blackwell passes every version floor, then fails at the first kernel.
    Unknown capability or arch list never blocks.
    """
    if not capability or not arch_list:
        return None
    gpu = (int(capability[0]), int(capability[1]))
    known = False
    for arch in arch_list:
        kind, _, num = str(arch).partition("_")
        digits = num.rstrip("abcdefghijklmnopqrstuvwxyz")
        if kind not in ("sm", "compute") or len(digits) < 2 or not digits.isdigit():
            continue
        known = True
        built = (int(digits[:-1]), int(digits[-1]))
        if kind == "sm" and (built == gpu or (digits == num and built[0] == gpu[0]
                                               and built[1] <= gpu[1])):
            return None
        if kind == "compute" and built <= gpu:
            return None
    if not known:  # no CUDA targets at all (a ROCm build lists gfx*): nothing to judge
        return None
    name = f"sm_{gpu[0]}{gpu[1]}"
    return (
        f"This PyTorch ({torch_version or 'installed'}) has no kernels for this GPU ({name}); "
        f"it was built for {', '.join(map(str, arch_list))}, so the first CUDA kernel fails. "
        f"Install a build for it (Blackwell needs cu128 or newer), e.g. pip install "
        f"--force-reinstall torch --index-url https://download.pytorch.org/whl/cu128. "
        f"If an older 'praison_env' conda environment ran this, remove it "
        f"(conda env remove -n praison_env) and let praisonai-train set it up again.")
