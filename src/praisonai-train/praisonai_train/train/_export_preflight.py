"""Resource preflight for GGUF / Ollama export.

Exporting a fine-tuned model to GGUF goes through a 16-bit merge (in host RAM,
then written to disk) and, on unsloth's route, a full BF16 GGUF before the
requested quantization. On a 35B MoE that is ~2.1x the model size on disk and
~1x in RAM. When either runs out the job dies late: ``OSError: ... requested
and ... written`` from a full volume, or a cgroup OOM kill with no traceback.

Everything here only *measures*: model size, free disk, memory headroom in the
container (cgroup v2, then v1, then the host), ``/dev/shm`` use and other GPU
processes. Every probe takes its paths / callables as arguments so tests can
inject them. Nothing is imported at module load beyond the stdlib.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

GB = 1024 ** 3

# GGUF / Ollama quantization methods supported by Unsloth's exporter. Validated up
# front so a typo (e.g. "q4km") fails fast with a clear message instead of after a
# long training run when the export step finally rejects it.
#
# A literal, not an import: this validates a config long before the ML stack loads,
# and importing unsloth here would pull torch into `praisonai-train llm --dry-run`.
# A test asserts the two agree.
ALLOWED_QUANTS = frozenset({
    "bf16", "f16", "f32", "fast_quantized", "not_quantized", "q2_k",
    "q2_k_l", "q3_k_l", "q3_k_m", "q3_k_s", "q3_k_xs", "q4_0",
    "q4_1", "q4_k", "q4_k_m", "q4_k_s", "q5_0", "q5_1",
    "q5_k", "q5_k_m", "q5_k_s", "q6_k", "q8_0", "quantized",
})

# Importance-matrix quants. unsloth resolves the matrix itself,
# downloading it from unsloth/<base>-GGUF when none is supplied.
IMATRIX_QUANTS = frozenset({
    "iq1_m", "iq1_s", "iq2_m", "iq2_s", "iq2_xs", "iq2_xxs",
    "iq3_m", "iq3_s", "iq3_xxs", "iq4_nl", "iq4_xs",
})

VALID_QUANTIZATION_METHODS = ALLOWED_QUANTS | IMATRIX_QUANTS

# Unsloth shorthand aliases -> canonical llama.cpp / Ollama GGUF quant types.
GGUF_QUANT_ALIASES = {
    "not_quantized": "f16",
    "fast_quantized": "q8_0",
    "quantized": "q4_k_m",
}

# Quantization levels accepted by `ollama create --quantize`. This is narrower
# than Unsloth / llama.cpp's GGUF quant list: passing e.g. q5_k_m or iq4_xs
# crashes Ollama (`unsupported quantization type`).
OLLAMA_CREATE_QUANTS = frozenset({"f32", "f16", "q8_0", "q4_k_m", "q4_k_s"})

# Unquantized GGUF filename markers (e.g. model.F16.gguf, model-bf16.gguf).
_UNQUANTIZED_GGUF_RE = re.compile(
    r"(?:^|[._-])(?:f16|fp16|bf16|f32|fp32)(?:[._-]|$)", re.I
)

# Size of a GGUF relative to the 16-bit weights, per quantization type
# (bits per weight / 16, rounded up a little for the non-quantized tensors).
_QUANT_RATIO = {
    "f32": 2.0, "f16": 1.0, "bf16": 1.0,
    "q8_0": 0.54, "q6_k": 0.42, "q5_k": 0.36, "q5_k_m": 0.36, "q5_k_s": 0.35, "q5_0": 0.35,
    "q5_1": 0.38, "q4_k": 0.31, "q4_k_m": 0.31, "q4_k_s": 0.29, "q4_0": 0.29, "q4_1": 0.32,
    "q3_k_l": 0.27, "q3_k_m": 0.25, "q3_k_s": 0.22, "q3_k_xs": 0.21, "q2_k_l": 0.23, "q2_k": 0.20,
    "iq4_xs": 0.27, "iq4_nl": 0.29, "iq3_m": 0.23, "iq3_s": 0.22, "iq3_xxs": 0.20,
    "iq2_m": 0.18, "iq2_s": 0.16, "iq2_xs": 0.15, "iq2_xxs": 0.14, "iq1_m": 0.12, "iq1_s": 0.11,
}
# Unsloth writes a BF16 GGUF first; GGUF metadata + untied embeddings make it a
# little larger than the safetensors (measured ~1.07x on Qwen4-35B-A3B).
_BF16_GGUF_RATIO = 1.07
# Types llama.cpp's converter writes directly (no llama-quantize step needed).
CONVERT_OUTTYPES = frozenset({"f32", "f16", "bf16", "q8_0"})
ROUTES = ("unsloth", "direct")
# Output types of unsloth's LoRA GGUF export (unsloth/save.py _LORA_GGUF_OUTTYPES,
# llama.cpp convert_lora_to_gguf.py --outtype).
LORA_GGUF_OUTTYPES = ("f32", "f16", "bf16", "q8_0", "auto")


def normalize_quantization_method(
    quant,
    default: Optional[str] = None,
    *,
    resolve_alias: bool = False,
) -> Optional[str]:
    """Validate and normalize a GGUF ``quantization_method``.

    Accepts case/whitespace variations and the legacy single-element list form
    ``["q4_k_m"]``. ``None`` returns ``default`` (or ``None`` when unset). With
    ``resolve_alias=True``, Unsloth's shorthand aliases resolve to their
    canonical llama.cpp / Ollama types (``f16``/``q8_0``/``q4_k_m``).
    """
    raw = quant
    if isinstance(quant, (list, tuple)) and len(quant) == 1:
        quant = quant[0]
    if quant is None:
        if default is None:
            return None
        quant = default
    if not isinstance(quant, str):
        raise ValueError(
            f"quantization_method '{raw}' is not valid. Choose one of: "
            f"{', '.join(sorted(VALID_QUANTIZATION_METHODS))}."
        )
    norm = quant.strip().lower()
    if norm not in VALID_QUANTIZATION_METHODS:
        raise ValueError(
            f"quantization_method '{raw}' is not valid. Choose one of: "
            f"{', '.join(sorted(VALID_QUANTIZATION_METHODS))}."
        )
    return GGUF_QUANT_ALIASES.get(norm, norm) if resolve_alias else norm


def _modelfile_from_target(modelfile_content: Optional[str]) -> Optional[str]:
    """Return the raw ``FROM`` target from a Modelfile, or None."""
    if not modelfile_content:
        return None
    for line in modelfile_content.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("FROM "):
            return stripped[5:].strip().strip('"').strip("'")
    return None


def _is_already_quantized_gguf(modelfile_content: Optional[str]) -> bool:
    """True when the Modelfile's ``FROM`` points to an already-quantized GGUF."""
    target = _modelfile_from_target(modelfile_content)
    if not target or not target.lower().endswith(".gguf"):
        return False
    return _UNQUANTIZED_GGUF_RE.search(Path(target).stem) is None


def ollama_create_quantization(
    quant,
    *,
    modelfile_content: Optional[str] = None,
) -> Optional[str]:
    """Return the ``--quantize`` value to pass to ``ollama create``, or None.

    Validates and normalizes ``quant`` first (resolving Unsloth aliases), then
    returns None instead of crashing Ollama when:
      - the Modelfile ``FROM`` target is already a quantized ``.gguf`` file, or
      - the quantization type is not in ``OLLAMA_CREATE_QUANTS`` (e.g.
        ``q5_k_m`` or ``iq4_xs``).
    """
    norm = normalize_quantization_method(quant, resolve_alias=True)
    if norm is None:
        return None
    if _is_already_quantized_gguf(modelfile_content):
        return None
    if norm not in OLLAMA_CREATE_QUANTS:
        logger.warning(
            "ollama create --quantize does not support '%s' (supported: %s); "
            "omitting --quantize.",
            norm,
            ", ".join(sorted(OLLAMA_CREATE_QUANTS)),
        )
        return None
    return norm


def lora_gguf_outtype(quant, route=None) -> str:
    """Outtype for ``gguf_lora: true`` (unset = f16). unsloth swaps any other
    type for f16 with only a warning; here it is refused."""
    raw = quant
    if isinstance(quant, (list, tuple)) and len(quant) == 1:
        quant = quant[0]
    if quant is None:
        out = "f16"
    elif isinstance(quant, str):
        out = quant.strip().lower()
    else:
        out = ""
    if out not in LORA_GGUF_OUTTYPES:
        raise ValueError(f"quantization_method '{raw}' is not a LoRA GGUF type. With gguf_lora: "
                         f"true choose one of: {', '.join(LORA_GGUF_OUTTYPES)} (default f16).")
    if str(route or "").strip().lower() == "direct":
        raise ValueError("gguf_route: direct converts a merged model; gguf_lora: true exports "
                         "the adapter itself. Drop gguf_route.")
    return out
_UNLIMITED = 1 << 60  # cgroup v1 reports "no limit" as ~2^63


def _canonical_quant(quant: Optional[str], default: str = "q8_0") -> str:
    q = str(quant or default).strip().lower()
    return GGUF_QUANT_ALIASES.get(q, q)


def quant_ratio(quant: Optional[str]) -> float:
    """GGUF size / 16-bit size for ``quant`` (unknown types count as q8_0)."""
    return _QUANT_RATIO.get(_canonical_quant(quant, "q8_0"), _QUANT_RATIO["q8_0"])


# --------------------------------------------------------------------------- size
def _index_total(folder: Path) -> Optional[int]:
    idx = folder / "model.safetensors.index.json"
    if idx.is_file():
        try:
            total = json.loads(idx.read_text()).get("metadata", {}).get("total_size")
        except (OSError, ValueError) as exc:
            logger.debug("unreadable %s: %s", idx, exc)
            total = None
        if total:
            return int(total)
    files = list(folder.glob("*.safetensors"))
    if files:
        return sum(f.stat().st_size for f in files)
    return None


def _is_prequantized(folder: Path) -> bool:
    """A bnb/fp8 checkpoint stores fewer bytes than the 16-bit merge will need."""
    cfg = folder / "config.json"
    try:
        data = json.loads(cfg.read_text()) if cfg.is_file() else {}
    except (OSError, ValueError):
        return False
    return bool(data.get("quantization_config"))


def loaded_model_bytes(model) -> Optional[int]:
    """16-bit bytes of a loaded model, counting 4-bit packed weights at full size."""
    if model is None or not hasattr(model, "parameters"):
        return None
    total = 0
    try:
        for p in model.parameters():
            qs = getattr(p, "quant_state", None)
            shape = getattr(qs, "shape", None)
            if shape is not None:
                n = 1
                for d in shape:
                    n *= int(d)
            else:
                n = int(p.numel())
            total += n
    except (TypeError, AttributeError, RuntimeError) as exc:
        logger.debug("could not count parameters: %s", exc)
        return None
    return total * 2 if total else None


def model_bytes_16bit(
    model=None,
    folders: Optional[List] = None,
    override_gb: Optional[float] = None,
) -> Optional[int]:
    """Best estimate of the merged 16-bit model size in bytes, or None.

    Order: ``model_size_gb`` override, the loaded model's parameter count,
    then a non-quantized safetensors folder (index ``total_size`` or file sizes).
    """
    if override_gb:
        return int(float(override_gb) * GB)
    counted = loaded_model_bytes(model)
    if counted:
        return counted
    for folder in folders or []:
        if not folder:
            continue
        path = Path(folder)
        if path.is_dir() and not _is_prequantized(path):
            total = _index_total(path)
            if total:
                return total
    return None


# --------------------------------------------------------------------------- disk
@dataclass
class DiskPlan:
    route: str
    steps: Dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.steps.values())


def disk_plan(model_bytes: int, quant: Optional[str], route: str,
              intermediate: str = "q8_0") -> DiskPlan:
    """Peak bytes an export writes before anything is cleaned up."""
    quant = _canonical_quant(quant, "q8_0")
    steps = {"16-bit merge": model_bytes}
    if route == "unsloth":
        steps["BF16 GGUF (intermediate)"] = int(model_bytes * _BF16_GGUF_RATIO)
        if quant not in ("bf16", "f16"):
            steps[f"{quant} GGUF"] = int(model_bytes * quant_ratio(quant))
    else:
        if quant in CONVERT_OUTTYPES:
            steps[f"{quant} GGUF"] = int(model_bytes * quant_ratio(quant))
        else:
            inter = _canonical_quant(intermediate, "q8_0")
            steps[f"{inter} GGUF (intermediate)"] = int(
                model_bytes * quant_ratio(inter))
            steps[f"{quant} GGUF"] = int(model_bytes * quant_ratio(quant))
    return DiskPlan(route, steps)


def free_bytes(path, disk_usage: Callable = shutil.disk_usage) -> Optional[int]:
    """Free bytes on the volume holding ``path`` (walks up to an existing parent)."""
    probe = os.path.abspath(str(path or "."))
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        return int(disk_usage(probe).free)
    except OSError as exc:
        logger.warning("could not read free disk for %s: %s", probe, exc)
        return None


def _fmt(n: Optional[int]) -> str:
    return "unknown" if n is None else f"{n / GB:.1f} GB"


def describe_plan(plan: DiskPlan) -> str:
    parts = ", ".join(f"{k} {_fmt(v)}" for k, v in plan.steps.items())
    return f"{plan.route} route needs {_fmt(plan.total)} ({parts})"


def choose_route(requested: Optional[str], model_bytes: Optional[int], quant: Optional[str],
                 free: Optional[int], target_dir, direct_available: bool,
                 intermediate: str = "q8_0") -> str:
    """Pick ``unsloth`` or ``direct`` and refuse when the export cannot fit.

    An explicit ``gguf_route`` is honoured (and refused if it won't fit). Unset
    means unsloth, unless it won't fit and the direct route would: then direct,
    said in a NOTE. Unknown sizes never block.
    """
    req = str(requested or "").strip().lower() or None
    if req is not None and req not in ROUTES:
        raise ValueError(f"gguf_route '{requested}' is not valid. Choose one of: "
                         f"{', '.join(ROUTES)}.")
    if req == "direct" and not direct_available:
        raise RuntimeError(
            "gguf_route: direct needs llama.cpp's convert_hf_to_gguf.py and "
            "llama-quantize. Set LLAMA_CPP_DIR to a llama.cpp checkout with a build "
            "(or put llama-quantize on PATH), or use gguf_route: unsloth.")
    if model_bytes is None or free is None:
        if model_bytes is None:
            logger.warning("model size unknown; skipping the GGUF disk check "
                           "(set model_size_gb to enable it)")
            print("NOTE: model size unknown; skipping the GGUF disk check "
                  "(set model_size_gb: <GB> to enable it).")
        return req or "unsloth"
    unsloth = disk_plan(model_bytes, quant, "unsloth", intermediate)
    direct = disk_plan(model_bytes, quant, "direct", intermediate)
    where = f"{_fmt(free)} free on '{os.path.abspath(str(target_dir or '.'))}'"
    if req:
        plan = unsloth if req == "unsloth" else direct
        if plan.total > free:
            hint = ""
            if req == "unsloth" and direct.total <= free:
                hint = (f" The direct route fits: set gguf_route: direct "
                        f"({describe_plan(direct)}).")
            raise RuntimeError(
                f"Not enough disk for the GGUF export: {describe_plan(plan)}; {where}."
                f"{hint} Free space or export to a bigger volume.")
        return req
    if unsloth.total <= free:
        return "unsloth"
    if direct.total <= free and direct_available:
        msg = (f"unsloth's GGUF export will not fit ({describe_plan(unsloth)}; {where}); "
               f"using the direct llama.cpp route instead ({describe_plan(direct)}).")
        logger.warning(msg)
        print(f"NOTE: {msg}")
        return "direct"
    hint = ""
    if direct.total <= free:
        hint = (" The direct llama.cpp route would fit "
                f"({describe_plan(direct)}) but llama.cpp was not found: set LLAMA_CPP_DIR.")
    raise RuntimeError(
        f"Not enough disk for the GGUF export: {describe_plan(unsloth)}; "
        f"direct route {_fmt(direct.total)}; {where}.{hint} "
        "Free space or export to a bigger volume.")


# --------------------------------------------------------------------------- memory
@dataclass
class MemoryInfo:
    source: str
    limit: Optional[int] = None
    used: Optional[int] = None
    available: Optional[int] = None
    shm_used: Optional[int] = None
    notes: List[str] = field(default_factory=list)


def _read_int(path: Path) -> Optional[int]:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def shm_used_bytes(shm_path="/dev/shm", disk_usage: Callable = shutil.disk_usage) -> Optional[int]:
    if not shm_path or not os.path.isdir(str(shm_path)):
        return None
    try:
        return int(disk_usage(str(shm_path)).used)
    except OSError as exc:
        logger.debug("could not read %s: %s", shm_path, exc)
        return None


def memory_info(cgroup_root="/sys/fs/cgroup", shm_path="/dev/shm",
                disk_usage: Callable = shutil.disk_usage,
                host_available: Optional[Callable[[], Optional[int]]] = None) -> MemoryInfo:
    """Memory headroom for this process: cgroup v2, then v1, then the host.

    Inside a cgroup ``/dev/shm`` pages are already part of the cgroup's usage
    (they are counted against the limit), so they are reported, not subtracted
    twice. On the host path they are subtracted from "available", which counts
    shared memory as reclaimable cache when it is not.
    """
    root = Path(cgroup_root) if cgroup_root else None
    shm = shm_used_bytes(shm_path, disk_usage)
    if root is not None:
        for source, limit_f, used_f in (
            ("cgroup v2", root / "memory.max", root / "memory.current"),
            ("cgroup v1", root / "memory" / "memory.limit_in_bytes",
             root / "memory" / "memory.usage_in_bytes"),
            ("cgroup v1", root / "memory.limit_in_bytes", root / "memory.usage_in_bytes"),
        ):
            limit, used = _read_int(limit_f), _read_int(used_f)
            if limit is not None and limit < _UNLIMITED and used is not None:
                # Page cache the kernel can drop is part of "current"/"usage";
                # count only the working set (as kubelet does).
                used = max(0, used - _inactive_file(limit_f.parent / "memory.stat"))
                return MemoryInfo(source, limit, used, max(0, limit - used), shm)
    avail = (host_available or _host_available)()
    if avail is None:
        return MemoryInfo("unknown", shm_used=shm)
    if shm:
        avail = max(0, avail - shm)
    return MemoryInfo("host", available=avail, shm_used=shm)


def _inactive_file(stat_path: Path) -> int:
    """Reclaimable file cache from a cgroup memory.stat (v2 or v1), else 0."""
    try:
        for line in stat_path.read_text().splitlines():
            key, _, value = line.partition(" ")
            if key in ("inactive_file", "total_inactive_file"):
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


def merge_ram_fraction(info: MemoryInfo, default: float = 0.75) -> Optional[float]:
    """unsloth's ``maximum_memory_usage`` that keeps a merge inside a cgroup.

    unsloth budgets a 16-bit merge from the HOST's free RAM (psutil) and spills
    the rest to disk; in a container that budget can exceed the cgroup limit,
    which kills the job. Returns a smaller fraction when the cgroup has less
    headroom than the host reports, else None (leave unsloth's default).
    """
    if not info.source.startswith("cgroup") or not info.available:
        return None
    host = _host_available()
    if not host or host <= 0:
        return None
    fraction = 0.9 * info.available / host
    return None if fraction >= default else max(0.01, fraction)


def _host_available() -> Optional[int]:
    try:
        import psutil  # optional
    except ImportError:
        psutil = None
    if psutil is not None:
        return int(psutil.virtual_memory().available)
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def gpu_processes(run: Callable = subprocess.run, which: Callable = shutil.which,
                  own_pid: Optional[int] = None) -> List[str]:
    """Other processes holding a GPU (best effort; [] when nvidia-smi is missing)."""
    if which("nvidia-smi") is None:
        return []
    own = os.getpid() if own_pid is None else own_pid
    try:
        res = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                   "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi failed: %s", exc)
        return []
    if getattr(res, "returncode", 1) != 0:
        return []
    out = []
    for line in (res.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0].isdigit() or int(parts[0]) == own:
            continue
        out.append(", ".join(parts))
    return out


def check_merge_memory(model_bytes: Optional[int], info: MemoryInfo,
                       gpu_procs: Optional[List[str]] = None,
                       refuse: bool = True) -> List[str]:
    """Raise when the 16-bit merge cannot fit in RAM; return warnings otherwise.

    ``refuse=False`` (a merge unsloth streams and spills to disk) warns instead.
    """
    warnings: List[str] = []
    if gpu_procs:
        warnings.append(
            "another GPU process is running (" + "; ".join(gpu_procs) + "). An export "
            "beside a training job shares host RAM with it; a container over its "
            "memory limit is killed without a traceback.")
    shm_note = (f" /dev/shm holds {_fmt(info.shm_used)}"
                + (" (counted in the container's memory)." if info.source.startswith("cgroup")
                   else ".")) if info.shm_used else ""
    if model_bytes is None or info.available is None:
        if info.available is None:
            warnings.append("memory headroom unknown; skipping the merge RAM check.")
        return warnings
    where = (f"{info.source}: limit {_fmt(info.limit)}, used {_fmt(info.used)}, "
             f"available {_fmt(info.available)}" if info.limit is not None
             else f"{info.source}: available {_fmt(info.available)}")
    if model_bytes > info.available and not refuse:
        warnings.append(
            f"the 16-bit merge (~{_fmt(model_bytes)}) is larger than the memory left "
            f"({where}).{shm_note} unsloth keeps part in RAM and writes the rest to disk, "
            "so it is slower; stop other jobs first if you can.")
        return warnings
    if model_bytes > info.available:
        raise RuntimeError(
            f"Not enough memory for the 16-bit merge: needs ~{_fmt(model_bytes)} of host "
            f"RAM; {where}.{shm_note} Stop other jobs (or clear /dev/shm), raise the "
            "memory limit, or set export_check_memory: false to try anyway.")
    if model_bytes > 0.8 * info.available:
        warnings.append(f"the 16-bit merge needs ~{_fmt(model_bytes)}, close to the "
                        f"memory left ({where}).{shm_note}")
    return warnings
