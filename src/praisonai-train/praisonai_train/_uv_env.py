"""Where unsloth's GGUF export installs its converter packages.

unsloth_zoo (llama_cpp.py) runs `<pip> install gguf protobuf sentencepiece
mistral_common`, where <pip> is the first that works of `<python> -m pip`,
`uv pip`, `pip`. A venv made by `uv venv` has no pip module, so `uv pip` runs
with no `--python`; uv then looks at VIRTUAL_ENV, then CONDA_PREFIX, then a
`.venv` in the working directory, and otherwise stops with "No virtual
environment found". Setting VIRTUAL_ENV to the running interpreter's venv for
the call fixes that without touching anything else.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys

CONVERTER_PACKAGES = ("gguf", "protobuf", "sentencepiece", "mistral_common")
_IMPORT_NAMES = {"protobuf": "google.protobuf"}


def _importable(package: str) -> bool:
    try:
        return importlib.util.find_spec(_IMPORT_NAMES.get(package, package)) is not None
    except (ImportError, ValueError):
        return False


def _in_environment() -> bool:
    """A venv, or the conda env this interpreter belongs to."""
    if sys.prefix != sys.base_prefix:
        return True
    conda = os.environ.get("CONDA_PREFIX")
    return bool(conda) and os.path.realpath(conda) == os.path.realpath(sys.prefix)


@contextlib.contextmanager
def gguf_export_environment():
    """Make `uv pip` find this interpreter's environment for one GGUF export.

    VIRTUAL_ENV already set: left alone. In a venv or conda env: VIRTUAL_ENV is
    set to sys.prefix for the call and put back after it, also on an error.
    A plain system Python: uv is never pointed at it. When pip is missing there
    and the converter packages are not importable, refuse with the names.
    """
    if os.environ.get("VIRTUAL_ENV"):
        yield
        return
    if _in_environment():
        os.environ["VIRTUAL_ENV"] = sys.prefix
        try:
            yield
        finally:
            os.environ.pop("VIRTUAL_ENV", None)
        return
    missing = [p for p in CONVERTER_PACKAGES if not _importable(p)]
    if missing and importlib.util.find_spec("pip") is None:
        raise RuntimeError(
            "GGUF export needs " + ", ".join(missing) + ", and this is a system Python "
            "without pip: unsloth would run `uv pip`, which has no environment to install "
            "into. Run praisonai-train from a venv or conda env, or install them first: "
            "pip install " + " ".join(missing))
    yield
