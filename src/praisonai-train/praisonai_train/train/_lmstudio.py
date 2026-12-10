"""Place a GGUF where LM Studio finds it: <models dir>/<publisher>/<model>/<file>.gguf.

Layout from https://lmstudio.ai/docs/app/advanced/import-model. When the ``lms``
CLI is installed and the default models folder is used, ``lms import`` does the
copy; otherwise (or if it fails) the file is copied directly.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

DEFAULT_PUBLISHER = "praisonai"
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def lmstudio_models_dir():
    env = os.environ.get("LMSTUDIO_MODELS_DIR")
    return Path(env).expanduser() if env else Path(os.environ.get("HOME") or Path.home()) / ".lmstudio" / "models"


def _check_part(label, value):
    if not _SAFE.match(value) or value in (".", ".."):
        raise ValueError(f"{label} '{value}' is not a plain folder name "
                         "(letters, digits, '.', '_', '-'; no slashes).")
    return value


def export_to_lmstudio(gguf, publisher=DEFAULT_PUBLISHER, name=None, models_dir=None, force=False):
    """Copy ``gguf`` into LM Studio's models folder and return the new path."""
    src = Path(gguf).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"GGUF file not found: {src}")
    if src.suffix.lower() != ".gguf":
        raise ValueError(f"Expected a .gguf file, got: {src.name}")
    publisher = _check_part("publisher", DEFAULT_PUBLISHER if publisher is None else publisher)
    name = _check_part("name", src.stem if name is None else name)
    custom = models_dir is not None or bool(os.environ.get("LMSTUDIO_MODELS_DIR"))
    root = Path(models_dir).expanduser() if models_dir else lmstudio_models_dir()
    dest = root / publisher / name / src.name
    if dest.exists():
        if not force:
            raise FileExistsError(f"{dest} already exists; pass --force to replace it.")
        dest.unlink()
    lms = None if custom else shutil.which("lms")  # lms only knows its own folder
    if lms:
        done = subprocess.run([lms, "import", str(src), "--user-repo", f"{publisher}/{name}",
                               "--copy", "--yes"], capture_output=True, text=True)
        if done.returncode == 0 and dest.is_file():
            return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest
