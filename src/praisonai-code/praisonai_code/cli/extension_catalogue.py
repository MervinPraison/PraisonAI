"""Official PraisonAI-Tools catalogue for ``tools search`` and ``tools install``.

Entries are the tools shipped by ``praisonai-tools`` that declare an install
extra, read lazily from the installed package. Tools without a declared extra
stay discoverable through the existing tool search but are not offered for
install by name. Nothing is installed here.
"""

import logging
import re
from dataclasses import dataclass
from importlib import metadata
from typing import List, Optional

logger = logging.getLogger(__name__)

_EXTRA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PACKAGE = "praisonai-tools"


@dataclass(frozen=True)
class CatalogueEntry:
    """An official tool and the extra that installs its dependencies."""

    name: str
    extras: tuple
    summary: str = ""

    @property
    def requirement(self) -> str:
        """The pip requirement, e.g. ``praisonai-tools[wordpress]``."""
        return f"{_PACKAGE}[{','.join(self.extras)}]"


def load_catalogue() -> List[CatalogueEntry]:
    """Return shipped ``praisonai-tools`` entries with a valid declared extra."""
    try:
        from praisonai_tools.catalogue import list_tools
        from praisonai_tools.tools import __all__ as shipped_names
    except ImportError:
        return []

    entries = []
    try:
        # The merged catalogue also lists third-party entry points; keep only
        # names exported by praisonai-tools and not claimed by another dist.
        external_names = {
            ep.name for ep in metadata.entry_points(group="praisonai.tools")
            if getattr(getattr(ep, "dist", None), "name", None) != _PACKAGE
        }
        official_names = set(shipped_names) - external_names
        for item in list_tools():
            get = item.get if isinstance(item, dict) else (lambda k, d=None, i=item: getattr(i, k, d))
            name, extras, summary = get("name"), get("extras") or (), get("summary") or ""
            if (
                isinstance(name, str) and name in official_names
                and isinstance(extras, (list, tuple)) and extras
                and all(isinstance(x, str) and _EXTRA_RE.fullmatch(x) for x in extras)
            ):
                entries.append(CatalogueEntry(
                    name=name, extras=tuple(extras), summary=summary if isinstance(summary, str) else "",
                ))
    except Exception as exc:
        logger.debug("praisonai_tools catalogue unavailable: %s", exc)
    return entries


def search_catalogue(query: str) -> List[CatalogueEntry]:
    """Case-insensitive match on tool name and summary."""
    needle = query.strip().lower()
    return [e for e in load_catalogue() if needle in f"{e.name} {e.summary}".lower()]


def get_entry(name: str) -> Optional[CatalogueEntry]:
    """Return the entry with this exact name, or ``None``."""
    return next((e for e in load_catalogue() if e.name == name), None)
