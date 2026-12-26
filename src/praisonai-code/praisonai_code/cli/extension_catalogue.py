"""Official PraisonAI-Tools catalogue for ``tools search`` and ``tools install``.

Entries are the tools shipped by ``praisonai-tools`` that declare an install
extra, read lazily from the installed package. Tools without a declared extra
stay discoverable through the existing tool search but are not offered for
install by name. Nothing is installed here.

Also tells which distribution an installed plugin comes from, and the trust
level shown for it. The level is a label for people and grants nothing.
"""

import logging
import re
from dataclasses import dataclass
from importlib import metadata
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_EXTRA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PACKAGE = "praisonai-tools"
PLUGIN_PACKAGE = "praisonai-plugins"
_NORMALIZE_NAME = re.compile(r"[-_.]+")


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

    @property
    def trust(self) -> str:
        """Trust level of the package that ships the tool."""
        return trust_level(_PACKAGE)


def _canonical_name(name: str) -> str:
    return _NORMALIZE_NAME.sub("-", name).lower()


def trust_level(distribution: str, source: str = "") -> str:
    """Return ``official``, ``local`` or ``third-party`` for an extension.

    Decided here from the distribution name, never from what a package says
    about itself. An unknown origin is ``third-party``.
    """
    if source == "single_file":
        return "local"
    if _canonical_name(distribution or "") in (_PACKAGE, PLUGIN_PACKAGE):
        return "official"
    return "third-party"


def plugin_distributions() -> Dict[str, str]:
    """Map installed ``praisonai.plugins`` entry-point names to distributions.

    The distribution is empty when it is unknown, or when several claim the
    same name. Reads metadata only; no plugin code is imported.
    """
    found: Dict[str, str] = {}
    for ep in metadata.entry_points(group="praisonai.plugins"):
        dist = getattr(getattr(ep, "dist", None), "name", None) or ""
        if _canonical_name(found.setdefault(ep.name, dist)) != _canonical_name(dist):
            found[ep.name] = ""
    return found


def load_catalogue() -> List[CatalogueEntry]:
    """Return shipped ``praisonai-tools`` entries with a valid declared extra."""
    try:
        from praisonai_tools.catalogue import list_tools
        from praisonai_tools.tools import __all__ as shipped_names
    except ImportError:
        return []

    try:
        declared_extras = {
            _canonical_name(extra)
            for extra in metadata.metadata(_PACKAGE).get_all("Provides-Extra", [])
        }
        official_names = set(shipped_names) - {
            ep.name for ep in metadata.entry_points(group="praisonai.tools")
            if _canonical_name(getattr(getattr(ep, "dist", None), "name", None) or "") != _PACKAGE
        }
        items = list_tools()
    except Exception as exc:
        logger.debug("PraisonAI-Tools catalogue unavailable: %s", exc)
        return []

    entries = []
    for item in items:
        try:
            if isinstance(item, dict):
                name, extras, summary = item.get("name"), item.get("extras"), item.get("summary")
            else:
                name, extras, summary = item.name, item.extras, getattr(item, "summary", "")
            if (
                isinstance(name, str) and name in official_names
                and isinstance(extras, (list, tuple)) and extras
                and all(
                    isinstance(extra, str) and _EXTRA_RE.fullmatch(extra)
                    and _canonical_name(extra) in declared_extras
                    for extra in extras
                )
            ):
                entries.append(CatalogueEntry(name, tuple(extras), summary if isinstance(summary, str) else ""))
        except Exception as exc:
            logger.debug("Skipping unreadable PraisonAI-Tools catalogue entry: %s", exc)
    return entries


def search_catalogue(query: str) -> List[CatalogueEntry]:
    """Case-insensitive match on tool name and summary."""
    needle = query.strip().lower()
    return [e for e in load_catalogue() if needle in f"{e.name} {e.summary}".lower()]


def get_entry(name: str) -> Optional[CatalogueEntry]:
    """Return the entry with this exact name, or ``None``."""
    return next((e for e in load_catalogue() if e.name == name), None)
