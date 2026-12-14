"""Catalogue for tool search and install by name.

Entries come from two places, both read lazily:

* tools shipped by ``praisonai-tools`` with a declared install extra (official);
* user manifests at ``<config dir>/catalogue/*.json``, each a JSON list of
  entry objects (community).

Nothing is installed here; the CLI resolves a name to a pip requirement and
hands it to the existing ``tools add`` flow after showing
what the extension needs and provides.
"""

import json
import logging
import re
from dataclasses import dataclass, field, fields
from importlib import metadata
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

_PKG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class CatalogueEntry:
    """What an extension needs and provides, shown before it is installed."""

    name: str
    package: str
    summary: str = ""
    provides_tools: List[str] = field(default_factory=list)
    requires_env: List[str] = field(default_factory=list)
    extras: List[str] = field(default_factory=list)
    trust_tier: str = "community"

    @property
    def requirement(self) -> str:
        """The pip requirement for this entry, e.g. ``praisonai-tools[jira]``."""
        return f"{self.package}[{','.join(self.extras)}]" if self.extras else self.package


def _valid(entry: CatalogueEntry) -> bool:
    if not all(isinstance(value, str) for value in (entry.name, entry.package, entry.summary)):
        return False
    if not entry.name.strip():
        return False
    sequences = (entry.extras, entry.provides_tools, entry.requires_env)
    if not all(isinstance(values, list) and all(isinstance(value, str) for value in values)
               for values in sequences):
        return False
    # Requirements must remain distribution names and extras, never options or URLs.
    return all(_PKG_RE.fullmatch(value) for value in (entry.package, *entry.extras))


def _first_party_tools() -> List[CatalogueEntry]:
    try:
        from praisonai_tools.catalogue import list_tools
        from praisonai_tools.tools import __all__ as shipped_names
    except ImportError:
        return []

    # The merged catalogue records tool names, but not owning distributions.
    # Resolve official entries using the package exports and entry-point metadata.
    entries = []
    try:
        external_names = {
            ep.name for ep in metadata.entry_points(group="praisonai.tools")
            if getattr(getattr(ep, "dist", None), "name", None) != "praisonai-tools"
        }
        official_names = set(shipped_names) - external_names
        for item in list_tools():
            get = item.get if isinstance(item, dict) else (lambda k, d=None, i=item: getattr(i, k, d))
            name = get("name")
            extras = get("extras") or ()
            # Tools without extras are already discoverable through the installed package.
            if isinstance(name, str) and name in official_names and isinstance(extras, (list, tuple)) and extras:
                entries.append(CatalogueEntry(
                    name=name, package="praisonai-tools",
                    summary=get("summary") or "", provides_tools=[name],
                    extras=list(extras), trust_tier="official",
                ))
    except Exception as exc:
        logger.debug("praisonai_tools catalogue unavailable: %s", exc)
    return entries


def _user_manifests() -> List[CatalogueEntry]:
    from praisonaiagents.paths import get_config_dir

    known = {f.name for f in fields(CatalogueEntry)} - {"trust_tier"}
    entries = []
    for path in sorted((get_config_dir() / "catalogue").glob("*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.debug("Skipping catalogue manifest %s: %s", path, exc)
            continue
        if not isinstance(manifest, list):
            logger.debug("Catalogue manifest %s must be a list", path)
            continue
        for raw in manifest:
            if not isinstance(raw, dict) or not {"name", "package"} <= raw.keys():
                continue
            if raw.get("kind", "tool") != "tool":
                continue
            entries.append(CatalogueEntry(**{k: v for k, v in raw.items() if k in known}))
    return entries


def load_catalogue() -> List[CatalogueEntry]:
    """Return valid tool entries, with shipped tools first."""
    return [entry for entry in _first_party_tools() + _user_manifests() if _valid(entry)]


def search_catalogue(query: str) -> List[CatalogueEntry]:
    """Case-insensitive match on tool name, summary and declared capabilities."""
    needle = query.strip().lower()
    return [
        entry for entry in load_catalogue()
        if needle in " ".join([entry.name, entry.summary, *entry.provides_tools]).lower()
    ]


def get_entry(name: str) -> Optional[CatalogueEntry]:
    """Return the first tool entry with this exact name, or ``None``."""
    return next((entry for entry in load_catalogue() if entry.name == name), None)


def confirm_install(entry: CatalogueEntry, assume_yes: bool, echo: Callable[[str], None]) -> bool:
    """Show the capability record; ask before installing a non-official entry."""
    echo(f"{entry.name} -> {entry.requirement}  trust: {entry.trust_tier}")
    echo(f"  provides_tools: {', '.join(entry.provides_tools) or 'not declared'}")
    echo(f"  requires_env: {', '.join(entry.requires_env) or 'not declared'}")
    if entry.trust_tier == "official" or assume_yes:
        return True
    import typer

    return typer.confirm(f"'{entry.name}' is {entry.trust_tier}-tier. Install it?", default=False)
