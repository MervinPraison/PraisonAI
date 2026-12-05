"""Bundled snapshot of the PraisonAI remote MCP connector catalog."""
from __future__ import annotations
import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Dict, List, Optional

@dataclass(frozen=True)
class ConnectorEntry:
    id: str
    label: str
    url: str
    oauth: bool = True
    docs_url: str = ""


# Preserve the display order of the original built-in entries. New entries keep
# the deterministic ordering of the generated catalog.
_LEGACY_ORDER = (
    "github", "linear", "notion", "atlassian", "sentry", "stripe",
    "cloudflare", "vercel", "deepwiki", "openai-docs",
)


def _load_catalog() -> Dict[str, ConnectorEntry]:
    resource = files(__package__).joinpath("connector-presets.json")
    snapshot = json.loads(resource.read_text(encoding="utf-8"))
    if snapshot["schema_version"] != 1:
        raise ValueError("Unsupported bundled connector catalog version")
    entries = {}
    for item in snapshot["connectors"]:
        connector_id = item["id"]
        if connector_id in entries:
            raise ValueError(f"Duplicate bundled connector ID: {connector_id}")
        if item["transport"] != "streamable-http" or item["auth"] not in ("none", "oauth"):
            raise ValueError(f"Unsupported transport or authentication for bundled connector: {connector_id}")
        entries[connector_id] = ConnectorEntry(
            id=connector_id, label=item["label"], url=item["url"],
            oauth=item["auth"] == "oauth", docs_url=item["docs_url"],
        )
    catalog = {name: entries.pop(name) for name in _LEGACY_ORDER if name in entries}
    catalog.update(entries)
    return catalog


CONNECTOR_CATALOG = _load_catalog()

def list_connectors() -> List[ConnectorEntry]:
    return list(CONNECTOR_CATALOG.values())

def get_connector(name: str) -> Optional[ConnectorEntry]:
    return CONNECTOR_CATALOG.get((name or "").strip().lower())
