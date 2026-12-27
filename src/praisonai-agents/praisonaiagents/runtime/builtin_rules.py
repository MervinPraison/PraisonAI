"""
Built-in migration rules for doctor.

Contains core migration rules that ship with PraisonAI,
including the cli_backend migration rule.
"""

import copy
from typing import Any, Dict, List

from .doctor_protocol import Finding


class CliBackendMigrationRule:
    """Point out a ``cli_backend`` that is written where nothing reads it.

    On a role or agent, ``cli_backend`` works, and no ``runtime`` setting does the
    same for a turn yet, so it is not reported and never changed. At the top level it
    is ignored. Which agents should use it is the author's choice (another tool, login
    and bill), so that is reported and left for them to move.
    """

    @property
    def rule_id(self) -> str:
        return "cli_backend_migration"

    def collect_findings(self, config: Dict[str, Any]) -> List[Finding]:
        """Report a top-level cli_backend, which has no effect."""
        if "cli_backend" not in config:
            return []
        value = config["cli_backend"]
        if isinstance(value, dict):
            if "trusted" in value:  # the user's list for agents files, see config/trust.py
                return []
            value = value.get("id")  # names only: an override can hold a secret
        return [Finding(
            rule_id=self.rule_id,
            severity="warning",
            message=f"Top-level 'cli_backend: {value}' has no effect",
            fix_description="Move it by hand to each role or agent that should use it",
            context={"field": "cli_backend", "value": value, "location": "root"},
        )]

    def apply_fix(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Return the configuration unchanged: only the author can say which agents to change."""
        return copy.deepcopy(config)
