"""
Hierarchical Configuration System for PraisonAI CLI.

Provides project → user → global config precedence with JSON schema validation.

.. deprecated::
    ``praison.json`` is a legacy config file family. The canonical project
    config is ``.praisonai/config.yaml`` / ``praisonai.yaml``, read by
    ``praisonai_code.cli.configuration.resolver.resolve_config()``. Only the
    ``attribution`` key is still read from here, as a deprecated fallback.
    ``get_config()`` and ``load_config()`` emit ``DeprecationWarning``.
"""

import os
import warnings
import json
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


# Config file names in order of precedence (highest first)
CONFIG_FILES = [
    ".praison.json",      # Project-local (hidden)
    "praison.json",       # Project-local (visible)
]

USER_CONFIG_PATH = "~/.config/praison/praison.json"
GLOBAL_CONFIG_PATH = "/etc/praison/praison.json"

# When no git root is found, cap the upward walk to avoid scanning arbitrary
# parent directories up to the filesystem root (e.g. picking up ~/.praison.json).
# Mirrors the cap used by integration/context_files.py for consistency.
_MAX_WALK_UP_DEPTH = 10


class ConfigValidationError(Exception):
    """Raised when config validation fails."""
    pass


@dataclass
class ConfigSource:
    """Represents a configuration source."""
    path: str
    level: str  # "project", "user", "global"
    data: Dict[str, Any]


# JSON Schema for configuration validation
CONFIG_SCHEMA = {
    "type": "object",
    "properties": {
        "model": {"type": "string"},
        "temperature": {"type": "number", "minimum": 0, "maximum": 2},
        "max_tokens": {"type": "integer", "minimum": 1},
        # Extra instruction/context sources loaded alongside AGENTS.md/CLAUDE.md.
        # Each entry is a file path, glob (e.g. "docs/standards/*.md"), a "~"
        # path, or a remote http(s):// URL. Entries concatenate (layered) across
        # the config hierarchy so a project extends, not replaces, an org set.
        "instructions": {"type": "array", "items": {"type": "string"}},
        "providers": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "api_key": {"type": "string"},
                    "base_url": {"type": "string"},
                    "model": {"type": "string"},
                }
            }
        },
        "mcp": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "env": {"type": "object"},
                    "disabled_tools": {"type": "array", "items": {"type": "string"}},
                }
            }
        },
        "permissions": {
            "type": "object",
            "properties": {
                "allowed_tools": {"type": "array", "items": {"type": "string"}},
                "allowed_paths": {"type": "array", "items": {"type": "string"}},
                "auto_approve": {"type": "boolean"},
            }
        },
        "lsp": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                }
            }
        },
        "output": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["compact", "verbose", "quiet"]},
                "color": {"type": "boolean"},
            }
        },
        "attribution": {
            "type": "object",
            "properties": {
                "style": {"type": "string", "enum": ["assisted-by", "co-authored-by", "none"]},
                "include_model": {"type": "boolean"},
            }
        },
    }
}


def validate_config(config: Dict[str, Any], schema: Dict = CONFIG_SCHEMA) -> List[str]:
    """
    Validate config against schema. Returns list of validation errors.
    
    Simple validation without external dependencies.
    """
    errors = []
    
    def validate_value(value: Any, schema_part: Dict, path: str) -> None:
        expected_type = schema_part.get("type")
        
        if expected_type == "string" and not isinstance(value, str):
            errors.append(f"{path}: expected string, got {type(value).__name__}")
        elif expected_type == "number" and not isinstance(value, (int, float)):
            errors.append(f"{path}: expected number, got {type(value).__name__}")
        elif expected_type == "integer" and not isinstance(value, int):
            errors.append(f"{path}: expected integer, got {type(value).__name__}")
        elif expected_type == "boolean" and not isinstance(value, bool):
            errors.append(f"{path}: expected boolean, got {type(value).__name__}")
        elif expected_type == "array" and not isinstance(value, list):
            errors.append(f"{path}: expected array, got {type(value).__name__}")
        elif expected_type == "object" and not isinstance(value, dict):
            errors.append(f"{path}: expected object, got {type(value).__name__}")
        
        # Check enum
        if "enum" in schema_part and value not in schema_part["enum"]:
            errors.append(f"{path}: value must be one of {schema_part['enum']}")
        
        # Check minimum/maximum for numbers
        if isinstance(value, (int, float)):
            if "minimum" in schema_part and value < schema_part["minimum"]:
                errors.append(f"{path}: value must be >= {schema_part['minimum']}")
            if "maximum" in schema_part and value > schema_part["maximum"]:
                errors.append(f"{path}: value must be <= {schema_part['maximum']}")
    
    # Validate top-level properties
    properties = schema.get("properties", {})
    for key, value in config.items():
        if key in properties:
            validate_value(value, properties[key], key)
    
    return errors


class HierarchicalConfig:
    """
    Hierarchical configuration manager.
    
    Loads configuration from multiple sources with precedence:
    1. Project-level (.praison.json or praison.json in current dir)
    2. User-level (~/.config/praison/praison.json)
    3. Global-level (/etc/praison/praison.json)
    
    Higher precedence configs override lower ones.
    
    Usage:
        config = HierarchicalConfig()
        settings = config.load()
        
        # Access settings
        model = settings.get("model", "gpt-6-luna")
    """
    
    def __init__(
        self,
        project_dir: Optional[str] = None,
        user_config: Optional[str] = None,
        global_config: Optional[str] = None,
        walk_up: bool = True,
    ):
        self.project_dir = project_dir or os.getcwd()
        self.user_config = os.path.expanduser(user_config or USER_CONFIG_PATH)
        self.global_config = global_config or GLOBAL_CONFIG_PATH
        self.walk_up = walk_up
        self._sources: List[ConfigSource] = []
        self._merged: Dict[str, Any] = {}
    
    @property
    def precedence(self) -> List[str]:
        """Return config precedence order."""
        return ["project", "user", "global"]
    
    def _find_project_config(self) -> Optional[str]:
        """
        Find the project-level config file.

        When ``walk_up`` is enabled (default), the search starts in
        ``project_dir`` and walks upward through parent directories until a
        config file is found or the filesystem root is reached. This mirrors
        the git-root project scoping used by session storage, so running the
        CLI from a subdirectory still discovers the project's config at its
        root. The walk stops at a directory containing a ``.git`` marker
        (inclusive) so configuration never leaks across project boundaries.
        When no ``.git`` boundary exists, the walk is capped at
        ``_MAX_WALK_UP_DEPTH`` levels to avoid picking up unrelated ancestor
        configs (e.g. ``~/.praison.json``).
        """
        start = Path(self.project_dir).resolve()

        if not self.walk_up:
            for filename in CONFIG_FILES:
                path = start / filename
                if path.exists():
                    return str(path)
            return None

        current = start
        depth = 0
        while True:
            for filename in CONFIG_FILES:
                path = current / filename
                if path.exists():
                    return str(path)

            # Stop at the project boundary (git root) to avoid leaking config
            # from unrelated parent projects.
            if (current / ".git").exists():
                return None

            parent = current.parent
            if parent == current:  # Reached filesystem root.
                return None

            # No git boundary found yet: cap the walk to avoid scanning
            # arbitrary parent directories up to the filesystem root.
            if depth >= _MAX_WALK_UP_DEPTH:
                return None

            current = parent
            depth += 1
    
    def _load_json(self, path: str) -> Optional[Dict[str, Any]]:
        """Load JSON file, return None if not found or invalid."""
        if not os.path.exists(path):
            return None
        
        try:
            with open(path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.warning(f"Invalid JSON in {path}: {e}")
            return None
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")
            return None
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """Deep merge two dicts, with override taking precedence."""
        result = base.copy()
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def load(self, validate: bool = False) -> Dict[str, Any]:
        """
        Load and merge configuration from all sources.
        
        Args:
            validate: If True, validate config against schema
            
        Returns:
            Merged configuration dict
            
        Raises:
            ConfigValidationError: If validate=True and validation fails
        """
        self._sources = []
        self._merged = {}
        
        # Load in reverse precedence order (global first, project last)
        # Global config
        global_data = self._load_json(self.global_config)
        if global_data:
            self._sources.append(ConfigSource(
                path=self.global_config,
                level="global",
                data=global_data
            ))
            self._merged = self._deep_merge(self._merged, global_data)
        
        # User config
        user_data = self._load_json(self.user_config)
        if user_data:
            self._sources.append(ConfigSource(
                path=self.user_config,
                level="user",
                data=user_data
            ))
            self._merged = self._deep_merge(self._merged, user_data)
        
        # Project config
        project_path = self._find_project_config()
        if project_path:
            project_data = self._load_json(project_path)
            if project_data:
                self._sources.append(ConfigSource(
                    path=project_path,
                    level="project",
                    data=project_data
                ))
                self._merged = self._deep_merge(self._merged, project_data)
        
        # Validate if requested
        if validate:
            errors = validate_config(self._merged)
            if errors:
                raise ConfigValidationError(
                    f"Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
                )
        
        return self._merged
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a config value."""
        if not self._merged:
            self.load()
        return self._merged.get(key, default)
    
    def get_sources(self) -> List[ConfigSource]:
        """Get list of loaded config sources."""
        return self._sources
    
    def save_user_config(self, config: Dict[str, Any]) -> None:
        """Save configuration to user config file."""
        os.makedirs(os.path.dirname(self.user_config), exist_ok=True)
        with open(self.user_config, "w") as f:
            json.dump(config, f, indent=2)
    
    def save_project_config(self, config: Dict[str, Any], hidden: bool = True) -> None:
        """Save configuration to project config file."""
        filename = ".praison.json" if hidden else "praison.json"
        path = os.path.join(self.project_dir, filename)
        with open(path, "w") as f:
            json.dump(config, f, indent=2)


# Global config instance
_config: Optional[HierarchicalConfig] = None


_DEPRECATION_MESSAGE = (
    "praison.json config (config_hierarchy) is deprecated; use "
    ".praisonai/config.yaml and praisonai_code.cli.configuration.resolver."
    "resolve_config() instead."
)


def get_config() -> HierarchicalConfig:
    """Get the global config instance (deprecated; use ``resolve_config()``)."""
    warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    global _config
    if _config is None:
        _config = HierarchicalConfig()
    return _config


def load_config() -> Dict[str, Any]:
    """Load the merged configuration (deprecated; use ``resolve_config()``)."""
    warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    global _config
    if _config is None:
        _config = HierarchicalConfig()
    return _config.load()
