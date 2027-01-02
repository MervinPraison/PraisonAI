"""
Base handler class for CLI features.

All CLI feature handlers inherit from this base class to ensure
consistent interface and behavior.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List
import json
import logging
import os

logger = logging.getLogger(__name__)


class BaseHandler(ABC):
    """
    Base class for all CLI feature handlers.
    
    Provides common functionality and interface for feature handlers.
    Each handler is responsible for a specific CLI feature.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the handler.
        
        Args:
            verbose: Enable verbose output
        """
        self.verbose = verbose
        self._initialized = False
    
    @property
    @abstractmethod
    def feature_name(self) -> str:
        """Return the name of this feature."""
        pass
    
    @property
    def is_available(self) -> bool:
        """Check if the feature dependencies are available."""
        return True
    
    def log(self, message: str, level: str = "info"):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            getattr(logger, level)(f"[{self.feature_name}] {message}")
    
    def print_status(self, message: str, status: str = "info"):
        """Print a status message with color coding."""
        from rich import print as rprint
        
        colors = {
            "info": "cyan",
            "success": "green", 
            "warning": "yellow",
            "error": "red"
        }
        color = colors.get(status, "white")
        rprint(f"[{color}]{message}[/{color}]")
    
    def check_dependencies(self) -> tuple[bool, str]:
        """
        Check if required dependencies are installed.
        
        Returns:
            Tuple of (available, error_message)
        """
        return True, ""
    
    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """
        Execute the feature's main functionality.
        
        This method must be implemented by each handler.
        """
        pass


class CommandHandler(BaseHandler):
    """
    Base class for CLI command handlers (e.g., 'praisonai knowledge').
    
    Command handlers process subcommands like:
    - praisonai <command> <action> [args]
    """
    
    @abstractmethod
    def get_actions(self) -> List[str]:
        """Return list of supported actions for this command."""
        pass
    
    def get_help_text(self) -> str:
        """Return help text for this command."""
        return f"Available actions: {', '.join(self.get_actions())}"
    
    def execute(self, action: str, action_args: List[str], **kwargs) -> Any:
        """
        Execute a command action.
        
        Args:
            action: The action to perform
            action_args: Arguments for the action
            **kwargs: Additional keyword arguments
        """
        if action == 'help' or action == '--help':
            self.print_help()
            return
        
        method_name = f"action_{action.replace('-', '_')}"
        if hasattr(self, method_name):
            return getattr(self, method_name)(action_args, **kwargs)
        else:
            self.print_status(f"Unknown action: {action}", "error")
            self.print_help()
    
    def print_help(self):
        """Print help for this command."""
        from rich import print as rprint
        rprint(f"[bold]{self.feature_name.title()} Commands:[/bold]")
        rprint(self.get_help_text())


class FlagHandler(BaseHandler):
    """
    Base class for CLI flag handlers (e.g., '--guardrail').
    
    Flag handlers modify agent behavior or add functionality
    when a specific flag is provided.
    """
    
    @property
    @abstractmethod
    def flag_name(self) -> str:
        """Return the flag name (without --)."""
        pass
    
    @property
    def flag_help(self) -> str:
        """Return help text for this flag."""
        return f"Enable {self.feature_name}"
    
    def apply_to_agent_config(self, config: Dict[str, Any], flag_value: Any) -> Dict[str, Any]:
        """
        Apply this flag's configuration to an agent config.
        
        Args:
            config: The agent configuration dictionary
            flag_value: The value of the flag
            
        Returns:
            Modified agent configuration
        """
        return config
    
    def post_process_result(self, result: Any, flag_value: Any) -> Any:
        """
        Post-process the agent result.
        
        Args:
            result: The agent's output
            flag_value: The value of the flag
            
        Returns:
            Processed result
        """
        return result


class JsonSettingsHandler:
    """
    Base class for commands that keep their settings in one JSON file of the project.
    """
    
    #: Config file name, resolved under the canonical project data
    #: directory (``.praisonai/``). It used to be a hard-coded path under
    #: ``.praison/``, which created a second dot-directory
    #: that the config loader then preferred over the project's real
    #: ``.praisonai/config.toml`` (``_PROJECT_MARKERS`` lists
    #: ``.praison`` first), silently changing which config was read.
    CONFIG_NAME: str
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
    
    def _get_config_path(self) -> str:
        """Path to the config file, under the canonical project data dir.

        Reads fall back to an existing legacy ``./.praison/`` file so a
        setting saved before the fix is still honoured; a save always
        lands on the canonical ``./.praisonai/`` location.
        """
        from praisonai_code.cli.configuration.paths import (
            resolve_project_data_path,
        )

        return str(resolve_project_data_path(self.CONFIG_NAME))

    def _get_config_write_path(self) -> str:
        """Canonical path to save to (never the legacy fallback)."""
        from praisonai_code.cli.configuration.paths import (
            get_project_data_path,
        )

        return str(get_project_data_path(self.CONFIG_NAME))
    
    def _load_config(self) -> Dict[str, Any]:
        """Load config from file."""
        config_path = self._get_config_path()
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {}
    
    def _save_config(self, config: Dict[str, Any]):
        """Save config to the canonical project data directory."""
        config_path = self._get_config_write_path()
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def _print_error(self, message: str):
        """Print error message."""
        try:
            from rich.console import Console
            from rich.markup import escape
            Console().print(f"[red]Error: {escape(str(message))}[/red]")
        except ImportError:
            print(f"Error: {message}")
    
    def _print_success(self, message: str):
        """Print success message."""
        try:
            from rich.console import Console
            from rich.markup import escape
            Console().print(f"[green]✓ {escape(str(message))}[/green]")
        except ImportError:
            print(f"✓ {message}")
