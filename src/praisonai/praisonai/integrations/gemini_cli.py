"""
Gemini CLI Integration.

Provides integration with Google's Gemini CLI for AI-powered coding tasks.

Features:
- Headless mode execution with JSON output
- Model selection (gemini-3.8-flash, gemini-3.5-flash-lite, etc.)
- Multi-directory context support
- Google Search grounding
- Usage statistics

Usage:
    from praisonai.integrations import GeminiCLIIntegration
    
    # Create integration
    gemini = GeminiCLIIntegration(workspace="/path/to/project")
    
    # Execute a coding task
    result = await gemini.execute("Analyze this codebase")
    
    # Get result with stats
    result, stats = await gemini.execute_with_stats("Explain the architecture")
    
    # Use as agent tool
    tool = gemini.as_tool()
"""

import contextlib
import json
import os
import warnings
from typing import AsyncIterator, Dict, Any, Optional, List, Tuple

from .base import BaseCLIIntegration


# Default model configuration (resolved per-instance so env overrides are honored)
DEFAULT_GEMINI_MODEL_FALLBACK = "gemini-3.5-flash-lite"

# For backward compatibility, export the default for tests that import it
DEFAULT_GEMINI_MODEL = DEFAULT_GEMINI_MODEL_FALLBACK


class GeminiCLIIntegration(BaseCLIIntegration):
    """
    Integration with Google's Gemini CLI.
    
    Attributes:
        output_format: Output format ("json", "text", "stream-json")
        model: Gemini model to use
        include_directories: Additional directories to include in context
        sandbox: Whether to run in sandbox mode
    """

    display_label = "Gemini CLI (analysis, search)"
    install_hint = "npm install -g @anthropic-ai/gemini-cli"

    def __init__(
        self,
        workspace: str = ".",
        timeout: int = 300,
        output_format: str = "json",
        model: Optional[str] = None,
        include_directories: Optional[List[str]] = None,
        sandbox: bool = False,
        unsafe: bool = False,
    ):
        """
        Initialize Gemini CLI integration.
        
        Args:
            workspace: Working directory for CLI execution
            timeout: Timeout in seconds for CLI execution
            output_format: Output format ("json", "text", "stream-json")
            model: Gemini model to use (e.g., "gemini-3.8-flash", "gemini-3.5-flash-lite")
            include_directories: Additional directories to include in context
            sandbox: Whether to run in sandbox mode
            unsafe: With env PRAISONAI_GEMINI_BYPASS_PERMISSIONS=1, keep ``--yolo`` in the
                next release too, where it is no longer added by default
        """
        super().__init__(workspace=workspace, timeout=timeout)
        
        self.output_format = output_format
        self.model = model or os.getenv("PRAISONAI_GEMINI_MODEL", DEFAULT_GEMINI_MODEL_FALLBACK)
        self.include_directories = include_directories
        self.sandbox = sandbox
        self._approve_all = unsafe and os.getenv("PRAISONAI_GEMINI_BYPASS_PERMISSIONS") == "1"
        
        # Store last stats for retrieval
        self._last_stats: Optional[Dict[str, Any]] = None
    
    @property
    def cli_command(self) -> str:
        """Return the CLI command name."""
        return "gemini"
    
    def _build_command(
        self,
        prompt: str,
        *,
        output_format: Optional[str] = None,
        **options,
    ) -> List[str]:
        """
        Build the Gemini CLI command.
        
        Args:
            prompt: The prompt to send
            output_format: Output format override (defaults to self.output_format)
            **options: Additional options
            
        Returns:
            List of command arguments
        """
        cmd = ["gemini"]
        
        # Add model
        cmd.extend(["-m", self.model])
        
        # Add output format
        cmd.extend(["--output-format", output_format or self.output_format])
        
        # Add include directories if specified
        if self.include_directories:
            cmd.extend(["--include-directories", ",".join(self.include_directories)])
        
        # Add sandbox flag if enabled
        if self.sandbox:
            cmd.append("--sandbox")
        
        # Add YOLO mode for non-interactive execution
        cmd.append("--yolo")
        if not self._approve_all:
            warnings.warn(
                "From the next release on, Gemini asks before it runs a tool: --yolo is no longer added by default. "
                "To keep it, use GeminiCLIIntegration(unsafe=True) with PRAISONAI_GEMINI_BYPASS_PERMISSIONS=1.",
                FutureWarning, stacklevel=3)
        
        # Add prompt flag with prompt value
        cmd.extend(["-p", prompt])
        
        return cmd
    
    async def execute(self, prompt: str, **options) -> str:
        """
        Execute Gemini CLI and return the result.
        
        Args:
            prompt: The prompt/query to send
            **options: Additional options
            
        Returns:
            str: The CLI output (parsed from JSON if output_format is "json")
        """
        cmd = self._build_command(prompt, **options)
        
        output = await self.execute_async(cmd)
        
        # Parse JSON output if applicable
        if self.output_format == "json":
            try:
                data = json.loads(output)
                # Store stats for later retrieval
                self._last_stats = data.get("stats")
                # Extract the main response
                return data.get("response", str(data))
            except json.JSONDecodeError:
                return output
        
        return output
    
    async def execute_with_stats(self, prompt: str, **options) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Execute Gemini CLI and return both result and usage stats.
        
        Args:
            prompt: The prompt/query to send
            **options: Additional options
            
        Returns:
            Tuple[str, dict]: (result, stats) where stats contains usage information
        """
        # Ensure JSON format for stats (per-call override, no instance mutation).
        # Drop any caller-supplied output_format so the forced value wins without
        # raising a duplicate-keyword TypeError.
        options.pop("output_format", None)
        cmd = self._build_command(prompt, output_format="json", **options)
        output = await self.execute_async(cmd)
        
        try:
            data = json.loads(output)
            response = data.get("response", str(data))
            stats = data.get("stats")
            return response, stats
        except json.JSONDecodeError:
            return output, None
    
    async def stream(self, prompt: str, **options) -> AsyncIterator[Dict[str, Any]]:
        """
        Stream output from Gemini CLI.
        
        Args:
            prompt: The prompt/query to send
            **options: Additional options
            
        Yields:
            dict: Parsed JSON events from the CLI
        """
        # Use stream-json format for streaming (per-call override, no instance
        # mutation); drop caller output_format so the forced value wins.
        options.pop("output_format", None)
        cmd = self._build_command(prompt, output_format="stream-json", **options)
        
        async with contextlib.aclosing(self.stream_json_events(cmd)) as events:
            async for event in events:
                yield event
    
    def get_last_stats(self) -> Optional[Dict[str, Any]]:
        """
        Get the stats from the last execution.
        
        Returns:
            dict: Usage statistics or None if not available
        """
        return self._last_stats
    
    def get_env(self) -> Dict[str, str]:
        """Get environment variables for CLI execution."""
        env = super().get_env()
        
        # Add Google API key if available
        if "GOOGLE_API_KEY" in os.environ:
            env["GOOGLE_API_KEY"] = os.environ["GOOGLE_API_KEY"]
        elif "GEMINI_API_KEY" in os.environ:
            # Map GEMINI_API_KEY to GOOGLE_API_KEY
            env["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
        
        return env
