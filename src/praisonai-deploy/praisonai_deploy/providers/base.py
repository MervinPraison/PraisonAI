"""
Base provider interface for cloud deployments.
"""
import os
import tempfile
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List
from ..models import CloudConfig, DeployResult, DeployStatus, DestroyResult
from ..doctor import DoctorReport


@contextmanager
def private_files(*contents: str) -> Iterator[List[str]]:
    """Paths of files that only this user can read, removed afterwards.

    A provider CLI gets env values this way: a command's arguments are listed
    in the process table, the content of these files is not.
    """
    with tempfile.TemporaryDirectory(prefix="praisonai_deploy_") as folder:
        paths = []
        for index, content in enumerate(contents):
            path = os.path.join(folder, f"{index}.yaml")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(content)
            paths.append(path)
        yield paths


class BaseProvider(ABC):
    """Abstract base class for cloud providers."""
    
    def __init__(self, config: CloudConfig):
        """
        Initialize provider with configuration.
        
        Args:
            config: Cloud configuration
        """
        self.config = config
    
    @abstractmethod
    def deploy(self) -> DeployResult:
        """
        Deploy to cloud provider.
        
        Returns:
            DeployResult with deployment information
        """
        pass
    
    @abstractmethod
    def doctor(self) -> DoctorReport:
        """
        Run provider-specific health checks.
        
        Returns:
            DoctorReport with check results
        """
        pass
    
    @abstractmethod
    def plan(self) -> Dict[str, Any]:
        """
        Generate deployment plan without executing.
        
        Returns:
            Dictionary with planned deployment configuration
        """
        pass
    
    @abstractmethod
    def status(self) -> DeployStatus:
        """
        Get current deployment status.
        
        Returns:
            DeployStatus with current state and info
        """
        pass
    
    @abstractmethod
    def destroy(self, force: bool = False) -> DestroyResult:
        """
        Destroy/delete the deployed service.
        
        Args:
            force: Force deletion without confirmation
            
        Returns:
            DestroyResult with deletion information
        """
        pass

    def _unapplied_settings(self) -> list:
        """CloudConfig values that Railway and Render do not send to their CLI.

        CloudConfig declares env_vars, cpu, memory, image, region and instance
        counts, validates them (extra="forbid") and echoes them from
        `deploy validate --json`. Railway and Render send none of them, so a
        config naming env_vars={"OPENAI_API_KEY": ...} deployed an app without
        its key and reported success.

        Wiring them needs flags verified against the real CLIs, which were not
        installed when this was written -- guessing at flag names would turn a
        silent omission into a broken deploy. Naming them is the honest half,
        and costs nothing.
        """
        cfg = self.config
        pending = []
        if cfg.env_vars:
            pending.append(f"env_vars ({', '.join(sorted(cfg.env_vars))})")
        if cfg.image:
            pending.append("image")
        if cfg.cpu not in (None, "256"):
            pending.append("cpu")
        if cfg.memory not in (None, "512"):
            pending.append("memory")
        if cfg.region:
            pending.append("region")
        if cfg.min_instances not in (None, 1) or cfg.max_instances not in (None, 10):
            pending.append("min_instances/max_instances")
        return pending


def get_provider(config: CloudConfig) -> BaseProvider:
    """
    Get provider instance based on configuration.
    
    Args:
        config: Cloud configuration
        
    Returns:
        Provider instance
        
    Raises:
        ValueError: If provider is not supported
    """
    from ._registry import CloudProviderRegistry
    
    registry = CloudProviderRegistry.default()
    provider_name = config.provider.value if hasattr(config.provider, 'value') else str(config.provider)
    cls = registry.resolve(provider_name.lower())
    return cls(config)
