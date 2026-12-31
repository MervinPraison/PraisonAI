"""
Base components for PraisonAI Scheduler.

This module provides shared functionality for all schedulers:
- ScheduleParser: Parse schedule expressions into intervals
- ExecutorInterface: Abstract interface for executors
- PraisonAgentExecutor: Executor for PraisonAI agents
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional
from .shared import ScheduleParser  # Single source of truth
from praisonai._async_bridge import run_sync
from ._dispatch import adispatch_agent

logger = logging.getLogger(__name__)

class ExecutorInterface(ABC):
    """Abstract interface for executors."""
    
    @abstractmethod
    def execute(self, task: str) -> Any:
        """
        Execute a task.
        
        Args:
            task: Task description or instruction
            
        Returns:
            Execution result
            
        Raises:
            Exception: If execution fails
        """
        pass


class PraisonAgentExecutor(ExecutorInterface):
    """Executor for PraisonAI agents."""
    
    def __init__(self, agent, timeout: Optional[float] = None):
        """
        Initialize executor with a PraisonAI agent.
        
        Args:
            agent: PraisonAI Agent instance (must have start() or astart() method)
            timeout: Seconds after which a run is cancelled (None = no limit)
        """
        self.agent = agent
        self.timeout = timeout
        
    def execute(self, task: str) -> Any:
        """
        Execute the agent with given task.
        
        Args:
            task: Task description for the agent
            
        Returns:
            Agent execution result
            
        Raises:
            Exception: If agent execution fails
        """
        try:
            # Without ``timeout``, run_sync would use its own limit of 300 seconds.
            return run_sync(adispatch_agent(self.agent, task), timeout=self.timeout or None)
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            raise
