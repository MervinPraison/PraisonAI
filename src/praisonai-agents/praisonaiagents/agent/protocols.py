"""
Agent Protocol Definitions.

Provides Protocol interfaces that define the minimal contract for agent implementations.
This enables:
- Mocking agents in tests without real LLM calls
- Creating custom agent implementations
- Type checking with static analyzers

These protocols are lightweight and have zero performance impact.
"""
from typing import Protocol, runtime_checkable, Optional, Any, AsyncIterator, Callable, Dict, List
from enum import IntEnum
from dataclasses import dataclass


class SteeringPriority(IntEnum):
    """Priority levels for steering messages."""
    LOW = 1
    NORMAL = 5
    HIGH = 10
    URGENT = 20
    INTERRUPT = 30  # Immediate interruption


@dataclass
class SteeringMessage:
    """A steering message with priority and metadata."""
    content: str
    priority: SteeringPriority = SteeringPriority.NORMAL
    metadata: Optional[Dict[str, Any]] = None


@runtime_checkable
class AgentProtocol(Protocol):
    """
    Minimal Protocol for agent implementations.
    
    This defines the essential interface that any agent must provide.
    It enables proper mocking and testing without real LLM dependencies.
    
    Example:
        ```python
        # Create a mock agent for testing
        class MockAgent:
            @property
            def name(self) -> str:
                return "TestAgent"
            
            def chat(self, prompt: str, **kwargs) -> str:
                return "Mock response"
            
            async def achat(self, prompt: str, **kwargs) -> str:
                return "Async mock response"
        
        # Use in tests
        agent: AgentProtocol = MockAgent()
        result = agent.chat("Hello")
        ```
    """
    
    @property
    def name(self) -> str:
        """Agent's name identifier."""
        ...
    
    def chat(self, prompt: str, **kwargs) -> str:
        """
        Synchronous chat with the agent.
        
        Args:
            prompt: The user prompt or message
            **kwargs: Additional optional parameters (temperature, tools, etc.)
            
        Returns:
            The agent's response as a string
        """
        ...
    
    async def achat(self, prompt: str, **kwargs) -> str:
        """
        Asynchronous chat with the agent.
        
        Args:
            prompt: The user prompt or message
            **kwargs: Additional optional parameters (temperature, tools, etc.)
            
        Returns:
            The agent's response as a string
        """
        ...


@runtime_checkable
class RunnableAgentProtocol(AgentProtocol, Protocol):
    """
    Extended Protocol for agents that support run/start methods.
    
    This extends AgentProtocol with the run/start interface used
    by the Agent class for task execution.
    """
    
    def run(self, prompt: str, **kwargs) -> str:
        """Run the agent with a prompt (alias for chat in most cases)."""
        ...
    
    def start(self, prompt: str, **kwargs) -> str:
        """Start the agent with a prompt."""
        ...
    
    async def arun(self, prompt: str, **kwargs) -> str:
        """Async run the agent with a prompt."""
        ...
    
    async def astart(self, prompt: str, **kwargs) -> str:
        """Async start the agent with a prompt."""
        ...


@runtime_checkable
class ToolAwareAgentProtocol(AgentProtocol, Protocol):
    """
    Protocol for agents that support tools.
    
    This extends AgentProtocol with tool-related properties.
    """
    
    @property
    def tools(self) -> List[Any]:
        """List of tools available to the agent."""
        ...


@runtime_checkable  
class MemoryAwareAgentProtocol(AgentProtocol, Protocol):
    """
    Protocol for agents that support memory.
    
    This extends AgentProtocol with memory-related properties.
    """
    
    @property
    def chat_history(self) -> List[Dict[str, Any]]:
        """The agent's conversation history."""
        ...
    
    def clear_history(self) -> None:
        """Clear the agent's conversation history."""
        ...


# Composite protocol for fully-featured agents
@runtime_checkable
class FullAgentProtocol(RunnableAgentProtocol, ToolAwareAgentProtocol, MemoryAwareAgentProtocol, Protocol):
    """
    Complete Protocol for full-featured agents.
    
    This combines all agent protocol features for agents that support
    the full interface (chat, run, tools, memory).
    """
    pass


@runtime_checkable
class ContextEngineerProtocol(Protocol):
    """
    Protocol for Context Engineering agents.
    
    Defines the interface for agents that perform codebase analysis,
    PRP (Product Requirements Prompt) generation, and implementation planning.
    
    This protocol enables:
    - Lightweight core with protocol definition only
    - Heavy implementations in wrapper/tools
    - Easy mocking for tests
    
    Example:
        ```python
        class MockContextEngineer:
            def analyze_codebase(self, path: str) -> Dict[str, Any]:
                return {"project": path, "patterns": []}
            
            def generate_prp(self, request: str, analysis: Dict = None) -> str:
                return f"PRP for: {request}"
            
            async def aanalyze_codebase(self, path: str) -> Dict[str, Any]:
                return await self.analyze_codebase(path)
        ```
    """
    
    def analyze_codebase(self, project_path: str) -> Dict[str, Any]:
        """
        Analyze a codebase and extract patterns, structure, and conventions.
        
        Args:
            project_path: Path to the project directory
            
        Returns:
            Analysis results including patterns, architecture, conventions
        """
        ...
    
    def generate_prp(
        self, 
        feature_request: str, 
        context_analysis: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate a Product Requirements Prompt (PRP) for a feature.
        
        Args:
            feature_request: Description of the feature to implement
            context_analysis: Optional codebase analysis to include
            
        Returns:
            Comprehensive PRP document as string
        """
        ...
    
    def create_implementation_blueprint(
        self,
        feature_request: str,
        context_analysis: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Create a step-by-step implementation blueprint.
        
        Args:
            feature_request: Description of the feature
            context_analysis: Optional codebase analysis
            
        Returns:
            Blueprint with implementation steps, files to modify, etc.
        """
        ...
    
    async def aanalyze_codebase(self, project_path: str) -> Dict[str, Any]:
        """Async version of analyze_codebase."""
        ...
    
    async def agenerate_prp(
        self,
        feature_request: str,
        context_analysis: Optional[Dict[str, Any]] = None
    ) -> str:
        """Async version of generate_prp."""
        ...


@runtime_checkable
class HttpLauncherProtocol(Protocol):
    """
    Protocol for HTTP server launchers.
    
    This defines the interface for launching HTTP servers for agents.
    The core SDK defines the protocol, while heavy implementations
    (FastAPI, uvicorn) live in the wrapper layer.
    
    Example:
        ```python
        class FastAPILauncher:
            def launch(self, agent, path="/", port=8000, host="127.0.0.1", debug=False):
                # FastAPI implementation
                pass
        
        # In Agent class
        launcher: HttpLauncherProtocol = get_http_launcher()
        launcher.launch(self, path, port, host, debug)
        ```
    """
    
    def launch(
        self,
        agent: Any,
        path: str = "/",
        port: int = 8000,
        host: str = "127.0.0.1",
        debug: bool = False
    ) -> None:
        """
        Launch HTTP server for the agent.
        
        Args:
            agent: The agent instance to serve
            path: API endpoint path (default: '/')
            port: Server port (default: 8000)
            host: Server host (default: '127.0.0.1')
            debug: Enable debug mode (default: False)
        """
        ...


@runtime_checkable
class McpLauncherProtocol(Protocol):
    """
    Protocol for MCP (Model Context Protocol) server launchers.
    
    This defines the interface for launching MCP servers for agents.
    The core SDK defines the protocol, while heavy implementations
    (FastMCP, uvicorn) live in the wrapper layer.
    """
    
    def launch(
        self,
        agent: Any,
        path: str = "/",
        port: int = 8000,
        host: str = "127.0.0.1",
        debug: bool = False
    ) -> None:
        """
        Launch MCP server for the agent.
        
        Args:
            agent: The agent instance to serve
            path: Base path for MCP endpoints
            port: Server port (default: 8000)
            host: Server host (default: '127.0.0.1')
            debug: Enable debug mode (default: False)
        """
        ...


@runtime_checkable
class ManagedBackendProtocol(Protocol):
    """Protocol for external managed agent backends.
    
    Defines the contract between PraisonAI Agent's delegation layer
    (``execution_mixin._delegate_to_backend``) and any managed agent
    infrastructure provider (Anthropic Managed Agents, etc.).
    
    The Core SDK defines *what* — this protocol.
    The Wrapper implements *how* — the provider-specific adapter.
    
    Lifecycle::
    
        backend = SomeManagedBackend(config={...})
        agent = Agent(name="coder", backend=backend)
        result = agent.start("Write a script")  # delegates to backend.execute()
    
    Implementations must handle:
    - Agent/environment/session creation and caching
    - Event streaming (agent.message, agent.tool_use, session.status_idle)
    - Custom tool calls (agent.custom_tool_use → user.custom_tool_result)
    - Tool confirmation (always_ask policy → user.tool_confirmation)
    - Usage tracking (input_tokens, output_tokens)
    - Session reset for multi-turn isolation
    
    Example::
    
        class MockManagedBackend:
            async def execute(self, prompt: str, **kwargs) -> str:
                return "mock response"
            
            async def stream(self, prompt: str, **kwargs):
                yield "mock "
                yield "response"
            
            def reset_session(self) -> None:
                pass
            
            def reset_all(self) -> None:
                pass
        
        assert isinstance(MockManagedBackend(), ManagedBackendProtocol)
    """
    
    async def execute(self, prompt: str, **kwargs) -> str:
        """Execute a prompt on managed infrastructure and return the full response.
        
        This is the primary entry point called by Agent._delegate_to_backend().
        
        Args:
            prompt: The user message to send to the managed agent.
            **kwargs: Provider-specific options (e.g., timeout, metadata).
            
        Returns:
            The agent's complete text response.
        """
        ...
    
    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        """Stream a prompt response as text chunks.
        
        Yields text fragments as the managed agent produces them.
        Used when Agent is invoked with stream=True.
        
        Args:
            prompt: The user message.
            **kwargs: Provider-specific options.
            
        Yields:
            Text chunks from the agent's response.
        """
        ...
        yield ""  # type: ignore[misc]
    
    def reset_session(self) -> None:
        """Discard the cached session so the next execute() creates a fresh one.
        
        The agent and environment remain cached for reuse.
        """
        ...
    
    def reset_all(self) -> None:
        """Discard all cached state (agent, environment, session, client).
        
        Next execute() call will re-create everything from scratch.
        """
        ...

    # ── Optional methods (default no-ops for backward compat) ──

    def update_agent(self, **kwargs) -> None:
        """Update an existing managed agent's configuration.
        
        Allows changing system prompt, tools, model, etc. on a previously
        created agent without recreating it.
        
        Args:
            **kwargs: Fields to update (system, tools, model, name, etc.).
        """
        ...

    def interrupt(self) -> None:
        """Send a user interrupt to the active session.
        
        Signals the managed agent to stop its current work (equivalent to
        ``user.interrupt`` event in the Anthropic API).
        """
        ...

    def retrieve_session(self) -> Dict[str, Any]:
        """Retrieve the current managed session's metadata and usage.
        
        Returns:
            Dict with session info (id, status, usage, etc.).
        """
        ...

    def list_sessions(self, **kwargs) -> List[Dict[str, Any]]:
        """List sessions for the current agent.
        
        Args:
            **kwargs: Provider-specific filters (limit, status, etc.).
            
        Returns:
            List of session summary dicts.
        """
        ...


@runtime_checkable
class MessageSteeringProtocol(Protocol):
    """
    Protocol for message steering during agent execution.
    
    This protocol enables real-time communication with agents during
    long-running operations, allowing users to provide mid-execution
    guidance, feedback, and course corrections.
    
    Example:
        ```python
        class BasicMessageSteering:
            def queue_message(self, message: str, priority: int = 5) -> str:
                # Add to internal queue
                return "msg_001"
            
            def get_pending_messages(self) -> List[SteeringMessage]:
                # Return queued messages
                return []
            
            def process_steering(self, context: dict) -> bool:
                # Check for messages and update context
                return False
        
        agent = Agent(name="assistant", message_steering=BasicMessageSteering())
        ```
    """
    
    def queue_message(self, message: str, priority: int = 5) -> str:
        """
        Queue a steering message for the agent.
        
        Args:
            message: The steering message content
            priority: Message priority (higher = more urgent)
            
        Returns:
            Message ID for tracking
        """
        ...
    
    def get_pending_messages(self) -> List[Any]:
        """
        Get all pending steering messages.
        
        Returns:
            List of pending messages ordered by priority
        """
        ...
    
    def process_steering(self, context: Optional[Dict[str, Any]] = None) -> bool:
        """
        Process any pending steering messages and update execution context.
        
        This method is called during agent execution to check for
        and process any steering messages that have been queued.
        
        Args:
            context: Optional execution context to update
            
        Returns:
            True if messages were processed, False otherwise
        """
        ...
    
    def clear_messages(self) -> int:
        """
        Clear all pending messages.
        
        Returns:
            Number of messages cleared
        """
        ...
    
    def has_pending_messages(self) -> bool:
        """
        Check if there are pending steering messages.
        
        Returns:
            True if messages are pending, False otherwise
        """
        ...
    
    @property
    def enabled(self) -> bool:
        """
        Whether message steering is enabled.
        
        Returns:
            True if steering is enabled, False otherwise
        """
        ...


@runtime_checkable
class AgentSteeringProtocol(Protocol):
    """
    Protocol for agents that support message steering.
    
    This extends the agent interface with steering capabilities,
    allowing real-time message injection during execution.
    """
    
    def steer(self, message: str, priority: int = 5, *, source: Optional[str] = None) -> str:
        """
        Send a steering message to the agent during execution.

        This can be called while the agent is running to provide
        real-time guidance or course corrections.

        Args:
            message: The steering message
            priority: Message priority (higher = more urgent)
            source: Name of the outside system the message comes from, if it
                is external data instead of user guidance

        Returns:
            Message ID for tracking
        """
        ...
    
    def get_steering_status(self) -> Dict[str, Any]:
        """
        Get current steering status.
        
        Returns:
            Dict with pending message count, last processed time, etc.
        """
        ...
    
    @property
    def message_steering_enabled(self) -> bool:
        """Whether message steering is enabled for this agent."""
        ...


@runtime_checkable
class RealtimeSessionProtocol(Protocol):
    """Protocol for bidirectional multimodal realtime sessions.

    Defines the minimal async transport contract for streaming text, audio,
    video/screen frames, and tool outputs to a realtime model session while
    receiving asynchronous events via ``on_event``.
    """

    async def connect(self) -> None:
        """Open the realtime session connection."""
        ...

    async def disconnect(self) -> None:
        """Close the realtime session connection and release resources."""
        ...

    async def send_text(self, text: str) -> None:
        """Send a text utterance or instruction into the active session."""
        ...

    async def send_audio(self, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        """Send raw PCM audio bytes into the active session."""
        ...

    async def send_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> None:
        """Send an encoded image/frame into the active session."""
        ...

    async def send_tool_result(self, tool_call_id: str, output: Any) -> None:
        """Return a tool execution output matching ``tool_call_id``."""
        ...

    async def cancel_response(self) -> None:
        """Cancel or interrupt the model's currently streaming response."""
        ...

    def on_event(self, callback: Callable[[Any], Any]) -> None:
        """Register a callback invoked for each incoming realtime event."""
        ...


__all__ = [
    'AgentProtocol',
    'RunnableAgentProtocol', 
    'ToolAwareAgentProtocol',
    'MemoryAwareAgentProtocol',
    'FullAgentProtocol',
    'ContextEngineerProtocol',
    'HttpLauncherProtocol',
    'McpLauncherProtocol',
    'ManagedBackendProtocol',
    'RealtimeSessionProtocol',
    'SteeringPriority',
    'SteeringMessage',
    'MessageSteeringProtocol',
    'AgentSteeringProtocol',
]
