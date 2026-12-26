"""Agent module for AI agents - uses lazy loading for performance

The Agent class has been decomposed into focused modules for better maintainability:
- tool_execution: Tool calling and execution functionality  
- chat_handler: Chat and conversation management
- session_manager: Session persistence and state management

Backward compatibility is maintained via mixins in the main Agent class.
"""

from .. import _litellm_env  # noqa: F401  (before litellm loads a .env)

# Lazy loading cache
_lazy_cache = {}

def __getattr__(name):
    """Lazy load agent classes to avoid importing rich at startup."""
    if name in _lazy_cache:
        return _lazy_cache[name]
    
    # Core Agent - always needed
    if name == 'Agent':
        from .agent import Agent
        _lazy_cache[name] = Agent
        return Agent
    if name == 'BudgetExceededError':
        from .agent import BudgetExceededError
        _lazy_cache[name] = BudgetExceededError
        return BudgetExceededError
    if name == 'Heartbeat':
        from .heartbeat import Heartbeat
        _lazy_cache[name] = Heartbeat
        return Heartbeat
    if name == 'HeartbeatConfig':
        from .heartbeat import HeartbeatConfig
        _lazy_cache[name] = HeartbeatConfig
        return HeartbeatConfig
    if name == 'InterruptController':
        from .interrupt import InterruptController
        _lazy_cache[name] = InterruptController
        return InterruptController
    if name in ('RunOutcome', 'TerminalReason'):
        from . import run_outcome as _run_outcome_module
        value = getattr(_run_outcome_module, name)
        _lazy_cache[name] = value
        return value
    if name == 'prompt_prefix_signature':
        from .prompt_cache import prompt_prefix_signature
        _lazy_cache[name] = prompt_prefix_signature
        return prompt_prefix_signature
    
    # Specialized agents - lazy loaded (import rich)
    if name == 'ImageAgent':
        from .image_agent import ImageAgent
        _lazy_cache[name] = ImageAgent
        return ImageAgent
    elif name == 'VideoAgent':
        from .video_agent import VideoAgent
        _lazy_cache[name] = VideoAgent
        return VideoAgent
    elif name == 'VideoConfig':
        from .video_agent import VideoConfig
        _lazy_cache[name] = VideoConfig
        return VideoConfig
    elif name == 'AudioAgent':
        from .audio_agent import AudioAgent
        _lazy_cache[name] = AudioAgent
        return AudioAgent
    elif name == 'AudioConfig':
        from .audio_agent import AudioConfig
        _lazy_cache[name] = AudioConfig
        return AudioConfig
    elif name == 'OCRAgent':
        from .ocr_agent import OCRAgent
        _lazy_cache[name] = OCRAgent
        return OCRAgent
    elif name == 'OCRConfig':
        from .ocr_agent import OCRConfig
        _lazy_cache[name] = OCRConfig
        return OCRConfig
    elif name == 'ContextAgent':
        from .context_agent import ContextAgent
        _lazy_cache[name] = ContextAgent
        return ContextAgent
    elif name == 'create_context_agent':
        from .context_agent import create_context_agent
        _lazy_cache[name] = create_context_agent
        return create_context_agent
    elif name == 'RouterAgent':
        from .router_agent import RouterAgent
        _lazy_cache[name] = RouterAgent
        return RouterAgent
    elif name == 'VisionAgent':
        from .vision_agent import VisionAgent
        _lazy_cache[name] = VisionAgent
        return VisionAgent
    elif name == 'VisionConfig':
        from .vision_agent import VisionConfig
        _lazy_cache[name] = VisionConfig
        return VisionConfig
    elif name == 'EmbeddingAgent':
        from .embedding_agent import EmbeddingAgent
        _lazy_cache[name] = EmbeddingAgent
        return EmbeddingAgent
    elif name == 'EmbeddingConfig':
        from .embedding_agent import EmbeddingConfig
        _lazy_cache[name] = EmbeddingConfig
        return EmbeddingConfig
    elif name == 'RealtimeAgent':
        from .realtime_agent import RealtimeAgent
        _lazy_cache[name] = RealtimeAgent
        return RealtimeAgent
    elif name == 'RealtimeConfig':
        from .realtime_agent import RealtimeConfig
        _lazy_cache[name] = RealtimeConfig
        return RealtimeConfig
    elif name == 'CodeAgent':
        from .code_agent import CodeAgent
        _lazy_cache[name] = CodeAgent
        return CodeAgent
    elif name == 'CodeConfig':
        from .code_agent import CodeConfig
        _lazy_cache[name] = CodeConfig
        return CodeConfig
    
    # Handoff - lightweight
    _handoff_names = {
        'Handoff', 'handoff_filters', 'parallel_handoffs',
        'RECOMMENDED_PROMPT_PREFIX', 'prompt_with_handoff_instructions',
        'HandoffConfig', 'HandoffResult', 'HandoffInputData',
        'ContextPolicy', 'HandoffError', 'HandoffCycleError', 
        'HandoffDepthError', 'HandoffTimeoutError', 'HandoffValidationError',
        'TypedHandoff'
    }
    if name in _handoff_names:
        from . import handoff as _handoff_module
        value = getattr(_handoff_module, name)
        _lazy_cache[name] = value
        return value
    
    # Deep research agent
    _deep_research_names = {
        'DeepResearchAgent', 'DeepResearchResponse', 'Citation',
        'ReasoningStep', 'WebSearchCall', 'CodeExecutionStep',
        'MCPCall', 'FileSearchCall', 'Provider'
    }
    if name in _deep_research_names:
        from . import deep_research_agent as _dr_module
        value = getattr(_dr_module, name)
        _lazy_cache[name] = value
        return value
    
    # Query rewriter agent
    _query_rewriter_names = {'QueryRewriterAgent', 'RewriteStrategy', 'RewriteResult'}
    if name in _query_rewriter_names:
        from . import query_rewriter_agent as _qr_module
        value = getattr(_qr_module, name)
        _lazy_cache[name] = value
        return value
    
    # Prompt expander agent
    _prompt_expander_names = {'PromptExpanderAgent', 'ExpandStrategy', 'ExpandResult'}
    if name in _prompt_expander_names:
        from . import prompt_expander_agent as _pe_module
        value = getattr(_pe_module, name)
        _lazy_cache[name] = value
        return value
    
    # Protocols - lightweight
    _protocol_names = {
        'AgentProtocol', 'RunnableAgentProtocol', 'ToolAwareAgentProtocol',
        'MemoryAwareAgentProtocol', 'FullAgentProtocol', 'ContextEngineerProtocol',
        'RealtimeSessionProtocol',
    }
    if name in _protocol_names:
        from . import protocols as _protocols_module
        value = getattr(_protocols_module, name)
        _lazy_cache[name] = value
        return value
    
    # Message Steering - lightweight protocols and implementations
    _steering_names = {
        'MessageSteeringProtocol', 'AgentSteeringProtocol', 'SteeringPriority',
        'SteeringMessage', 'MessageSteering', 'SteeringMixin'
    }
    if name in _steering_names:
        if name in {'MessageSteeringProtocol', 'AgentSteeringProtocol', 'SteeringPriority', 'SteeringMessage'}:
            from . import protocols as _protocols_module
            value = getattr(_protocols_module, name)
        else:
            from . import message_steering as _steering_module
            value = getattr(_steering_module, name)
        _lazy_cache[name] = value
        return value
    
    # Decomposed mixins - for advanced use cases
    if name == 'ToolExecutionMixin':
        from .tool_execution import ToolExecutionMixin
        _lazy_cache[name] = ToolExecutionMixin
        return ToolExecutionMixin
    elif name == 'ChatHandlerMixin':
        from .chat_handler import ChatHandlerMixin
        _lazy_cache[name] = ChatHandlerMixin
        return ChatHandlerMixin
    elif name == 'SessionManagerMixin':
        from .session_manager import SessionManagerMixin
        _lazy_cache[name] = SessionManagerMixin
        return SessionManagerMixin
    elif name == 'ChatMixin':
        from .chat_mixin import ChatMixin
        _lazy_cache[name] = ChatMixin
        return ChatMixin
    elif name == 'ExecutionMixin':
        from .execution_mixin import ExecutionMixin
        _lazy_cache[name] = ExecutionMixin
        return ExecutionMixin
    elif name == 'MemoryMixin':
        from .memory_mixin import MemoryMixin
        _lazy_cache[name] = MemoryMixin
        return MemoryMixin
    elif name == 'AttachmentError':
        from .attachments import AttachmentError
        _lazy_cache[name] = AttachmentError
        return AttachmentError
    elif name == 'build_attachment_parts':
        from .attachments import build_attachment_parts
        _lazy_cache[name] = build_attachment_parts
        return build_attachment_parts
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'Agent',
    'BudgetExceededError',
    'Heartbeat',
    'HeartbeatConfig',
    'InterruptController',
    'RunOutcome',
    'TerminalReason',
    'prompt_prefix_signature',
    'ImageAgent',
    'VideoAgent',
    'VideoConfig',
    'AudioAgent',
    'AudioConfig',
    'OCRAgent',
    'OCRConfig',
    'VisionAgent',
    'VisionConfig',
    'EmbeddingAgent',
    'EmbeddingConfig',
    'RealtimeAgent',
    'RealtimeConfig',
    'CodeAgent',
    'CodeConfig',
    'ContextAgent',
    'create_context_agent',
    'Handoff',
    'handoff',
    'handoff_filters',
    'parallel_handoffs',
    'RECOMMENDED_PROMPT_PREFIX',
    'prompt_with_handoff_instructions',
    'HandoffConfig',
    'HandoffResult',
    'HandoffInputData',
    'ContextPolicy',
    'HandoffError',
    'HandoffCycleError',
    'HandoffDepthError',
    'HandoffTimeoutError',
    'HandoffValidationError',
    'TypedHandoff',
    'RouterAgent',
    'DeepResearchAgent',
    'DeepResearchResponse',
    'Citation',
    'ReasoningStep',
    'WebSearchCall',
    'CodeExecutionStep',
    'MCPCall',
    'FileSearchCall',
    'Provider',
    'QueryRewriterAgent',
    'RewriteStrategy',
    'RewriteResult',
    'PromptExpanderAgent',
    'ExpandStrategy',
    'ExpandResult',
    # Protocols
    'AgentProtocol',
    'RunnableAgentProtocol',
    'ToolAwareAgentProtocol',
    'MemoryAwareAgentProtocol',
    'FullAgentProtocol',
    'ContextEngineerProtocol',
    'RealtimeSessionProtocol',
    # Message Steering
    'MessageSteeringProtocol',
    'AgentSteeringProtocol',
    'SteeringPriority',
    'SteeringMessage',
    'MessageSteering',
    'SteeringMixin',
    # Decomposed mixins (for advanced use cases)
    'ToolExecutionMixin',
    'ChatHandlerMixin',
    'SessionManagerMixin',
    'ChatMixin',
    'ExecutionMixin',
    'MemoryMixin',
    # Attachments
    'AttachmentError',
    'build_attachment_parts',
]