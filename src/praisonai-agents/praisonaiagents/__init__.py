"""
Praison AI Agents - A package for hierarchical AI agent task execution

This module uses lazy loading to minimize import time and memory usage.
Heavy dependencies like litellm are only loaded when actually needed.
"""

# =============================================================================
# NAMING CONVENTION GUIDE (Simplified patterns for consistency)
# =============================================================================
# | Pattern       | When to Use             | Examples                        |
# |---------------|-------------------------|----------------------------------|
# | add_X         | Register something      | add_hook, add_tool, add_profile |
# | get_X         | Retrieve something      | get_tool, get_profile           |
# | remove_X      | Unregister something    | remove_hook, remove_tool        |
# | has_X         | Check existence         | has_hook, has_tool              |
# | list_X        | List all items          | list_tools, list_profiles       |
# | enable_X      | Turn on feature         | enable_telemetry                |
# | disable_X     | Turn off feature        | disable_telemetry               |
# | XConfig       | Configuration class     | MemoryConfig, HooksConfig       |
# | @decorator    | Decorator               | @tool, @add_hook                |
# |---------------|-------------------------|----------------------------------|
# | set_default_X | Internal/advanced only  | (don't simplify - internal)     |
# | create_X      | Factory function        | (already well-named)            |
# =============================================================================

# =============================================================================
# NAMESPACE PACKAGE GUARD
# =============================================================================
# Detect if we're loaded as a namespace package (which indicates stale artifacts
# in site-packages). This happens when there's a praisonaiagents/ directory in
# site-packages without an __init__.py file.
#
# Root cause: Partial uninstall or version mismatch leaves directories that
# Python's PathFinder treats as namespace packages, shadowing the real package.
# =============================================================================
if __file__ is None:
    import warnings as _ns_warnings
    _ns_warnings.warn(
        "praisonaiagents is loaded as a namespace package, which indicates "
        "stale artifacts in site-packages. This will cause import errors. "
        "Fix: Remove the stale directory with:\n"
        "  rm -rf $(python -c \"import site; print(site.getsitepackages()[0])\")/praisonaiagents/\n"
        "Then reinstall: pip install praisonaiagents",
        ImportWarning,
        stacklevel=1
    )
    del _ns_warnings

# Apply warning patch BEFORE any imports to intercept warnings at the source
from . import _warning_patch  # noqa: F401

# Import centralized logging configuration FIRST
from . import _logging

# Configure root logger after logging is initialized
_logging.configure_root_logger()

# Import configuration (lightweight, no heavy deps)
from . import _config

# Note: tools, config, memory, workflows, db, obs, knowledge and mcp are lazy-loaded via __getattr__ due to heavy deps

# Embedding API - LAZY LOADED via __getattr__ for performance
# Supports: embedding, embeddings, aembedding, aembeddings, EmbeddingResult, get_dimensions

# Workflows - LAZY LOADED (moved to __getattr__)
# Workflow, Task, WorkflowContext, StepResult, Route, Parallel, Loop, Repeat, etc.

# Guardrails - LAZY LOADED (imports main.py which imports rich)
# GuardrailResult and LLMGuardrail moved to __getattr__

# Handoff - LAZY LOADED (moved to __getattr__)
# Handoff, handoff, handoff_filters, etc.

# Flow display - LAZY LOADED (moved to __getattr__)
# FlowDisplay and track_workflow are now lazy loaded

# Main display utilities - LAZY LOADED to avoid importing rich at startup
# These are only needed when output=verbose, not for silent mode
# Moved to __getattr__ for lazy loading

# ============================================================================
# LAZY LOADING CONFIGURATION
# ============================================================================
# Using centralized _lazy.py utility for DRY, thread-safe lazy loading.
# All heavy dependencies are loaded on-demand to minimize import time.
# ============================================================================

from ._lazy import lazy_import, create_lazy_getattr_with_fallback

# Thread-safe cache for lazy-loaded values
_lazy_cache = {}

# ============================================================================
# LAZY IMPORT MAPPING
# ============================================================================
# Maps attribute names to (module_path, attr_name) tuples.
# This is the single source of truth for all lazy imports.
# ============================================================================

_LAZY_IMPORTS = {
    # Version information (lazy loaded to avoid file I/O on import)
    '__version__': ('praisonaiagents._version', '__version__'),
    
    # Tools (moved from eager imports for lazy loading)
    'Tools': ('praisonaiagents.tools.tools', 'Tools'),
    'BaseTool': ('praisonaiagents.tools.base', 'BaseTool'),
    'ToolResult': ('praisonaiagents.tools.base', 'ToolResult'),
    'ToolValidationError': ('praisonaiagents.tools.base', 'ToolValidationError'),
    'validate_tool': ('praisonaiagents.tools.base', 'validate_tool'),
    'tool': ('praisonaiagents.tools.decorator', 'tool'),
    'FunctionTool': ('praisonaiagents.tools.decorator', 'FunctionTool'),
    'get_registry': ('praisonaiagents.tools.registry', 'get_registry'),
    'register_tool': ('praisonaiagents.tools.registry', 'register_tool'),
    'get_tool': ('praisonaiagents.tools.registry', 'get_tool'),
    'ToolRegistry': ('praisonaiagents.tools.registry', 'ToolRegistry'),
    
    # Toolsets (named toolset groups)
    'ToolsetSpec': ('praisonaiagents.toolsets', 'ToolsetSpec'),
    'ToolsetRegistry': ('praisonaiagents.toolsets', 'ToolsetRegistry'),
    'get_toolset_registry': ('praisonaiagents.toolsets', 'get_toolset_registry'),
    'register_toolset': ('praisonaiagents.toolsets', 'register_toolset'),
    'resolve_toolset': ('praisonaiagents.toolsets', 'resolve_toolset'),
    'resolve_toolsets': ('praisonaiagents.toolsets', 'resolve_toolsets'),
    'list_toolsets': ('praisonaiagents.toolsets', 'list_toolsets'),
    'get_toolset': ('praisonaiagents.toolsets', 'get_toolset'),
    'unregister_toolset': ('praisonaiagents.toolsets', 'unregister_toolset'),
    'has_toolset': ('praisonaiagents.toolsets', 'has_toolset'),

    # Model-family-aware harness (base prompt + edit-format selection)
    'HarnessProfile': ('praisonaiagents.model_harness.profiles', 'HarnessProfile'),
    'resolve_harness': ('praisonaiagents.model_harness.profiles', 'resolve_harness'),
    'register_profile': ('praisonaiagents.model_harness.profiles', 'register_profile'),

    # Test doubles - drive an Agent offline and keep real requests out of a suite
    'ScriptedModel': ('praisonaiagents.model_harness.scripted', 'ScriptedModel'),
    'ScriptExhausted': ('praisonaiagents.model_harness.scripted', 'ScriptExhausted'),
    'allow_model_requests': ('praisonaiagents.model_harness.guard', 'allow_model_requests'),
    'no_model_requests': ('praisonaiagents.model_harness.guard', 'no_model_requests'),
    'ModelRequestBlocked': ('praisonaiagents.model_harness.guard', 'ModelRequestBlocked'),

    # Run outcomes - typed validation and agent execution results
    'AgentRunOutcome': ('praisonaiagents.run_outcome', 'AgentRunOutcome'),
    'RunStatus': ('praisonaiagents.run_outcome', 'RunStatus'),
    'TerminationReason': ('praisonaiagents.run_outcome', 'TerminationReason'),
    'termination_to_run_status': ('praisonaiagents.run_outcome', 'termination_to_run_status'),
    'validate_decision_string': ('praisonaiagents.run_outcome', 'validate_decision_string'),
    'RunTerminal': ('praisonaiagents.run_outcome', 'RunTerminal'),
    'merge_run_terminal': ('praisonaiagents.run_outcome', 'merge_run_terminal'),
    'is_sticky': ('praisonaiagents.run_outcome', 'is_sticky'),
    'collapse': ('praisonaiagents.run_outcome', 'collapse'),
    
    # Main display utilities (imports rich)
    'TaskOutput': ('praisonaiagents.main', 'TaskOutput'),
    'ReflectionOutput': ('praisonaiagents.output._legacy_reflection', 'ReflectionOutput'),
    'display_interaction': ('praisonaiagents.main', 'display_interaction'),
    'display_self_reflection': ('praisonaiagents.main', 'display_self_reflection'),
    'display_instruction': ('praisonaiagents.main', 'display_instruction'),
    'display_tool_call': ('praisonaiagents.main', 'display_tool_call'),
    'display_error': ('praisonaiagents.main', 'display_error'),
    'display_generating': ('praisonaiagents.main', 'display_generating'),
    'clean_triple_backticks': ('praisonaiagents.main', 'clean_triple_backticks'),
    'error_logs': ('praisonaiagents.main', 'error_logs'),
    'register_display_callback': ('praisonaiagents.main', 'register_display_callback'),
    'sync_display_callbacks': ('praisonaiagents.main', 'sync_display_callbacks'),
    'async_display_callbacks': ('praisonaiagents.main', 'async_display_callbacks'),
    
    # AgentFlow (primary) / Workflow (alias)
    'AgentFlow': ('praisonaiagents.workflows', 'AgentFlow'),
    'Workflow': ('praisonaiagents.workflows', 'Workflow'),  # Silent alias
    'Pipeline': ('praisonaiagents.workflows', 'Pipeline'),  # Silent alias
    'WorkflowContext': ('praisonaiagents.workflows', 'WorkflowContext'),
    'StepResult': ('praisonaiagents.workflows', 'StepResult'),
    'Route': ('praisonaiagents.workflows', 'Route'),
    'Parallel': ('praisonaiagents.workflows', 'Parallel'),
    'Loop': ('praisonaiagents.workflows', 'Loop'),
    'Repeat': ('praisonaiagents.workflows', 'Repeat'),
    'If': ('praisonaiagents.workflows', 'If'),
    'route': ('praisonaiagents.workflows', 'route'),
    'parallel': ('praisonaiagents.workflows', 'parallel'),
    'loop': ('praisonaiagents.workflows', 'loop'),
    'repeat': ('praisonaiagents.workflows', 'repeat'),
    'when': ('praisonaiagents.workflows', 'when'),
    'if_': ('praisonaiagents.workflows', 'if_'),
    'include': ('praisonaiagents.workflows', 'include'),
    'Include': ('praisonaiagents.workflows', 'Include'),
    'MAX_NESTING_DEPTH': ('praisonaiagents.workflows', 'MAX_NESTING_DEPTH'),
    'YAMLWorkflowParser': ('praisonaiagents.workflows', 'YAMLWorkflowParser'),
    'WorkflowHooksConfig': ('praisonaiagents.workflows', 'WorkflowHooksConfig'),
    
    # Conditions (Protocol-driven condition evaluation)
    'ConditionProtocol': ('praisonaiagents.conditions.protocols', 'ConditionProtocol'),
    'RoutingConditionProtocol': ('praisonaiagents.conditions.protocols', 'RoutingConditionProtocol'),
    'ExpressionCondition': ('praisonaiagents.conditions.evaluator', 'ExpressionCondition'),
    'DictCondition': ('praisonaiagents.conditions.evaluator', 'DictCondition'),
    'evaluate_condition': ('praisonaiagents.conditions.evaluator', 'evaluate_condition'),
    
    # Goal Engineering (structured, measurable goals + verification)
    'GoalEngineer': ('praisonaiagents.goal', 'GoalEngineer'),
    'GoalConfig': ('praisonaiagents.goal', 'GoalConfig'),
    'Goal': ('praisonaiagents.goal', 'Goal'),
    'SuccessCriterion': ('praisonaiagents.goal', 'SuccessCriterion'),
    'GoalVerificationResult': ('praisonaiagents.goal', 'GoalVerificationResult'),

    # Handoff
    'Handoff': ('praisonaiagents.agent.handoff', 'Handoff'),
    'handoff': ('praisonaiagents.agent.handoff', 'handoff'),
    'handoff_filters': ('praisonaiagents.agent.handoff', 'handoff_filters'),
    'parallel_handoffs': ('praisonaiagents.agent.handoff', 'parallel_handoffs'),
    'RECOMMENDED_PROMPT_PREFIX': ('praisonaiagents.agent.handoff', 'RECOMMENDED_PROMPT_PREFIX'),
    'prompt_with_handoff_instructions': ('praisonaiagents.agent.handoff', 'prompt_with_handoff_instructions'),
    'HandoffConfig': ('praisonaiagents.agent.handoff', 'HandoffConfig'),
    'HandoffToolPolicy': ('praisonaiagents.agent.handoff', 'HandoffToolPolicy'),
    'HandoffResult': ('praisonaiagents.agent.handoff', 'HandoffResult'),
    'HandoffInputData': ('praisonaiagents.agent.handoff', 'HandoffInputData'),
    'ContextPolicy': ('praisonaiagents.agent.handoff', 'ContextPolicy'),
    'HandoffError': ('praisonaiagents.errors', 'HandoffError'),
    'HandoffCycleError': ('praisonaiagents.errors', 'HandoffCycleError'),
    'HandoffDepthError': ('praisonaiagents.errors', 'HandoffDepthError'),
    'HandoffTimeoutError': ('praisonaiagents.errors', 'HandoffTimeoutError'),
    
    # Embedding API (Note: embedding/embeddings handled in custom_handler to override subpackage)
    'aembedding': ('praisonaiagents.embedding.embed', 'aembedding'),
    'aembeddings': ('praisonaiagents.embedding.embed', 'aembedding'),
    'embed': ('praisonaiagents.embedding.embed', 'embed'),
    'aembed': ('praisonaiagents.embedding.embed', 'aembed'),
    'EmbeddingResult': ('praisonaiagents.embedding.result', 'EmbeddingResult'),
    'get_dimensions': ('praisonaiagents.embedding.dimensions', 'get_dimensions'),

    # System One / Jev decision models (Ollama /v1/systemone)
    'system_one': ('praisonaiagents.decisions', 'system_one'),
    'asystem_one': ('praisonaiagents.decisions', 'asystem_one'),
    'SystemOneResult': ('praisonaiagents.decisions', 'SystemOneResult'),
    'choice_question': ('praisonaiagents.decisions', 'choice_question'),
    'noul_question': ('praisonaiagents.decisions', 'noul_question'),
    'score_question': ('praisonaiagents.decisions', 'score_question'),
    'is_decision_model': ('praisonaiagents.decisions', 'is_decision_model'),
    'DecisionRoutePlan': ('praisonaiagents.decisions', 'DecisionRoutePlan'),
    'DecisionTriageRouter': ('praisonaiagents.decisions', 'DecisionTriageRouter'),
    'triaged_start': ('praisonaiagents.decisions', 'triaged_start'),
    'triage_decision': ('praisonaiagents.decisions', 'triage_decision'),
    'default_ticket_triage_questions': ('praisonaiagents.decisions', 'default_ticket_triage_questions'),
    
    # Guardrails
    'GuardrailResult': ('praisonaiagents.guardrails', 'GuardrailResult'),
    'LLMGuardrail': ('praisonaiagents.guardrails', 'LLMGuardrail'),
    'GuardrailRetry': ('praisonaiagents.guardrails', 'GuardrailRetry'),
    
    # Approval (agent-centric approval backends)
    'AutoApproveBackend': ('praisonaiagents.approval.backends', 'AutoApproveBackend'),
    'ConsoleBackend': ('praisonaiagents.approval.backends', 'ConsoleBackend'),
    'require_approval': ('praisonaiagents.approval', 'require_approval'),
    
    # Flow display
    'FlowDisplay': ('praisonaiagents.flow_display', 'FlowDisplay'),
    'track_workflow': ('praisonaiagents.flow_display', 'track_workflow'),
    
    # CLI Backend Protocol (Protocol-driven external CLI integration)
    'CliBackendProtocol': ('praisonaiagents.cli_backend.protocols', 'CliBackendProtocol'),
    'CliBackendConfig': ('praisonaiagents.cli_backend.protocols', 'CliBackendConfig'),
    'CliSessionBinding': ('praisonaiagents.cli_backend.protocols', 'CliSessionBinding'),
    'CliBackendResult': ('praisonaiagents.cli_backend.protocols', 'CliBackendResult'),
    'CliBackendDelta': ('praisonaiagents.cli_backend.protocols', 'CliBackendDelta'),
    
    # Runtime Selection (Auto harness selection and registry)
    'AgentRuntimeProtocol': ('praisonaiagents.runtime.protocols', 'AgentRuntimeProtocol'),
    'resolve_runtime': ('praisonaiagents.runtime.registry', 'resolve_runtime'),
    'register_runtime': ('praisonaiagents.runtime.registry', 'register_runtime'),
    'list_runtimes': ('praisonaiagents.runtime.registry', 'list_runtimes'),
    
    # Agent classes
    'Agent': ('praisonaiagents.agent.agent', 'Agent'),
    'RunOutcome': ('praisonaiagents.agent.run_outcome', 'RunOutcome'),
    'RetryBackoffConfig': ('praisonaiagents.agent.retry_utils', 'RetryBackoffConfig'),
    'BudgetExceededError': ('praisonaiagents.errors', 'BudgetExceededError'),
    
    # Error hierarchy - structured exception handling
    'PraisonAIError': ('praisonaiagents.errors', 'PraisonAIError'),
    'ToolExecutionError': ('praisonaiagents.errors', 'ToolExecutionError'),
    'LLMError': ('praisonaiagents.errors', 'LLMError'),
    'ValidationError': ('praisonaiagents.errors', 'ValidationError'),
    'NetworkError': ('praisonaiagents.errors', 'NetworkError'),
    'PraisonAIConfigError': ('praisonaiagents.errors', 'PraisonAIConfigError'),
    'ErrorContextProtocol': ('praisonaiagents.errors', 'ErrorContextProtocol'),
    'Heartbeat': ('praisonaiagents.agent.heartbeat', 'Heartbeat'),
    'HeartbeatConfig': ('praisonaiagents.agent.heartbeat', 'HeartbeatConfig'),
    'ImageAgent': ('praisonaiagents.agent.image_agent', 'ImageAgent'),
    'VideoAgent': ('praisonaiagents.agent.video_agent', 'VideoAgent'),
    'VideoConfig': ('praisonaiagents.agent.video_agent', 'VideoConfig'),
    'AudioAgent': ('praisonaiagents.agent.audio_agent', 'AudioAgent'),
    'AudioConfig': ('praisonaiagents.agent.audio_agent', 'AudioConfig'),
    'OCRAgent': ('praisonaiagents.agent.ocr_agent', 'OCRAgent'),
    'OCRConfig': ('praisonaiagents.agent.ocr_agent', 'OCRConfig'),
    'ContextAgent': ('praisonaiagents.agent.context_agent', 'ContextAgent'),
    'create_context_agent': ('praisonaiagents.agent.context_agent', 'create_context_agent'),
    'DeepResearchAgent': ('praisonaiagents.agent.deep_research_agent', 'DeepResearchAgent'),
    'DeepResearchResponse': ('praisonaiagents.agent.deep_research_agent', 'DeepResearchResponse'),
    'ReasoningStep': ('praisonaiagents.agent.deep_research_agent', 'ReasoningStep'),
    'WebSearchCall': ('praisonaiagents.agent.deep_research_agent', 'WebSearchCall'),
    'CodeExecutionStep': ('praisonaiagents.agent.deep_research_agent', 'CodeExecutionStep'),
    'MCPCall': ('praisonaiagents.agent.deep_research_agent', 'MCPCall'),
    'FileSearchCall': ('praisonaiagents.agent.deep_research_agent', 'FileSearchCall'),
    'Provider': ('praisonaiagents.agent.deep_research_agent', 'Provider'),
    'QueryRewriterAgent': ('praisonaiagents.agent.query_rewriter_agent', 'QueryRewriterAgent'),
    'RewriteStrategy': ('praisonaiagents.agent.query_rewriter_agent', 'RewriteStrategy'),
    'RewriteResult': ('praisonaiagents.agent.query_rewriter_agent', 'RewriteResult'),
    'PromptExpanderAgent': ('praisonaiagents.agent.prompt_expander_agent', 'PromptExpanderAgent'),
    'ExpandStrategy': ('praisonaiagents.agent.prompt_expander_agent', 'ExpandStrategy'),
    'ExpandResult': ('praisonaiagents.agent.prompt_expander_agent', 'ExpandResult'),
    'VisionAgent': ('praisonaiagents.agent.vision_agent', 'VisionAgent'),
    'VisionConfig': ('praisonaiagents.agent.vision_agent', 'VisionConfig'),
    'EmbeddingAgent': ('praisonaiagents.agent.embedding_agent', 'EmbeddingAgent'),
    'EmbeddingConfig': ('praisonaiagents.agent.embedding_agent', 'EmbeddingConfig'),
    'RealtimeAgent': ('praisonaiagents.agent.realtime_agent', 'RealtimeAgent'),
    'RealtimeConfig': ('praisonaiagents.agent.realtime_agent', 'RealtimeConfig'),
    'CodeAgent': ('praisonaiagents.agent.code_agent', 'CodeAgent'),
    'CodeConfig': ('praisonaiagents.agent.code_agent', 'CodeConfig'),
    
    # AgentTeam (primary) / AgentManager, PraisonAIAgents (aliases)
    'AgentTeam': ('praisonaiagents.agents.agents', 'AgentTeam'),
    'AgentManager': ('praisonaiagents.agents.agents', 'AgentManager'),  # Silent alias
    'PraisonAIAgents': ('praisonaiagents.agents.agents', 'PraisonAIAgents'),  # Silent alias (pre-1.0 name)
    # Note: 'Agents' is handled by _custom_handler for deprecation warning
    'Task': ('praisonaiagents.task.task', 'Task'),
    'AutoAgents': ('praisonaiagents.agents.autoagents', 'AutoAgents'),
    'AutoRagAgent': ('praisonaiagents.agents.auto_rag_agent', 'AutoRagAgent'),
    'AutoRagConfig': ('praisonaiagents.agents.auto_rag_agent', 'AutoRagConfig'),
    'RagRetrievalPolicy': ('praisonaiagents.agents.auto_rag_agent', 'RetrievalPolicy'),
    
    # Session
    'Session': ('praisonaiagents.session', 'Session'),
    
    # AgentOS (primary) / AgentApp (alias) - protocol and config
    'AgentOSProtocol': ('praisonaiagents.app.protocols', 'AgentOSProtocol'),
    'AgentOSConfig': ('praisonaiagents.app', 'AgentOSConfig'),
    'AgentAppProtocol': ('praisonaiagents.app.protocols', 'AgentAppProtocol'),  # Silent alias
    'AgentAppConfig': ('praisonaiagents.app.config', 'AgentAppConfig'),  # Silent alias
    
    # MCP (optional)
    'MCP': ('praisonaiagents.mcp.mcp', 'MCP'),
    
    # Knowledge
    'Knowledge': ('praisonaiagents.knowledge.knowledge', 'Knowledge'),
    'Chunking': ('praisonaiagents.knowledge.chunking', 'Chunking'),
    'KnowledgeStoreProtocol': ('praisonaiagents.knowledge.protocols', 'KnowledgeStoreProtocol'),
    'ScopeRequiredError': ('praisonaiagents.knowledge.protocols', 'ScopeRequiredError'),
    'BackendNotAvailableError': ('praisonaiagents.knowledge.protocols', 'BackendNotAvailableError'),
    'FileTracker': ('praisonaiagents.knowledge.indexing', 'FileTracker'),
    'IndexResult': ('praisonaiagents.knowledge.indexing', 'IndexResult'),
    'CorpusStats': ('praisonaiagents.knowledge.indexing', 'CorpusStats'),
    
    # FastContext
    'FastContext': ('praisonaiagents.context.fast', 'FastContext'),
    'FastContextResult': ('praisonaiagents.context.fast', 'FastContextResult'),
    'FileMatch': ('praisonaiagents.context.fast', 'FileMatch'),
    'LineRange': ('praisonaiagents.context.fast', 'LineRange'),
    
    # RAG
    'RetrievalConfig': ('praisonaiagents.rag.retrieval_config', 'RetrievalConfig'),
    'RetrievalPolicy': ('praisonaiagents.rag.retrieval_config', 'RetrievalPolicy'),
    'CitationsMode': ('praisonaiagents.rag.retrieval_config', 'CitationsMode'),
    'ContextPack': ('praisonaiagents.rag.models', 'ContextPack'),
    'RAGResult': ('praisonaiagents.rag', 'RAGResult'),
    'Citation': ('praisonaiagents.rag', 'Citation'),
    'RAG': ('praisonaiagents.rag', 'RAG'),
    'RAGConfig': ('praisonaiagents.rag', 'RAGConfig'),
    'RAGCitation': ('praisonaiagents.rag', 'Citation'),
    
    # Skills
    'SkillManager': ('praisonaiagents.skills', 'SkillManager'),
    'SkillProperties': ('praisonaiagents.skills', 'SkillProperties'),
    'SkillMetadata': ('praisonaiagents.skills', 'SkillMetadata'),
    'SkillLoader': ('praisonaiagents.skills', 'SkillLoader'),
    'validate': ('praisonaiagents.skills', 'validate'),
    'validate_metadata': ('praisonaiagents.skills', 'validate_metadata'),
    'discover_skills': ('praisonaiagents.skills', 'discover_skills'),
    'load_skill': ('praisonaiagents.skills', 'load_skill'),
    'EnforcementLevel': ('praisonaiagents.skills', 'EnforcementLevel'),
    'SkillState': ('praisonaiagents.skills', 'SkillState'),
    
    # Memory
    'Memory': ('praisonaiagents.memory.memory', 'Memory'),
    'AutoMemory': ('praisonaiagents.memory', 'AutoMemory'),
    'ChromaMemory': ('praisonaiagents.memory.adapters.factories', 'create_chroma_memory_adapter'),
    'register_memory_adapter': ('praisonaiagents.memory.adapters', 'register_memory_adapter'),
    'register_memory_factory': ('praisonaiagents.memory.adapters', 'register_memory_factory'),
    'get_memory_adapter': ('praisonaiagents.memory.adapters', 'get_memory_adapter'),
    'list_memory_adapters': ('praisonaiagents.memory.adapters', 'list_memory_adapters'),
    'add_memory_adapter': ('praisonaiagents.memory.adapters.registry', 'add_memory_adapter'),
    'add_memory_factory': ('praisonaiagents.memory.adapters.registry', 'add_memory_factory'),
    'has_memory_adapter': ('praisonaiagents.memory.adapters', 'has_memory_adapter'),
    
    # Planning
    'Plan': ('praisonaiagents.planning', 'Plan'),
    'PlanStep': ('praisonaiagents.planning', 'PlanStep'),
    'TodoList': ('praisonaiagents.planning', 'TodoList'),
    'TodoItem': ('praisonaiagents.planning', 'TodoItem'),
    'PlanStorage': ('praisonaiagents.planning', 'PlanStorage'),
    'PlanningAgent': ('praisonaiagents.planning', 'PlanningAgent'),
    'ApprovalCallback': ('praisonaiagents.planning', 'ApprovalCallback'),
    'READ_ONLY_TOOLS': ('praisonaiagents.planning', 'READ_ONLY_TOOLS'),
    'RESTRICTED_TOOLS': ('praisonaiagents.planning', 'RESTRICTED_TOOLS'),
    
    # Trace (protocol-driven, for custom sinks) - AGENTS.md naming: XProtocol
    'ContextTraceSinkProtocol': ('praisonaiagents.trace', 'ContextTraceSinkProtocol'),
    'ContextTraceSink': ('praisonaiagents.trace', 'ContextTraceSink'),  # Backward compat alias
    'TraceSinkProtocol': ('praisonaiagents.trace', 'TraceSinkProtocol'),
    'TraceSink': ('praisonaiagents.trace', 'TraceSink'),  # Backward compat alias
    'ContextTraceEmitter': ('praisonaiagents.trace', 'ContextTraceEmitter'),
    'ContextEvent': ('praisonaiagents.trace', 'ContextEvent'),
    'ContextEventType': ('praisonaiagents.trace', 'ContextEventType'),
    'trace_context': ('praisonaiagents.trace', 'trace_context'),
    'ContextListSink': ('praisonaiagents.trace', 'ContextListSink'),
    'ContextNoOpSink': ('praisonaiagents.trace', 'ContextNoOpSink'),
    
    # Telemetry
    'get_telemetry': ('praisonaiagents.telemetry', 'get_telemetry'),
    'enable_telemetry': ('praisonaiagents.telemetry', 'enable_telemetry'),
    'disable_telemetry': ('praisonaiagents.telemetry', 'disable_telemetry'),
    'enable_performance_mode': ('praisonaiagents.telemetry', 'enable_performance_mode'),
    'disable_performance_mode': ('praisonaiagents.telemetry', 'disable_performance_mode'),
    'cleanup_telemetry_resources': ('praisonaiagents.telemetry', 'cleanup_telemetry_resources'),
    'MinimalTelemetry': ('praisonaiagents.telemetry', 'MinimalTelemetry'),
    'TelemetryCollector': ('praisonaiagents.telemetry', 'TelemetryCollector'),
    
    # UI (optional)
    'AGUI': ('praisonaiagents.ui.agui', 'AGUI'),
    'A2A': ('praisonaiagents.ui.a2a', 'A2A'),
    'A2UI': ('praisonaiagents.ui.a2ui', 'A2UI'),
    
    # Feature configs
    'MemoryConfig': ('praisonaiagents.config.feature_configs', 'MemoryConfig'),
    'KnowledgeConfig': ('praisonaiagents.config.feature_configs', 'KnowledgeConfig'),
    'PlanningConfig': ('praisonaiagents.config.feature_configs', 'PlanningConfig'),
    'ReflectionConfig': ('praisonaiagents.config.feature_configs', 'ReflectionConfig'),
    'RulesConfig': ('praisonaiagents.config.feature_configs', 'RulesConfig'),
    'GuardrailConfig': ('praisonaiagents.config.feature_configs', 'GuardrailConfig'),
    'WebConfig': ('praisonaiagents.config.feature_configs', 'WebConfig'),
    'OutputConfig': ('praisonaiagents.config.feature_configs', 'OutputConfig'),
    'ExecutionConfig': ('praisonaiagents.config.feature_configs', 'ExecutionConfig'),
    'PreCompactionMemoryFlushConfig': ('praisonaiagents.config.feature_configs', 'PreCompactionMemoryFlushConfig'),
    'TemplateConfig': ('praisonaiagents.config.feature_configs', 'TemplateConfig'),
    'CachingConfig': ('praisonaiagents.config.feature_configs', 'CachingConfig'),
    'HooksConfig': ('praisonaiagents.config.feature_configs', 'HooksConfig'),
    'SkillsConfig': ('praisonaiagents.config.feature_configs', 'SkillsConfig'),
    'AutonomyConfig': ('praisonaiagents.agent.autonomy', 'AutonomyConfig'),
    'EscalationStage': ('praisonaiagents.escalation.types', 'EscalationStage'),
    'EscalationPipeline': ('praisonaiagents.escalation.pipeline', 'EscalationPipeline'),
    'ObservabilityHooks': ('praisonaiagents.escalation.observability', 'ObservabilityHooks'),
    'ObservabilityEventType': ('praisonaiagents.escalation.observability', 'EventType'),
    'DoomLoopDetector': ('praisonaiagents.escalation.doom_loop', 'DoomLoopDetector'),
    'MemoryBackend': ('praisonaiagents.config.feature_configs', 'MemoryBackend'),
    'LearnConfig': ('praisonaiagents.config.feature_configs', 'LearnConfig'),
    'LearnScope': ('praisonaiagents.config.feature_configs', 'LearnScope'),
    'LearnMode': ('praisonaiagents.config.feature_configs', 'LearnMode'),
    'LearnBackend': ('praisonaiagents.config.feature_configs', 'LearnBackend'),
    'LearnProtocol': ('praisonaiagents.memory.learn.protocols', 'LearnProtocol'),
    'AsyncLearnProtocol': ('praisonaiagents.memory.learn.protocols', 'AsyncLearnProtocol'),
    'LearnManagerProtocol': ('praisonaiagents.memory.learn.protocols', 'LearnManagerProtocol'),
    'LearnManager': ('praisonaiagents.memory.learn', 'LearnManager'),
    'ChunkingStrategy': ('praisonaiagents.config.feature_configs', 'ChunkingStrategy'),
    'GuardrailAction': ('praisonaiagents.config.feature_configs', 'GuardrailAction'),
    'WebSearchProvider': ('praisonaiagents.config.feature_configs', 'WebSearchProvider'),
    'OutputPreset': ('praisonaiagents.config.feature_configs', 'OutputPreset'),
    'ExecutionPreset': ('praisonaiagents.config.feature_configs', 'ExecutionPreset'),
    'AutonomyLevel': ('praisonaiagents.config.feature_configs', 'AutonomyLevel'),
    'MultiAgentHooksConfig': ('praisonaiagents.config.feature_configs', 'MultiAgentHooksConfig'),
    'MultiAgentOutputConfig': ('praisonaiagents.config.feature_configs', 'MultiAgentOutputConfig'),
    'MultiAgentExecutionConfig': ('praisonaiagents.config.feature_configs', 'MultiAgentExecutionConfig'),
    'MultiAgentPlanningConfig': ('praisonaiagents.config.feature_configs', 'MultiAgentPlanningConfig'),
    'MultiAgentMemoryConfig': ('praisonaiagents.config.feature_configs', 'MultiAgentMemoryConfig'),
    'ToolConfig': ('praisonaiagents.config.feature_configs', 'ToolConfig'),
    'ToolSearchConfig': ('praisonaiagents.config.feature_configs', 'ToolSearchConfig'),
    
    # Context compaction policies
    'ContextCompactionPolicy': ('praisonaiagents.context.policy', 'ContextCompactionPolicy'),
    'ContextCompactionPolicyProtocol': ('praisonaiagents.context.policy', 'ContextCompactionPolicyProtocol'),
    'CompactionRoute': ('praisonaiagents.context.policy', 'CompactionRoute'),
    'CompactionStrategy': ('praisonaiagents.context.policy', 'CompactionStrategy'),
    'ContextBudgetResult': ('praisonaiagents.context.policy', 'ContextBudgetResult'),
    'get_default_policy': ('praisonaiagents.context.policy', 'get_default_policy'),
    'CONSERVATIVE_POLICY': ('praisonaiagents.context.policy', 'CONSERVATIVE_POLICY'),
    'BALANCED_POLICY': ('praisonaiagents.context.policy', 'BALANCED_POLICY'),
    'AGGRESSIVE_POLICY': ('praisonaiagents.context.policy', 'AGGRESSIVE_POLICY'),
    
    # Parameter resolver
    'resolve': ('praisonaiagents.config.param_resolver', 'resolve'),
    'ArrayMode': ('praisonaiagents.config.param_resolver', 'ArrayMode'),
    'resolve_memory': ('praisonaiagents.config.param_resolver', 'resolve_memory'),
    'resolve_knowledge': ('praisonaiagents.config.param_resolver', 'resolve_knowledge'),
    'resolve_output': ('praisonaiagents.config.param_resolver', 'resolve_output'),
    'resolve_execution': ('praisonaiagents.config.param_resolver', 'resolve_execution'),
    'resolve_web': ('praisonaiagents.config.param_resolver', 'resolve_web'),
    'resolve_planning': ('praisonaiagents.config.param_resolver', 'resolve_planning'),
    'resolve_reflection': ('praisonaiagents.config.param_resolver', 'resolve_reflection'),
    'resolve_context': ('praisonaiagents.config.param_resolver', 'resolve_context'),
    'resolve_autonomy': ('praisonaiagents.config.param_resolver', 'resolve_autonomy'),
    'resolve_caching': ('praisonaiagents.config.param_resolver', 'resolve_caching'),
    'resolve_hooks': ('praisonaiagents.config.param_resolver', 'resolve_hooks'),
    'resolve_skills': ('praisonaiagents.config.param_resolver', 'resolve_skills'),
    'resolve_routing': ('praisonaiagents.config.param_resolver', 'resolve_routing'),
    'resolve_guardrails': ('praisonaiagents.config.param_resolver', 'resolve_guardrails'),
    'resolve_guardrail_policies': ('praisonaiagents.config.param_resolver', 'resolve_guardrail_policies'),
    
    # Presets
    'MEMORY_PRESETS': ('praisonaiagents.config.presets', 'MEMORY_PRESETS'),
    'MEMORY_URL_SCHEMES': ('praisonaiagents.config.presets', 'MEMORY_URL_SCHEMES'),
    'OUTPUT_PRESETS': ('praisonaiagents.config.presets', 'OUTPUT_PRESETS'),
    'EXECUTION_PRESETS': ('praisonaiagents.config.presets', 'EXECUTION_PRESETS'),
    'WEB_PRESETS': ('praisonaiagents.config.presets', 'WEB_PRESETS'),
    'PLANNING_PRESETS': ('praisonaiagents.config.presets', 'PLANNING_PRESETS'),
    'REFLECTION_PRESETS': ('praisonaiagents.config.presets', 'REFLECTION_PRESETS'),
    'CONTEXT_PRESETS': ('praisonaiagents.config.presets', 'CONTEXT_PRESETS'),
    'AUTONOMY_PRESETS': ('praisonaiagents.config.presets', 'AUTONOMY_PRESETS'),
    'CACHING_PRESETS': ('praisonaiagents.config.presets', 'CACHING_PRESETS'),
    'MULTI_AGENT_OUTPUT_PRESETS': ('praisonaiagents.config.presets', 'MULTI_AGENT_OUTPUT_PRESETS'),
    'MULTI_AGENT_EXECUTION_PRESETS': ('praisonaiagents.config.presets', 'MULTI_AGENT_EXECUTION_PRESETS'),
    'GUARDRAIL_PRESETS': ('praisonaiagents.config.presets', 'GUARDRAIL_PRESETS'),
    'KNOWLEDGE_PRESETS': ('praisonaiagents.config.presets', 'KNOWLEDGE_PRESETS'),
    
    # Parse utilities
    'detect_url_scheme': ('praisonaiagents.config.parse_utils', 'detect_url_scheme'),
    'is_path_like': ('praisonaiagents.config.parse_utils', 'is_path_like'),
    'suggest_similar': ('praisonaiagents.config.parse_utils', 'suggest_similar'),
    'is_policy_string': ('praisonaiagents.config.parse_utils', 'is_policy_string'),
    'parse_policy_string': ('praisonaiagents.config.parse_utils', 'parse_policy_string'),
    
    # Context management
    'ContextConfig': ('praisonaiagents.context.models', 'ContextConfig'),
    'OptimizerStrategy': ('praisonaiagents.context.models', 'OptimizerStrategy'),
    'ManagerConfig': ('praisonaiagents.context.manager', 'ManagerConfig'),
    'ContextManager': ('praisonaiagents.context.manager', 'ContextManager'),
    
    # db shortcut (handled by custom_handler to return _LazyDbModule instance)
    # Note: 'obs' is handled by custom_handler to return _LazyObsModule instance
    
    # Gateway protocols and config (implementations in praisonai wrapper)
    'GatewayProtocol': ('praisonaiagents.gateway.protocols', 'GatewayProtocol'),
    'GatewaySessionProtocol': ('praisonaiagents.gateway.protocols', 'GatewaySessionProtocol'),
    'GatewayClientProtocol': ('praisonaiagents.gateway.protocols', 'GatewayClientProtocol'),
    'GatewayEvent': ('praisonaiagents.gateway.protocols', 'GatewayEvent'),
    'GatewayMessage': ('praisonaiagents.gateway.protocols', 'GatewayMessage'),
    'GatewayEventType': ('praisonaiagents.gateway.protocols', 'EventType'),
    'GatewayConfig': ('praisonaiagents.gateway.config', 'GatewayConfig'),
    'SessionConfig': ('praisonaiagents.gateway.config', 'SessionConfig'),
    
    # Bot protocols and config (implementations in praisonai wrapper)
    'BotProtocol': ('praisonaiagents.bots.protocols', 'BotProtocol'),
    'BotMessage': ('praisonaiagents.bots.protocols', 'BotMessage'),
    'BotUser': ('praisonaiagents.bots.protocols', 'BotUser'),
    'BotChannel': ('praisonaiagents.bots.protocols', 'BotChannel'),
    'MessageType': ('praisonaiagents.bots.protocols', 'MessageType'),
    'BotConfig': ('praisonaiagents.bots.config', 'BotConfig'),
    'BotOSProtocol': ('praisonaiagents.bots.protocols', 'BotOSProtocol'),
    'BotOSConfig': ('praisonaiagents.bots.config', 'BotOSConfig'),
    'PlatformCapabilities': ('praisonaiagents.bots.protocols', 'PlatformCapabilities'),
    'BasePlatformAdapter': ('praisonaiagents.bots.base', 'BasePlatformAdapter'),
    'SendResult': ('praisonaiagents.bots.base', 'SendResult'),
    
    # Sandbox protocols and config (implementations in praisonai wrapper)
    'SandboxProtocol': ('praisonaiagents.sandbox.protocols', 'SandboxProtocol'),
    'SandboxResult': ('praisonaiagents.sandbox.protocols', 'SandboxResult'),
    'SandboxStatus': ('praisonaiagents.sandbox.protocols', 'SandboxStatus'),
    'ResourceLimits': ('praisonaiagents.sandbox.protocols', 'ResourceLimits'),
    'SandboxConfig': ('praisonaiagents.sandbox.config', 'SandboxConfig'),
    'SecurityPolicy': ('praisonaiagents.sandbox.config', 'SecurityPolicy'),
    
    # Managed backend protocol (implementation + config in praisonai wrapper)
    'ManagedBackendProtocol': ('praisonaiagents.agent.protocols', 'ManagedBackendProtocol'),

    # Framework adapter protocol (implementations in praisonai wrapper / praisonai-frameworks)
    'FrameworkAdapterProtocol': ('praisonaiagents.frameworks.protocols', 'FrameworkAdapterProtocol'),
    'BaseFrameworkAdapter': ('praisonaiagents.frameworks.base', 'BaseFrameworkAdapter'),
    
    # Managed agent events (provider-agnostic)
    'ManagedEvent': ('praisonaiagents.managed.events', 'ManagedEvent'),
    'AgentMessageEvent': ('praisonaiagents.managed.events', 'AgentMessageEvent'),
    'ToolUseEvent': ('praisonaiagents.managed.events', 'ToolUseEvent'),
    'CustomToolUseEvent': ('praisonaiagents.managed.events', 'CustomToolUseEvent'),
    'SessionIdleEvent': ('praisonaiagents.managed.events', 'SessionIdleEvent'),
    'SessionErrorEvent': ('praisonaiagents.managed.events', 'SessionErrorEvent'),
    'EventType': ('praisonaiagents.managed.events', 'EventType'),
    'StopReason': ('praisonaiagents.managed.events', 'StopReason'),
    
    # Model failover
    'AuthProfile': ('praisonaiagents.llm.failover', 'AuthProfile'),
    'ProviderStatus': ('praisonaiagents.llm.failover', 'ProviderStatus'),
    'FailoverConfig': ('praisonaiagents.llm.failover', 'FailoverConfig'),
    'FailoverManager': ('praisonaiagents.llm.failover', 'FailoverManager'),
    
    # Plugins - Core classes
    'PluginManager': ('praisonaiagents.plugins', 'PluginManager'),
    'Plugin': ('praisonaiagents.plugins', 'Plugin'),
    'PluginInfo': ('praisonaiagents.plugins', 'PluginInfo'),
    'PluginHook': ('praisonaiagents.plugins', 'PluginHook'),
    'FunctionPlugin': ('praisonaiagents.plugins', 'FunctionPlugin'),
    'get_plugin_manager': ('praisonaiagents.plugins', 'get_plugin_manager'),
    
    # Plugins - Protocols
    'PluginProtocol': ('praisonaiagents.plugins', 'PluginProtocol'),
    'ToolPluginProtocol': ('praisonaiagents.plugins', 'ToolPluginProtocol'),
    'HookPluginProtocol': ('praisonaiagents.plugins', 'HookPluginProtocol'),
    'AgentPluginProtocol': ('praisonaiagents.plugins', 'AgentPluginProtocol'),
    'LLMPluginProtocol': ('praisonaiagents.plugins', 'LLMPluginProtocol'),
    
    # Plugins - Single-file plugin support
    'PluginMetadata': ('praisonaiagents.plugins', 'PluginMetadata'),
    'PluginParseError': ('praisonaiagents.plugins', 'PluginParseError'),
    'parse_plugin_header': ('praisonaiagents.plugins', 'parse_plugin_header'),
    'parse_plugin_header_from_file': ('praisonaiagents.plugins', 'parse_plugin_header_from_file'),
    'discover_plugins': ('praisonaiagents.plugins', 'discover_plugins'),
    'load_plugin': ('praisonaiagents.plugins', 'load_plugin'),
    'discover_and_load_plugins': ('praisonaiagents.plugins', 'discover_and_load_plugins'),
    'get_default_plugin_dirs': ('praisonaiagents.plugins', 'get_default_plugin_dirs'),
    'get_plugin_template': ('praisonaiagents.plugins', 'get_plugin_template'),
    'ensure_plugin_dir': ('praisonaiagents.plugins', 'ensure_plugin_dir'),
    
    # Config loader - for config-driven defaults
    'get_config': ('praisonaiagents.config.loader', 'get_config'),
    'get_default': ('praisonaiagents.config.loader', 'get_default'),
    'get_plugins_config': ('praisonaiagents.config.loader', 'get_plugins_config'),
    'get_defaults_config': ('praisonaiagents.config.loader', 'get_defaults_config'),
    'apply_config_defaults': ('praisonaiagents.config.loader', 'apply_config_defaults'),
    'validate_config': ('praisonaiagents.config.loader', 'validate_config'),
    'get_config_path': ('praisonaiagents.config.loader', 'get_config_path'),
    'ConfigValidationError': ('praisonaiagents.config.loader', 'ConfigValidationError'),
    'PraisonConfig': ('praisonaiagents.config.loader', 'PraisonConfig'),
    'PluginsConfig': ('praisonaiagents.config.loader', 'PluginsConfig'),
    'DefaultsConfig': ('praisonaiagents.config.loader', 'DefaultsConfig'),
    
    # Centralized Logging Utilities
    'get_logger': ('praisonaiagents._logging', 'get_logger'),
    'configure_structured_logging': ('praisonaiagents._logging', 'configure_structured_logging'),
    'StructuredFormatter': ('praisonaiagents._logging', 'StructuredFormatter'),
}

# ============================================================================
# SUBPACKAGE FUNCTION OVERRIDES
# ============================================================================
# Some subpackage names conflict with function names we want to export.
# Override them here to return the function instead of the module.
# ============================================================================

# Override 'embedding' and 'embeddings' at module level to prevent subpackage import
# These need to be set after _LAZY_IMPORTS is defined but before __getattr__ is created
def _get_embedding_func():
    """Lazy getter for embedding function."""
    # Import with alias to avoid overwriting the module proxy
    from .embedding.embed import embedding as _embedding_func
    return _embedding_func

# Create lazy properties that override the submodule
class _EmbeddingProxy:
    """Proxy object that loads embedding function on first access."""
    def __init__(self):
        self._func = None
    
    def _load(self):
        """Load the actual embedding function if not already loaded."""
        if self._func is None:
            self._func = _get_embedding_func()
        return self._func
    
    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)
    
    def __getattr__(self, name):
        return getattr(self._load(), name)
    
    @property
    def __wrapped__(self):
        """Support for inspect.signature() and functools.wraps."""
        return self._load()
    
    @property
    def __signature__(self):
        """Support for inspect.signature()."""
        import inspect
        return inspect.signature(self._load())
    
    def __repr__(self):
        return f"<lazy proxy for {self._load()!r}>"

_global_embedding_proxy = _EmbeddingProxy()

def _custom_handler(name, cache):
    """Handle special cases that need custom logic."""
    import warnings
    
    # Agents is a silent alias for AgentManager
    if name == "Agents":
        value = lazy_import('praisonaiagents.agents.agents', 'AgentManager', cache)
        cache['AgentManager'] = value
        cache['Agents'] = value
        return value
        
    # Handle embedding specifically if missing from module dict due to submodule reload
    if name in ("embedding", "embeddings"):
        return _global_embedding_proxy
    
    # Module imports (return the module itself)
    if name == 'tools':
        import importlib
        mod = importlib.import_module('.tools', 'praisonaiagents')
        cache['tools'] = mod
        return mod
    if name == 'config':
        import importlib
        mod = importlib.import_module('.config', 'praisonaiagents')
        cache['config'] = mod
        return mod
    if name == 'memory':
        import importlib
        mod = importlib.import_module('.memory', 'praisonaiagents')
        cache['memory'] = mod
        return mod
    if name == 'workflows':
        import importlib
        mod = importlib.import_module('.workflows', 'praisonaiagents')
        cache['workflows'] = mod
        return mod
    if name == 'obs':
        import importlib
        mod = importlib.import_module('.obs', 'praisonaiagents')
        cache['obs'] = mod.obs  # Return the _LazyObsModule instance, not the module
        return mod.obs
    if name == 'db':
        import importlib
        mod = importlib.import_module('.db', 'praisonaiagents')
        cache['db'] = mod.db  # Return the _LazyDbModule instance, not the module
        return mod.db
    if name == 'toolsets':
        import importlib
        mod = importlib.import_module('.toolsets', 'praisonaiagents')
        cache['toolsets'] = mod
        return mod
    
    raise AttributeError(f"Not handled by custom_handler: {name}")


# Override the submodule with our function proxy
embedding = _global_embedding_proxy
embeddings = embedding  # embeddings is an alias


# Create the __getattr__ function using centralized utility
__getattr__ = create_lazy_getattr_with_fallback(
    mapping=_LAZY_IMPORTS,
    module_name=__name__,
    cache=_lazy_cache,
    fallback_modules=[],  # Note: 'embedding' excluded to avoid conflict with embedding() function
    custom_handler=_custom_handler
)


# Initialize telemetry only if explicitly enabled via config
def _init_telemetry():
    """Initialize telemetry if enabled via environment variable."""
    if not _config.TELEMETRY_ENABLED:
        return
    
    try:
        from .telemetry import get_telemetry
        from .telemetry.integration import auto_instrument_all
        
        _telemetry = get_telemetry()
        if _telemetry and _telemetry.enabled:
            use_performance_mode = _config.PERFORMANCE_MODE and not (
                _config.FULL_TELEMETRY or _config.AUTO_INSTRUMENT
            )
            auto_instrument_all(_telemetry, performance_mode=use_performance_mode)
            
            # Track package import for basic usage analytics
            try:
                _telemetry.track_feature_usage("package_import")
            except Exception:
                import logging
                logging.getLogger(__name__).debug(
                    "Telemetry package_import tracking failed", exc_info=True)
    except Exception:
        # Never break user applications, but leave a trace of why telemetry is off.
        import logging
        logging.getLogger(__name__).debug("Telemetry initialization failed", exc_info=True)


# Only initialize telemetry if explicitly enabled
_init_telemetry()


def warmup(include_litellm: bool = False, include_openai: bool = True) -> dict:
    """
    Pre-import heavy dependencies to reduce first-call latency.
    
    NOTE: For default OpenAI usage (llm="gpt-4o-mini"), warmup is NOT needed.
    The default path uses the native OpenAI SDK which is fast (~100ms import).
    
    Warmup is only beneficial when using LiteLLM backend, which is triggered by:
    - Using "/" in model name (e.g., llm="openai/gpt-4o-mini")
    - Passing a dict config (e.g., llm={"model": "gpt-4o-mini"})
    - Using base_url parameter
    
    Args:
        include_litellm: Pre-import LiteLLM (~2-3s). Only needed for multi-provider support.
        include_openai: Pre-import OpenAI SDK (~100ms). Default path, usually fast.
    
    Returns:
        dict: Timing information for each component warmed up
    
    Example:
        # For LiteLLM multi-provider usage:
        from praisonaiagents import warmup
        warmup(include_litellm=True)  # Pre-load LiteLLM
        
        agent = Agent(llm="anthropic/claude-3-sonnet")  # Now faster
        
        # For default OpenAI usage, no warmup needed:
        agent = Agent(llm="gpt-4o-mini")  # Already fast!
    """
    import time
    timings = {}
    
    if include_openai:
        start = time.perf_counter()
        try:
            import openai
            timings['openai'] = (time.perf_counter() - start) * 1000
        except ImportError:
            timings['openai'] = -1  # Not available
    
    if include_litellm:
        start = time.perf_counter()
        try:
            from . import _litellm_env  # noqa: F401  (before litellm loads a .env)
            import litellm
            # Also configure litellm to avoid first-call overhead
            litellm.telemetry = False
            litellm.set_verbose = False
            litellm.drop_params = True
            litellm.modify_params = True
            timings['litellm'] = (time.perf_counter() - start) * 1000
        except ImportError:
            timings['litellm'] = -1  # Not available
    
    return timings


# ============================================================================
# PUBLIC API: __all__ (controls IDE autocomplete and `from X import *`)
# ============================================================================
# DESIGN: Keep __all__ minimal for clean IDE experience.
# All 186+ symbols are still accessible via __getattr__ for backwards compat.
# Organized imports available via sub-packages: config, tools, memory, workflows
# ============================================================================

# Static types for the lazy exports below (D-04). Type checkers and editors
# read these; at runtime TYPE_CHECKING is False and __getattr__ stays lazy.
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from . import config, memory, tools, workflows
    from .agent.agent import Agent
    from .agent.autonomy import AutonomyConfig
    from .agent.retry_utils import RetryBackoffConfig
    from .agent.run_outcome import RunOutcome
    from .agents.agents import AgentTeam
    from .agents.agents import AgentTeam as AgentManager, AgentTeam as Agents, AgentTeam as PraisonAIAgents
    from .app.config import AgentAppConfig, AgentAppConfig as AgentOSConfig
    from .app.protocols import AgentOSProtocol, AgentOSProtocol as AgentAppProtocol
    from .approval.backends import AutoApproveBackend
    from .config.feature_configs import AutonomyLevel
    from .embedding.dimensions import get_dimensions
    from .embedding.embed import aembedding, aembedding as aembeddings
    from .embedding.result import EmbeddingResult
    from .task.task import Task
    from .tools.decorator import tool
    from .tools.tools import Tools
    from .workflows.workflows import AgentFlow, AgentFlow as Pipeline, AgentFlow as Workflow

__all__ = [
    # Version information
    '__version__',
    
    # Core classes - the essentials
    'Agent',
    'RunOutcome',
    'RetryBackoffConfig',
    'AgentTeam',  # Primary class for multi-agent coordination (v1.0+)
    'AgentManager',  # Silent alias for AgentTeam
    'PraisonAIAgents',  # Silent alias for AgentTeam (pre-1.0 name)
    'Agents',  # Deprecated alias for AgentTeam (emits warning)
    'Task',
    
    # AgentFlow (deterministic pipelines)
    'AgentFlow',  # Primary class for workflows (v1.0+)
    'Workflow',  # Silent alias for AgentFlow
    'Pipeline',  # Silent alias for AgentFlow
    
    # AgentOS (production deployment protocols)
    'AgentOSProtocol',  # Primary protocol for deployment (v1.0+)
    'AgentOSConfig',  # Primary config for deployment (v1.0+)
    'AgentAppProtocol',  # Silent alias for AgentOSProtocol
    'AgentAppConfig',  # Silent alias for AgentOSConfig
    
    # Tool essentials
    'tool',
    'Tools',
    
    # Approval (agent-centric approval backends)
    'AutoApproveBackend',
    
    # Embedding API - simplified imports
    # Usage: from praisonaiagents import embedding, EmbeddingResult
    'embedding',
    'embeddings',  # Plural alias (OpenAI style)
    'aembedding',
    'aembeddings',  # Plural alias for async
    'EmbeddingResult',
    'get_dimensions',
    
    # Autonomy
    'AutonomyConfig',
    'AutonomyLevel',
    
    # Sub-packages for organized imports
    # Usage: import praisonaiagents as pa; pa.config.MemoryConfig
    'config',
    'tools',
    'memory',
    'workflows',
]


def __dir__():
    """
    Return clean list for dir() - matches __all__ plus standard attributes.
    
    This keeps IDE autocomplete clean while preserving full backwards
    compatibility via __getattr__ for all 186+ legacy exports.
    """
    return list(__all__) + [
        # Standard module attributes
        '__name__', '__doc__', '__file__', '__path__', '__package__',
        '__loader__', '__spec__', '__cached__', '__builtins__',
    ]


# ============================================================================
# BACKWARDS COMPATIBILITY: Legacy __all__ items (for reference)
# ============================================================================
# All items below are still importable via __getattr__ but NOT in autocomplete:
# - ImageAgent, ContextAgent, create_context_agent, PraisonAIAgents
# - BaseTool, ToolResult, ToolValidationError, validate_tool, FunctionTool
# - ToolRegistry, get_registry, register_tool, get_tool
# - TaskOutput, ReflectionOutput, AutoAgents, AutoRagAgent, AutoRagConfig
# - Session, Memory, db, obs, Knowledge, Chunking
# - GuardrailResult, LLMGuardrail, Handoff, handoff, handoff_filters
# - MemoryConfig, KnowledgeConfig, PlanningConfig, OutputConfig, etc.
# - Workflow, Task, Route, Parallel, Loop, Repeat, Pipeline, etc.
# - MCP, FlowDisplay, track_workflow, FastContext, etc.
# - Plan, PlanStep, TodoList, PlanningAgent, ApprovalCallback, etc.
# - RAG, RAGConfig, RAGResult, AGUI, A2A, A2UI, etc.
# - All telemetry, display, and utility functions
# ============================================================================
