/**
 * PraisonAI TypeScript SDK
 * 
 * The primary API surface consists of three core classes:
 * - Agent: Single AI agent with instructions, tools, and optional persistence
 * - Agents: Multi-agent orchestration (sequential or parallel)
 * - Workflow: Step-based workflow execution
 * 
 * @example Quickstart (3 lines)
 * ```typescript
 * import { Agent } from 'praisonai';
 * const agent = new Agent({ instructions: "You are helpful" });
 * await agent.chat("Hello!");
 * ```
 * 
 * @example With tools (5 lines)
 * ```typescript
 * const getWeather = (city: string) => `Weather in ${city}: 20°C`;
 * const agent = new Agent({ instructions: "You provide weather", tools: [getWeather] });
 * await agent.chat("Weather in Paris?");
 * ```
 * 
 * @example With persistence (4 lines)
 * ```typescript
 * import { Agent, db } from 'praisonai';
 * const agent = new Agent({ instructions: "You are helpful", db: db("sqlite:./data.db") });
 * await agent.chat("Hello!");
 * ```
 * 
 * @example Multi-agent (6 lines)
 * ```typescript
 * import { Agent, Agents } from 'praisonai';
 * const researcher = new Agent({ instructions: "Research the topic" });
 * const writer = new Agent({ instructions: "Write based on research" });
 * const agents = new Agents([researcher, writer]);
 * await agents.start();
 * ```
 */

// ============================================================================
// CORE API - The main classes users should use
// ============================================================================

// Agent - Single agent with instructions, tools, and optional persistence
// AgentTeam is the primary class (Python parity), Agents/PraisonAIAgents are silent aliases
export { Agent, AgentTeam, AgentTeam as Team, Agents, PraisonAIAgents, Router } from './agent';
export type { AgentOptions, RunOptions, SimpleAgentConfig, AgentTeamConfig, PraisonAIAgentsConfig, SimpleRouterConfig, SimpleRouteConfig, AgentEvent, AgentStreamOptions, StopReason, AgentMessage } from './agent';
export type { FileDiff } from './snapshot/file-history';
export type { ProjectInstructionsConfig } from './agent/project-instructions';
export type { AgentAsTool } from './agent/features/as-tool';
export type { AutonomyResult, AutonomyCompletionReason, RunAutonomousOptions } from './agent/autonomous-run';
export type { VerificationHook, VerificationResult } from './agent/features/autonomy';
export type { CommandCheck, FileCheck } from './agent/features/verification';
export type { RunGoalOptions } from './goal/loop';
export type { EvaluationLoopResult, IterationResult, RunUntilOptions } from './eval/loop';
export type {
  AgentChatOptions, AgentChatCallOptions, AgentExecuteTask, AgentTaskLike,
  AgentRetryConfig, AgentMemoryStore, AgentGuardrailFunction, AgentGuardrailEntry,
  AgentGuardrailInput, AgentHooksInput, AgentWebConfig, AgentTeamProcess, AgentTeamStartOptions,
  AgentTeamStartDictOptions, AgentTeamStartResultOptions, AgentTeamStartOptionsInput, AgentTeamRunOptions, AgentTeamStreamOptions,
  TeamUsageMetrics, TeamUsageReport, TeamUsageSummary,
  TeamEvent, TeamEventSource, TeamResult, TeamTaskResult, TeamRunError, TaskCallback, TaskGuardrail, TaskOnError,
} from './agent';
export type { Schema, Infer, JsonSchema } from './tools/infer';
export type { AgentAnswerEvent, AgentAnswerOptions, PartialAnswer } from './agent/loop/typed-output';
export type { AgentRunOptions, WithOutcome } from './agent/options';
export type { EndedRun } from './agent/run-outcome';
export type { RunStep, RunToolCall } from './agent/loop/types';
export type { AgentPromptParts } from './agent/features/chat-options';
export type { AgentCostSummary } from './agent/features/budget';
export type { AISDKModelObject } from './llm/providers/ai-sdk/model-object-types';
export { TASK_STATUS } from './agent';

// Workflow - Step-based workflow execution
// AgentFlow is the primary class (Python parity), Workflow/Pipeline are silent aliases
export {
  AgentFlow, Workflow, Pipeline, parallel, route, loop, repeat,
  // New: Python-parity Loop and Repeat classes
  Loop, loopPattern, Repeat, repeatPattern,
  Pause, pause,
} from './workflows';
export { InMemoryStepCache } from './workflows/step-cache';
export { FileStepCache } from './workflows/file-step-cache';
// Task - `{ description, agent }` for an AgentTeam, `{ name, execute }` for an AgentFlow
export { Task, type TeamTask } from './agent/public-task';
export type {
  WorkflowContext, StepResult, TaskConfig,
  LoopConfig, LoopResult, RepeatConfig, RepeatResult, RepeatContext,
  StepContextConfig, StepOutputConfig, StepExecutionConfig, StepRoutingConfig,
  StepCacheProtocol, StepCacheEntry, PauseConfig, FlowPause,
  AgentFlowConfig, AgentFlowRunOptions, FlowEvent, FlowEventSource, FlowResult, FlowRun, FlowHistoryEntry, WorkflowGraph, WorkflowGraphNode, WorkflowGraphEdge,
} from './workflows';

// AgentOS - Production deployment platform for AI agents
// AgentOS is the primary class (Python parity), AgentApp is a silent alias
export {
  AgentOS, AgentApp,
  type AgentOSConfig, type AgentAppConfig,
  type AgentOSProtocol, type AgentAppProtocol,
  DEFAULT_AGENTOS_CONFIG, mergeConfig,
} from './os';
export type { AgentOSOptions, AgentAppOptions } from './os';

// Database factory - Python-like db() shortcut
export { db, createDbAdapter, getDefaultDbAdapter, setDefaultDbAdapter, createDbTraceAdapter } from './db';
export type { DbAdapter, DbConfig, DbMessage, DbRun, DbTrace } from './db';

// ============================================================================
// TOOLS - Function tools and tool registry
// ============================================================================
// The Python-named exports resolve HERE, to the registry that holds tools by
// name -- the analogue of praisonaiagents/tools/registry.py. They used to point
// at the factory registry below, where `register_tool(myFn)` was a type error
// and `get_tool` built an instance rather than looking one up.
export {
  BaseTool, type ToolResult, ToolValidationError, validateTool, validate_tool, createTool,
  FunctionTool, tool, ToolRegistry,
  getRegistry, registerTool, getTool, hasTool, removeTool, listTools, getToolDefinitions,
  get_registry, register_tool, get_tool, has_tool, remove_tool, list_tools,
  get_tool_definitions, add_tool,
  TOOL_TRUST_LEVELS,
  // Subagent Tool (agent-as-tool pattern)
  SubagentTool, createSubagentTool, createSubagentTools, createDelegator,
  type ToolConfig, type ToolContext, type ToolParameters,
  type RegisterableTool, type RegisterToolOptions, type ToolTrustLevel,
  type SubagentToolConfig, type DelegatorConfig
} from './tools';
export * from './tools/arxivTools';
export * from './tools/mcpSse';
// `MCP` at the package root is tools/mcp.ts, not tools/mcpSse.ts: it is a strict
// superset (same initialize/iterate/toOpenAITools/close API plus transport
// auto-detection between SSE and HTTP streaming, matching Python's MCP which
// accepts both SSE and streamable-HTTP URLs). mcpSse.MCP is SSE-only.
export { MCP, type MCPOptions, type TransportType as MCPToolTransportType } from './tools/mcp';

// AI SDK Tools Registry
export { tools, registerBuiltinTools } from './tools/tools';
// The factory registry keeps its own names: it builds instances from metadata,
// which is a different job from looking a tool up by name.
export {
  getToolsRegistry, createToolsRegistry, resetToolsRegistry, ToolsRegistry,
  registerToolFactory, createToolInstance, tryCreateToolInstance, validateToolInstall,
  ToolNotRegisteredError, ToolConstructionError
} from './tools/registry';
export type {
  ToolExecutionContext, ToolLimits, RedactionHooks, ToolLogger,
  ToolCapabilities, InstallHints, ToolMetadata, ToolExecutionResult,
  PraisonTool, ToolParameterSchema, ToolParameterProperty,
  ToolMiddleware, ToolHooks, ToolFactory, RegisteredTool, ToolInstallStatus
} from './tools/registry';
export { MissingDependencyError, MissingEnvVarError, BudgetExceededError } from './tools/registry';
export {
  createLoggingMiddleware, createTimeoutMiddleware, createRedactionMiddleware,
  createRateLimitMiddleware, createRetryMiddleware, createTracingMiddleware,
  createValidationMiddleware, composeMiddleware
} from './tools/registry';

// Built-in tool factories
export {
  codeExecution, tavilySearch, tavilyExtract, tavilyCrawl,
  exaSearch, perplexitySearch, parallelSearch,
  firecrawlScrape, firecrawlCrawl,
  crwScrape, crwCrawl,
  superagentGuard, superagentRedact, superagentVerify,
  valyuWebSearch, valyuFinanceSearch, valyuPaperSearch, valyuBioSearch,
  valyuPatentSearch, valyuSecSearch, valyuEconomicsSearch, valyuCompanyResearch,
  bedrockCodeInterpreter, bedrockBrowserNavigate, bedrockBrowserClick, bedrockBrowserFill,
  airweaveSearch, codeMode,
  registerCustomTool, createCustomTool, registerNpmTool, registerLocalTool
} from './tools/builtins';

// ============================================================================
// SESSION & MEMORY
// ============================================================================
export * from './session';
// `Session` at the package root is the Python-parity class in session/session.ts
// (the signature checker's surface.yaml declares it as the ctor for Session.__init__).
// The lighter conversation-only Session in session/index.ts stays reachable via
// the praisonai/session subpath; session/session.ts is also exported above as
// `EnhancedSession` for backward compatibility.
export { Session } from './session/session';

// ============================================================================
// KNOWLEDGE & RAG
// ============================================================================
export * from './knowledge';
// INTERIM: Python `Knowledge` (praisonaiagents/knowledge/knowledge.py) is a vector
// knowledge base with add/search. The closest real TS implementation today is
// `KnowledgeBase` in knowledge/rag.ts (add/addBatch/search/list/clear). Export it
// under the Python name until a dedicated Knowledge class lands; the knowledge/index.ts
// `Knowledge` record interface remains available as `KnowledgeRecord` below.
export { KnowledgeBase, createKnowledgeBase, type KnowledgeBaseConfig, type Document as KnowledgeDocument, type SearchResult as KnowledgeSearchResult } from './knowledge/rag';
// Python `Knowledge` (praisonaiagents/knowledge/knowledge.py): the store class, not the record interface.
export { Knowledge } from './knowledge/knowledge';
export type { KnowledgeStoreConfig, KnowledgeStoreOptions, KnowledgeSearchCallOptions, KnowledgeIndexOptions } from './knowledge/knowledge';
export type { Knowledge as KnowledgeRecord } from './knowledge';

// RAG Module (Python parity with praisonaiagents/rag)
export {
  RAG, createRAG, type RAGOptions, type RAGQueryOptions, type RAGModel, type RetrievedText,
  RetrievalStrategy, type RetrievalStrategyType,
  type Citation as RAGCitation, createCitation, formatCitation,
  type ContextPack, type ContextPack as RAGContextPack, createContextPack, hasCitations, formatContextPackForPrompt,
  type RAGResult, createRAGResult, formatAnswerWithCitations,
  type RAGConfig, DEFAULT_RAG_TEMPLATE, createRAGConfig,
  RetrievalPolicy, type RetrievalPolicyType,
  CitationsMode, type CitationsModeType,
  type RetrievalConfig, createRetrievalConfig, createSimpleRetrievalConfig, createSmartRetrievalConfig,
} from './rag';

// ============================================================================
// CONTEXT MANAGEMENT
// ============================================================================
export * from './context';

// ============================================================================
// MCP (Model Context Protocol) - Client and Server Classes
// ============================================================================
export {
  MCPClient, createMCPClient, getMCPTools, finishMCPAuth, type MCPOAuthOptions,
  MCPServer, createMCPServer, serveAgents, type ServeAgentsOptions, type MCPToolContext,
  type MCPSession as MCPSessionManager, createMCPSession,
  MCPSecurity, createMCPSecurity, createApiKeyPolicy, createRateLimitPolicy,
  type MCPClientConfig, type MCPSession, type MCPTransportType,
  type MCPServerConfig, type MCPServerTool,
  type SecurityPolicy, type SecurityResult
} from './mcp';

// ============================================================================
// LLM PROVIDERS
// ============================================================================
export * from './llm';
export * from './process';

// ============================================================================
// WORKFLOWS (additional exports)
// ============================================================================

// Export guardrails
export * from './guardrails';

// Export handoff (Python parity)
export {
  Handoff, handoff, handoffFilters,
  RECOMMENDED_PROMPT_PREFIX, promptWithHandoffInstructions,
  // snake_case aliases (Python parity: praisonaiagents.agent.handoff)
  handoffFilters as handoff_filters,
  promptWithHandoffInstructions as prompt_with_handoff_instructions,
  HandoffError, HandoffCycleError, HandoffDepthError, HandoffTimeoutError,
  ContextPolicy,
  type HandoffConfig, type HandoffContext, type HandoffResult,
  type HandoffInputData, type ContextPolicyType,
  HandoffToolPolicyMode, DEFAULT_HANDOFF_TOOL_POLICY, resolveHandoffToolPolicy, handoffToolName, listAgentTools,
  parallelHandoffs, parallelHandoffs as parallel_handoffs,
  type HandoffToolPolicy, type ResolvedHandoffToolPolicy, type HandoffAgentLike,
  type ParallelHandoffTarget, type ParallelHandoffsOptions, type ParallelHandoffResult,
} from './agent/handoff';

// Export router agent
export { RouterAgent, createRouter, routeConditions, type RouterConfig, type RouteConfig, type RouteContext, type ModelRouterAgentConfig, type ModelUsageReport } from './agent/router';

// Export context agent
export { ContextAgent, createContextAgent, createContextAgent as create_context_agent, type ContextAgentConfig, type ContextMessage } from './agent/context';


// Export evaluation framework
export {
  accuracyEval, performanceEval, reliabilityEval, EvalSuite,
  Evaluator, createEvaluator, createDefaultEvaluator,
  EvalResults, createEvalResults,
  relevanceCriterion, lengthCriterion, containsKeywordsCriterion, noHarmfulContentCriterion,
  // LLM-as-Judge
  Judge, AccuracyJudge, CriteriaJudge, RecipeJudge,
  addJudge, getJudge, listJudges, removeJudge,
  addOptimizationRule, getOptimizationRule, listOptimizationRules, removeOptimizationRule,
  parseJudgeResponse,
  type EvalResult, type PerformanceResult, type AccuracyEvalConfig,
  type PerformanceEvalConfig, type ReliabilityEvalConfig, type EvalCriteria, type EvaluatorConfig,
  type TestResult, type AggregatedResults,
  type JudgeConfig, type JudgeCriteriaConfig, type JudgeResult, type JudgeRunOptions, type JudgeOptions,
} from './eval';

// Note: Observability exports are at the bottom of this file with the full 14+ integrations

// Export skills (Python parity with praisonaiagents/skills)
export {
  SkillManager, createSkillManager, parseSkillFile,
  // Python parity additions
  SkillLoader, createSkillLoader,
  type Skill, type SkillMetadata, type SkillDiscoveryOptions, type SkillsInput,
  type SkillProperties, createSkillProperties,
} from './skills';

// Export CLI
export { parseArgs, executeCommand, CLI_SPEC_VERSION } from './cli';

// Export Memory (explicit for convenience)
export { Memory, createMemory } from './memory/memory';
export type { MemoryEntry, MemoryConfig } from './memory/memory';

// Export FileMemory
export { FileMemory, createFileMemory, type FileMemoryConfig, type FileMemoryEntry } from './memory/file-memory';

// Export AutoMemory
export {
  AutoMemory, createAutoMemory, createLLMSummarizer,
  DEFAULT_POLICIES,
  type AutoMemoryConfig, type AutoMemoryPolicy, type AutoMemoryContext,
  type VectorStoreAdapter as AutoMemoryVectorStore, type KnowledgeBaseAdapter as AutoMemoryKnowledgeBase
} from './memory/auto-memory';

// Export MemoryHooks (pre/post hooks for memory operations)
export {
  MemoryHooks, createMemoryHooks, createLoggingHooks, createValidationHooks, createEncryptionHooks,
  type MemoryHooksConfig, type BeforeStoreHook, type AfterStoreHook,
  type BeforeRetrieveHook, type AfterRetrieveHook,
  type BeforeDeleteHook, type AfterDeleteHook,
  type BeforeSearchHook, type AfterSearchHook
} from './memory/hooks';

// Export RulesManager (agent rules and policies)
export {
  RulesManager, createRulesManager, createSafetyRules,
  type Rule, type RuleAction, type RulePriority, type RuleContext, type RuleResult,
  type RulesEvaluation, type RulesManagerConfig
} from './memory/rules-manager';

// Export DocsManager (document management)
export {
  DocsManager, createDocsManager,
  type Doc, type DocChunk, type DocSearchResult, type DocsManagerConfig
} from './memory/docs-manager';

// ============================================================================
// HOOKS - Complete hooks and callbacks system (Python + CrewAI/Agno parity)
// ============================================================================

// HooksManager - Hooks around runs, prompts, model calls and tools (18 events)
export {
  HooksManager, createHooksManager,
  createLoggingHooks as createLoggingOperationHooks,
  createValidationHooks as createValidationOperationHooks,
  type HookEvent, type HookHandler, type HookResult, type HookConfig, type HooksManagerConfig
} from './hooks';

// Callback Registry - Display and approval callbacks
export {
  registerDisplayCallback, unregisterDisplayCallback,
  registerApprovalCallback, clearApprovalCallback,
  executeSyncCallback, executeCallback, requestApproval,
  hasApprovalCallback, getRegisteredDisplayTypes, clearAllCallbacks,
  DisplayTypes,
  type DisplayCallbackFn, type DisplayCallbackData,
  type ApprovalRequest, type ApprovalDecision, type ApprovalCallbackFn, type DisplayType
} from './hooks';

// Workflow Hooks - Lifecycle hooks
export {
  WorkflowHooksExecutor, createWorkflowHooks,
  createLoggingWorkflowHooks, createTimingWorkflowHooks,
  type WorkflowHooksConfig, type WorkflowRef, type StepContext
} from './hooks';

// Export Telemetry (Agent-focused) - Python parity with praisonaiagents/telemetry

export {
  TelemetryCollector, AgentTelemetry,
  getTelemetry, enableTelemetry, disableTelemetry, cleanupTelemetry, createAgentTelemetry,
  PerformanceMonitor, createPerformanceMonitor,
  TelemetryIntegration, createTelemetryIntegration, createConsoleSink, createHTTPSink,
  // Python parity additions
  MinimalTelemetry, getMinimalTelemetry,
  enablePerformanceMode, disablePerformanceMode, cleanupTelemetryResources,
  // snake_case aliases (Python parity: praisonaiagents.telemetry)
  enableTelemetry as enable_telemetry,
  disableTelemetry as disable_telemetry,
  getTelemetry as get_telemetry,
  enablePerformanceMode as enable_performance_mode,
  disablePerformanceMode as disable_performance_mode,
  cleanupTelemetryResources as cleanup_telemetry_resources,
  type TelemetryEvent, type TelemetryConfig, type TelemetryMetrics, type AgentStats,
  type MetricEntry, type PerformanceStats, type PerformanceMonitorConfig,
  type TelemetryRecord, type TelemetrySink
} from './telemetry';

// Export AutoAgents
export { AutoAgents, createAutoAgents, type AgentConfig, type TaskConfig as AutoTaskConfig, type TeamStructure, type AutoAgentsConfig } from './auto';

// Export ImageAgent
export { ImageAgent, createImageAgent, type ImageAgentConfig, type ImageGenerationConfig, type ImageAnalysisConfig } from './agent/image';

// Export AudioAgent (AI SDK TTS/STT wrapper)
export { AudioAgent, createAudioAgent } from './agent/audio';
export type {
  AudioAgentConfig,
  AudioConfig,
  SpeakOptions as AudioSpeakOptions,
  TranscribeOptions as AudioTranscribeOptions,
  SpeakResult as AudioSpeakResult,
  TranscribeResult as AudioTranscribeResult,
  AudioProvider
} from './agent/audio';

// Export DeepResearchAgent
export {
  DeepResearchAgent, createDeepResearchAgent,
  Provider,
  type DeepResearchConfig, type ResearchResponse, type Citation, type ReasoningStep,
  type DeepResearchResponse, type ResearchOptions, type ResearchMCPServer, type CodeExecutionStep, type FileSearchCall, type MCPCall, type WebSearchCall,
} from './agent/research';

// Export QueryRewriterAgent
export { QueryRewriterAgent, createQueryRewriterAgent, RewriteStrategy, type QueryRewriterConfig, type RewriteResult, type RewriteOptions } from './agent/query-rewriter';

// Export PromptExpanderAgent
export { PromptExpanderAgent, createPromptExpanderAgent, type PromptExpanderConfig, type ExpandResult, type ExpandStrategy } from './agent/prompt-expander';


// Export LLMGuardrail
export { LLMGuardrail, createLLMGuardrail, type LLMGuardrailConfig, type LLMGuardrailResult } from './guardrails/llm-guardrail';

// Export Planning (simplified API) - Python parity with praisonaiagents/planning
export {
  // Core classes
  Plan, PlanStep, TodoList, TodoItem, PlanStorage,
  PlanningAgent, TaskAgent,
  // Python parity additions
  ApprovalCallback, createApprovalCallback, type ApprovalCallbackConfig,
  READ_ONLY_TOOLS, RESTRICTED_TOOLS, RESEARCH_TOOLS,
  createPlan, createTodoList, createPlanStorage, createPlanningAgent, createTaskAgent,
  type PlanConfig, type PlanStepConfig, type TodoItemConfig, type PlanStatus, type TodoStatus,
  type PlanningAgentConfig, type PlanResult
} from './planning';

// Export Cache
export { BaseCache, MemoryCache, FileCache, createMemoryCache, createFileCache, type CacheConfig, type CacheEntry } from './cache';

// Export Config Module (Python parity with praisonaiagents/config)
export {
  // Enums
  MemoryBackend, ChunkingStrategy, GuardrailAction, WebSearchProvider,
  OutputPreset, ExecutionPreset, ArrayMode,
  // Config interfaces (aliased to avoid conflicts with existing exports)
  type MemoryConfig as FeatureMemoryConfig,
  type LearnConfig, type KnowledgeConfig, type PlanningConfig,
  type MultiAgentPlanningConfig, type ReflectionConfig, type GuardrailConfig,
  type WebConfig, type OutputConfig, type ExecutionConfig, type TemplateConfig,
  type CachingConfig, type HooksConfig, type SkillsConfig, type SessionConfig,
  type DefaultsConfig, type PluginsConfig, type PraisonConfig,
  type MultiAgentExecutionConfig, type MultiAgentHooksConfig,
  type MultiAgentMemoryConfig, type MultiAgentOutputConfig,
  // Presets
  MEMORY_PRESETS, MEMORY_URL_SCHEMES, OUTPUT_PRESETS, EXECUTION_PRESETS,
  WEB_PRESETS, PLANNING_PRESETS, REFLECTION_PRESETS, GUARDRAIL_PRESETS,
  CONTEXT_PRESETS, AUTONOMY_PRESETS, CACHING_PRESETS,
  MULTI_AGENT_OUTPUT_PRESETS, MULTI_AGENT_EXECUTION_PRESETS, KNOWLEDGE_PRESETS,
  // Resolver functions
  resolve, resolve_memory, resolve_output, resolve_execution, resolve_web,
  resolve_planning, resolve_reflection, resolve_knowledge, resolve_context,
  resolve_autonomy, resolve_caching, resolve_hooks, resolve_skills,
  resolve_routing, resolve_guardrails,
  // Parse utilities
  detect_url_scheme, is_path_like, suggest_similar, clean_triple_backticks,
  is_policy_string, parse_policy_string, validate_config, apply_config_defaults,
  get_config, get_config_path, get_default, get_defaults_config, get_plugins_config,
  // Errors
  ConfigValidationError,
  LearnScope, LearnMode, LearnBackend, RulesConfig, PreCompactionMemoryFlushConfig, ToolSearchConfig,
  type RulesConfigOptions, type PreCompactionMemoryFlushConfigOptions, type ToolSearchConfigOptions, type ToolSearchEnabled,
} from './config';

// Export Events
export { PubSub, EventEmitterPubSub, AgentEventBus, AgentEvents, createEventBus, createPubSub, type Event, type EventHandler } from './events';

// Export YAML Workflow Parser
export { parseYAMLWorkflow, createWorkflowFromYAML, loadWorkflowFromFile, validateWorkflowDefinition, type YAMLWorkflowDefinition, type YAMLStepDefinition, type ParsedWorkflow } from './workflows/yaml-parser';

// Export SQLite Adapter
export { SQLiteAdapter, createSQLiteAdapter, type SQLiteConfig } from './db/sqlite';

// Export Redis Adapter
export {
  UpstashRedisAdapter, MemoryRedisAdapter,
  createUpstashRedis, createMemoryRedis,
  type RedisConfig, type RedisAdapter
} from './db/redis';

// Export PostgreSQL Adapter
export {
  NeonPostgresAdapter, MemoryPostgresAdapter, PostgresSessionStorage,
  createNeonPostgres, createMemoryPostgres, createPostgresSessionStorage,
  type PostgresConfig, type PostgresAdapter
} from './db/postgres';

// Export Integrations - Vector Stores
export {
  BaseVectorStore, MemoryVectorStore, createMemoryVectorStore,
  PineconeVectorStore, createPineconeStore,
  WeaviateVectorStore, createWeaviateStore,
  QdrantVectorStore, createQdrantStore,
  ChromaVectorStore, createChromaStore,
  type VectorDocument, type QueryResult as VectorQueryResult, type IndexStats
} from './integrations/vector';

// Export Integrations - Observability
export {
  BaseObservabilityProvider, ConsoleObservabilityProvider, MemoryObservabilityProvider,
  LangfuseObservabilityProvider,
  createConsoleObservability, createMemoryObservability, createLangfuseObservability,
  type Span, type TraceContext as ObservabilityTraceContext, type LogEntry, type Metric
} from './integrations/observability';

// Export Integrations - Voice
export {
  BaseVoiceProvider, OpenAIVoiceProvider, ElevenLabsVoiceProvider,
  createOpenAIVoice, createElevenLabsVoice,
  type VoiceConfig, type SpeakOptions, type ListenOptions, type Speaker
} from './integrations/voice';

// Export Reranker
export {
  BaseReranker, CohereReranker, CrossEncoderReranker, LLMReranker,
  createCohereReranker, createCrossEncoderReranker, createLLMReranker, createReranker,
  type RerankResult, type RerankConfig
} from './knowledge/reranker';

// Export Graph RAG
export {
  GraphStore, GraphRAG, createGraphRAG,
  type GraphNode, type GraphEdge, type GraphQueryResult, type GraphRAGConfig, type GraphRAGOptions, type GraphData
} from './knowledge/graph-rag';

// Export providers with explicit names to avoid conflicts
export {
  // Provider factory and utilities
  createProvider,
  getDefaultProvider,
  parseModelString,
  isProviderAvailable,
  getAvailableProviders,
  // Provider classes
  OpenAIProvider,
  AnthropicProvider,
  GoogleProvider,
  BaseProvider,
  // Provider registry (extensibility API)
  ProviderRegistry,
  registerProvider,
  unregisterProvider,
  hasProvider,
  listProviders,
  getDefaultRegistry,
  createProviderRegistry,
  registerBuiltinProviders,
  // Types
  type LLMProvider,
  type ProviderConfig,
  type ProviderFactory,
  type ProviderConstructor,
  type ProviderLoader,
  type RegisterOptions,
  type IProviderRegistry,
  type ProviderInput,
  type CreateProviderOptions,
  type GenerateTextOptions,
  type GenerateTextResult,
  type StreamTextOptions,
  type StreamChunk,
  type GenerateObjectOptions,
  type GenerateObjectResult,
  type TokenUsage,
  type Message as ProviderMessage,
  type ToolCall,
  type ToolDefinition as ProviderToolDefinition,
} from './llm/providers';

// Export Observability (14+ integrations)
export {
  // Types
  type SpanKind,
  type SpanStatus,
  type SpanData,
  type SpanEvent,
  type TraceData,
  type TraceContext,
  type SpanContext,
  type ObservabilityAdapter,
  type AttributionContext,
  type ProviderMetadata,
  type ObservabilityToolConfig,
  type ObservabilityToolName,
  type ObservabilityToolInfo,
  // Constants
  OBSERVABILITY_TOOLS,
  getObservabilityToolInfo,
  listObservabilityTools,
  hasObservabilityToolEnvVar,
  // Adapters
  NoopObservabilityAdapter,
  noopAdapter,
  MemoryObservabilityAdapter,
  createMemoryAdapter,
  ConsoleObservabilityAdapter,
  createConsoleAdapter,
  createObservabilityAdapter,
  clearAdapterCache,
  // Global adapter management
  setObservabilityAdapter,
  getObservabilityAdapter,
  resetObservabilityAdapter,
  type TraceOptions,
  trace,
} from './observability';

// Export AI SDK Provider Types (60+ providers)
export {
  AISDK_PROVIDERS,
  PROVIDER_ALIASES,
  COMMUNITY_PROVIDERS,
  ADAPTERS,
  type ProviderInfo,
  type ProviderModalities,
  type CommunityProvider,
  type AdapterInfo,
} from './llm/providers/ai-sdk/types';

// Export CLI Features
export {
  // Slash Commands
  SlashCommandHandler, createSlashCommandHandler, registerCommand, parseSlashCommand,
  executeSlashCommand, isSlashCommand,
  type SlashCommand, type SlashCommandContext, type SlashCommandResult,
  // Cost Tracker
  CostTracker, createCostTracker, estimateTokens, formatCost, MODEL_PRICING,
  type ModelPricing, type TokenUsage as CostTokenUsage, type RequestStats, type SessionStats,
  // Interactive TUI
  InteractiveTUI, createInteractiveTUI, StatusDisplay, createStatusDisplay,
  HistoryManager, createHistoryManager,
  type TUIConfig, type TUIState,
  // Repo Map
  RepoMap, createRepoMap, getRepoTree, DEFAULT_IGNORE_PATTERNS,
  type RepoMapConfig, type FileInfo, type SymbolInfo, type RepoMapResult,
  // Git Integration
  GitManager, createGitManager, DiffViewer, createDiffViewer,
  type GitConfig, type GitStatus, type GitCommit, type GitDiff, type GitDiffFile,
  // Sandbox Executor
  SandboxExecutor, createSandboxExecutor, sandboxExec, CommandValidator,
  DEFAULT_BLOCKED_COMMANDS, DEFAULT_BLOCKED_PATHS,
  type SandboxMode, type SandboxConfig, type ExecutionResult,
  // Autonomy Mode
  AutonomyManager, createAutonomyManager, cliApprovalPrompt, MODE_POLICIES,
  type AutonomyMode, type ActionType, type ApprovalPolicy, type AutonomyConfig,
  type ActionRequest, type ActionDecision,
  // Scheduler
  Scheduler, createScheduler, cronExpressions,
  type ScheduleConfig, type ScheduledTask, type SchedulerStats,
  // Background Jobs
  JobQueue, createJobQueue, MemoryJobStorage, FileJobStorage, createFileJobStorage,
  type Job, type JobStatus, type JobPriority, type JobQueueConfig,
  type JobStorageAdapter, type JobHandler, type JobContext,
  // Checkpoints
  CheckpointManager, createCheckpointManager, MemoryCheckpointStorage,
  FileCheckpointStorage, createFileCheckpointStorage,
  type CheckpointData, type CheckpointConfig, type CheckpointStorage,
  // Flow Display
  FlowDisplay, createFlowDisplay, renderWorkflow,
  type FlowNode, type FlowGraph, type FlowDisplayConfig,
  // External Agents
  BaseExternalAgent, ClaudeCodeAgent, GeminiCliAgent, CodexCliAgent, AiderAgent,
  GenericExternalAgent, getExternalAgentRegistry, createExternalAgent, externalAgentAsTool,
  type ExternalAgentConfig, type ExternalAgentResult,
  // N8N Integration
  N8NIntegration, createN8NIntegration, triggerN8NWebhook,
  type N8NConfig, type N8NWebhookPayload, type N8NWorkflow, type N8NWorkflowNode,
  // Fast Context (Python parity with praisonaiagents/context/fast)
  FastContext, createFastContext, getQuickContext,
  type FastContextConfig, type ContextSource, type FastContextResult,
  // Python parity additions
  type LineRange, createLineRange, getLineCount, rangesOverlap, mergeRanges,
  type FileMatch, createFileMatch, addLineRangeToFileMatch, getTotalLines
} from './cli/features';

// ============================================================================
// AI SDK WRAPPER MODULE - Core execution primitives
// ============================================================================
export {
  // Text generation (renamed to avoid conflicts with provider exports)
  generateText as aiGenerateText,
  streamText as aiStreamText,
  type GenerateTextOptions as AIGenerateTextOptions,
  type GenerateTextResult as AIGenerateTextResult,
  type StreamTextOptions as AIStreamTextOptions,
  type StreamTextResult as AIStreamTextResult,
  type TextStreamPart,
  // Object generation
  generateObject as aiGenerateObject,
  streamObject as aiStreamObject,
  type GenerateObjectOptions as AIGenerateObjectOptions,
  type GenerateObjectResult as AIGenerateObjectResult,
  type StreamObjectOptions as AIStreamObjectOptions,
  type StreamObjectResult as AIStreamObjectResult,
  // Image generation
  generateImage as aiGenerateImage,
  type GenerateImageOptions as AIGenerateImageOptions,
  type GenerateImageResult as AIGenerateImageResult,
  // Embeddings (renamed to avoid conflicts)
  embed as aiEmbed,
  embedMany as aiEmbedMany,
  type EmbedOptions as AIEmbedOptions,
  type EmbedResult as AIEmbedResult,
  type EmbedManyResult as AIEmbedManyResult,
  // Tools
  defineTool,
  createToolSet,
  functionToTool,
  type ToolDefinition as AIToolDefinition,
  type ToolExecuteFunction,
  type ToolInput,
  type ToolOutput,
  // Models
  createModel,
  getModel,
  parseModel,
  MODEL_ALIASES,
  listModelAliases,
  hasModelAlias,
  resolveModelAlias,
  type ModelConfig,
  type ModelId,
  // Middleware (renamed to avoid conflicts)
  createCachingMiddleware,
  createLoggingMiddleware as createAILoggingMiddleware,
  wrapModel,
  applyMiddleware,
  clearCache as clearAICache,
  getCacheStats as getAICacheStats,
  type Middleware as AIMiddleware,
  type MiddlewareConfig as AIMiddlewareConfig,
  type MiddlewareRequest,
  type MiddlewareResponse,
  // Multimodal
  createImagePart,
  createFilePart,
  createPdfPart,
  createTextPart,
  createMultimodalMessage,
  toMessageContent,
  base64ToUint8Array,
  uint8ArrayToBase64,
  isUrl,
  isDataUrl,
  type InputPart,
  type ImagePart as AIImagePart,
  type FilePart as AIFilePart,
  type PdfPart,
  type TextPart as AITextPart,
  // MCP
  createMCP,
  getMCPClient,
  closeMCPClient,
  closeAllMCPClients,
  mcpToolsToAITools,
  type MCPConfig,
  type MCPClient as MCPClientType,
  type MCPTool,
  type MCPResource,
  type MCPPrompt,
  // Server adapters
  createHttpHandler,
  createExpressHandler,
  createHonoHandler,
  createFastifyHandler,
  createNestHandler,
  type ServerHandler,
  type ServerHandlerConfig,
  // Next.js
  createRouteHandler,
  createPagesHandler,
  type RouteHandlerConfig,
  type RouteAgentSource,
  type UseChatConfig,
  // Agent loop
  createAgentLoop,
  AgentLoop,
  stopAfterSteps,
  stopWhenNoToolCalls,
  stopWhen,
  type AgentLoopConfig,
  type AgentStep as AIAgentStep,
  type AgentLoopResult,
  type StopCondition,
  // UI Message (AI SDK v6 parity)
  convertToModelMessages,
  convertToUIMessages,
  validateUIMessages,
  safeValidateUIMessages,
  createTextMessage,
  createSystemMessage,
  hasPendingApprovals,
  getToolsNeedingApproval,
  createApprovalResponse,
  toUIMessageStreamResponse,
  type UIMessageStreamSource,
  pipeUIMessageStreamToResponse,
  type UIMessage,
  type UIMessagePart,
  type TextUIPart,
  type ReasoningUIPart,
  type ToolUIPart,
  type FileUIPart,
  type DataUIPart,
  type ModelMessage as AIModelMessage,
  type UIMessageStreamOptions,
  type TaskDataPart,
  type StepDataPart,
  ResumableStreams,
  type ResumableStreamsOptions,
  type ResumableStreamStartOptions,
  // Tool Approval (AI SDK v6 parity)
  ApprovalManager,
  getApprovalManager,
  setApprovalManager,
  withApproval,
  ToolApprovalDeniedError,
  ToolApprovalTimeoutError,
  DANGEROUS_PATTERNS,
  isDangerous,
  createDangerousPatternChecker,
  type ToolApprovalConfig,
  type ToolApprovalRequest,
  type ToolApprovalResponse,
  type ApprovalState,
  type ApprovalHandler,
  // Speech & Transcription
  generateSpeech,
  transcribe,
  SPEECH_MODELS,
  TRANSCRIPTION_MODELS,
  type GenerateSpeechOptions,
  type GenerateSpeechResult,
  type TranscribeOptions,
  type TranscribeResult,
  type TranscriptionSegment,
  // DevTools
  enableDevTools,
  disableDevTools,
  isDevToolsEnabled,
  getDevToolsState,
  getDevToolsUrl,
  createDevToolsMiddleware,
  autoEnableDevTools,
  type DevToolsConfig,
  type DevToolsState,
  // Telemetry (AI SDK v6 parity)
  configureTelemetry,
  getTelemetrySettings,
  enableAITelemetry,
  disableAITelemetry,
  isTelemetryEnabled,
  initOpenTelemetry,
  getTracer,
  createAISpan,
  withSpan,
  createTelemetryMiddleware,
  recordEvent,
  getEvents,
  clearEvents,
  createTelemetrySettings,
  type TelemetrySettings as AITelemetrySettings,
  type Tracer as AITracer,
  type Span as AISpan,
  type SpanOptions as AISpanOptions,
  type SpanKind as AISpanKind,
  type SpanStatus as AISpanStatus,
  type TelemetryEvent as AITelemetryEvent,
  // OAuth for MCP
  type OAuthClientProvider,
} from './ai';

// ============================================================================
// INTEGRATIONS - Slack, Postgres, Computer Use
// ============================================================================
export {
  // Slack
  createSlackBot,
  SlackBot,
  verifySlackSignature,
  parseSlackMessage,
  type SlackConfig,
  type SlackMessage,
  type SlackResponse,
  type SlackEventHandler,
} from './integrations/slack';

export {
  // Natural Language Postgres
  createNLPostgres,
  NLPostgresClient,
  createPostgresTool,
  type PostgresConfig as NLPostgresConfig,
  type TableSchema,
  type ColumnSchema,
  type QueryResult,
  type NLQueryResult,
} from './integrations/postgres';

export {
  // Computer Use
  createComputerUse,
  ComputerUseClient,
  createComputerUseAgent,
  createCLIApprovalPrompt,
  type ComputerUseConfig,
  type ComputerUseCapabilities,
  type ComputerUseTools,
  type ComputerAction,
  type ScreenshotResult,
} from './integrations/computer-use';

// Export Plugin Module (Python parity with praisonaiagents/plugins)
export {
  // Enums
  PluginHook, PluginType,
  // Interfaces
  type PluginMetadata, type PluginInfo, type PluginProtocol,
  type ToolPluginProtocol, type HookPluginProtocol,
  type AgentPluginProtocol, type LLMPluginProtocol,
  // Classes
  Plugin, FunctionPlugin, PluginManager, PluginParseError,
  // Functions
  getPluginManager, getDefaultPluginDirs, ensurePluginDir,
  discoverPlugins, loadPlugin, discoverAndLoadPlugins, getPluginTemplate,
  parsePluginHeader, parsePluginHeaderFromFile,
  // snake_case aliases (Python parity: praisonaiagents.plugins)
  getPluginManager as get_plugin_manager,
  getDefaultPluginDirs as get_default_plugin_dirs,
  ensurePluginDir as ensure_plugin_dir,
  getPluginTemplate as get_plugin_template,
  loadPlugin as load_plugin,
  parsePluginHeader as parse_plugin_header,
  parsePluginHeaderFromFile as parse_plugin_header_from_file,
  discoverPlugins as discover_plugins,
  discoverAndLoadPlugins as discover_and_load_plugins,
  enable as enablePlugins, disable as disablePlugins,
  listPlugins, isEnabled as isPluginEnabled,
} from './plugins';

// Export Display Module (Python parity with praisonaiagents/display)
export {
  // Types
  type DisplayCallback, type AsyncDisplayCallback, type DisplayContext,
  type FlowDisplayConfig as DisplayFlowConfig,
  // Functions
  // NB: the unaliased registerDisplayCallback name belongs to the per-type
  // callback registry (callbacks module, above); the display one stays registerDisplay.
  registerDisplayCallback as registerDisplay,
  syncDisplayCallbacks, asyncDisplayCallbacks,
  clearDisplayCallbacks, displayError, displayGenerating, displayInstruction,
  displayInteraction, displaySelfReflection, displayToolCall,
  errorLogs, logError, clearErrorLogs,
  // snake_case aliases (Python parity: praisonaiagents.display / main)
  registerDisplayCallback as register_display_callback,
  syncDisplayCallbacks as sync_display_callbacks,
  asyncDisplayCallbacks as async_display_callbacks,
  displayError as display_error,
  displayGenerating as display_generating,
  displayInstruction as display_instruction,
  displayInteraction as display_interaction,
  displaySelfReflection as display_self_reflection,
  displayToolCall as display_tool_call,
  errorLogs as error_logs,
  // Classes
  FlowDisplay as DisplayFlow,
} from './display';

// Export Embeddings Module (Python parity with praisonaiagents/knowledge)
export {
  // Types
  type EmbeddingResult, type BatchEmbeddingResult, type EmbeddingConfig,
  // Functions
  embed, embedMany, embedding, embeddings, aembed, aembedding, aembeddings,
  getDimensions, setEmbeddingConfig,
  getDimensions as get_dimensions,
  cosineSimilarity, euclideanDistance, normalizeEmbedding,
} from './embeddings';

// System One / Jev decision models (Ollama /v1/systemone, TypeSafe)
export {
  KNOWN_DECISION_MODELS,
  asystemOne,
  asystem_one,
  choiceQuestion,
  getChoice,
  getNoul,
  getScore,
  isDecisionModel,
  noulQuestion,
  resolveSystemOneBaseUrl,
  scoreQuestion,
  systemOne,
  DecisionTriageRouter,
  defaultTicketTriageQuestions,
  triageDecision,
  triage_decision,
  triagedStart,
} from './decisions';
export type { QuestionSpec, SystemOneAnswer, SystemOneOptions, SystemOneResult } from './decisions';
export type {
  DecisionRoutePlan,
  RouteTarget,
  TriageDecisionOptions,
  AgentLike as DecisionAgentLike,
} from './decisions';

// Export Trace Module (Python parity with praisonaiagents/trace)
export {
  // Enums
  ContextEventType, EventType, MessageType,
  // Types
  type ContextEvent, type TraceSinkProtocol, type ContextTraceSinkProtocol,
  type TraceContext as TraceCtx,
  // Classes
  TraceSink, ContextTraceSink, ContextListSink, ContextNoOpSink,
  ContextTraceEmitter,
  // Functions
  createContextEvent, traceContext, trackWorkflow,
  traceContext as trace_context, trackWorkflow as track_workflow,
} from './trace';

// Export Conditions Module (Python parity with praisonaiagents/conditions)
export {
  // Types
  type ConditionProtocol, type RoutingConditionProtocol,
  // Classes
  DictCondition, ExpressionCondition, FunctionCondition,
  // Functions
  evaluateCondition, createCondition, andConditions, orConditions, notCondition,
  evaluateCondition as evaluate_condition,
} from './conditions';

// Export Gateway/Bot Module (Python parity with praisonaiagents/gateway)
export {
  // Bot types
  type BotConfig, type BotUser, type BotChannel, type BotMessage, type BotProtocol,
  // Gateway types
  type GatewayConfig, type GatewayEvent, type GatewayMessage,
  type GatewayProtocol, type GatewayClientProtocol, type GatewaySessionProtocol,
  // Other types
  type ProviderStatus, type FailoverConfig, type AuthProfile,
  type ResourceLimits, type SandboxResult, type SandboxProtocol,
  type ReflectionOutput, type AutoRagConfig,
  // Enums
  SandboxStatus, AutonomyLevel, RagRetrievalPolicy,
  // Classes
  FailoverManager,
  GatewayEventType,
  // Session-projection reducer (Issue #5324)
  SessionProjection,
  type RunView, type ProjectionEntry,
  type SessionProjectionState, type SessionSnapshot,
} from './gateway';

// Export Task Module (Python parity with praisonaiagents/task)
export {
  type TaskConfig as AgentTaskConfig, type TaskOutput, type Task as AgentTask,
  BaseTask, createTaskOutput,
} from './task';

// Export Protocols Module (Python parity with remaining P3 gaps)
export {
  // A2A Protocol
  A2ATaskState, A2ARole,
  type A2ATextPart, type A2AFilePart, type A2ADataPart, type A2APart,
  type A2AMessage, type A2ATaskStatus, type A2ATask, type A2AArtifact,
  type A2AAgentSkill, type A2AAgentCapabilities, type A2AAgentCard,
  type A2ASendMessageRequest,
  A2A, type A2AOptions,
  // AGUI Protocol
  AGUI, type AGUIOptions,
  // AutoRagAgent
  RetrievalPolicy as AutoRetrievalPolicy,
  type AutoRagAgentConfig, type AutoRagChatOptions,
  DEFAULT_AUTO_KEYWORDS,
  AutoRagAgent,
  // Tools class
  type ToolDefinition,
  Tools,
  // Global singletons
  config, memory, obs, workflows,
  // Guardrail policies
  type GuardrailPolicy,
  resolveGuardrailPolicies,
  resolveGuardrailPolicies as resolve_guardrail_policies,
  GUARDRAIL_POLICY_PRESETS,
  // AgentManager alias type
  type AgentManager,
} from './protocols';

// ============================================================================
// SPECIALIZED AGENTS (Python parity: praisonaiagents.agent.{code,ocr,vision,video,realtime,embedding}_agent)
// ============================================================================
export {
  CodeAgent, createCodeAgent, createSubprocessExecutor,
  OCRAgent, createOCRAgent,
  VisionAgent, createVisionAgent,
  VideoAgent, createVideoAgent,
  RealtimeAgent, createRealtimeAgent,
  EmbeddingAgent, createEmbeddingAgent,
  type CodeConfig, type CodeAgentConfig, type CodeExecutionResult,
  type CodeExecutor, type CodeExecutorContext,
  type OCRConfig, type OCRAgentConfig, type OCRResult, type OCRPage,
  type OCRExtractor, type OCRExtractRequest,
  type VisionConfig, type VisionAgentConfig, type VisionResult,
  type VideoConfig, type VideoAgentConfig, type VideoResult, type GeneratedVideo, type GenerateVideoOptions,
  type RealtimeConfig, type RealtimeAgentConfig, type RealtimeEvent, type RealtimeEventType,
  type EmbeddingAgentConfig,
} from './agent';

// ============================================================================
// PER-MODULE EXPORT BLOCKS
// Each block below is owned by one parity workstream. Add that module's exports
// inside its marker only; do not reorder or merge blocks.
// ============================================================================

// ---- goal ----
export * from './goal';

// ---- errors ----
export {
  PraisonAIError, ToolExecutionError, LLMError, ValidationError, NetworkError, PraisonAIConfigError,
  isErrorContext, resolveErrorCategory, isAgentErrorKind, AGENT_ERROR_KINDS, LEGACY_ERROR_CATEGORY_MAP,
  FailoverDecision, IdleTimeoutBreaker,
} from './errors';
export type {
  ErrorContextProtocol, AgentErrorKind, LegacyErrorCategory, FailoverAction, FailoverDecisionOptions,
  PraisonAIErrorOptions, ToolExecutionErrorOptions, LLMErrorOptions, ValidationErrorOptions,
  NetworkErrorOptions, PraisonAIConfigErrorOptions,
} from './errors';
export {
  AgentRunOutcome, RunOutcome, TerminationReason, TERMINATION_TO_RUN_STATUS, AGENT_RUN_STATUSES,
  terminationToRunStatus, terminationToRunStatus as termination_to_run_status,
  validateDecisionString, validateDecisionString as validate_decision_string,
  classifyFinishReason, PROVIDER_BLOCK_REASONS, TERMINAL_REASON_PRECEDENCE,
  // Canonical terminal-outcome contract (praisonaiagents/run_outcome.py)
  RunTerminal, isSticky, isSticky as is_sticky, mergeRunTerminal, mergeRunTerminal as merge_run_terminal,
  collapse,
} from './agent/run-outcome';
export { RunSuspendedError } from './agent/run-suspended';
export type { ApprovalResolution, PendingApproval } from './agent/run-suspended';
export type {
  AgentRunStatus, AgentRunOutcomeInit, AgentRunOutcomeOptions, AgentRunOutcomeFailureOptions,
  TerminalReason, RunOutcomeInit,
  TerminalKind, TerminalSource, RunTerminalInit,
} from './agent/run-outcome';

// ---- managed ----
export {
  ManagedEvent, AgentMessageEvent, ToolUseEvent, CustomToolUseEvent, ToolConfirmationEvent,
  SessionIdleEvent, SessionRunningEvent, SessionErrorEvent, UsageEvent, isManagedBackend,
} from './managed';
export type {
  ManagedEventType, ManagedStopReason, ManagedEventInit, ManagedContentBlock, AgentMessageEventInit,
  ToolUseEventInit, CustomToolUseEventInit, ToolConfirmationEventInit, SessionIdleEventInit,
  SessionErrorEventInit, UsageEventInit, ManagedBackendProtocol, ManagedBackendKwargs,
} from './managed';

// ---- toolsets ----
export {
  ToolsetSpec, ToolsetRegistry, TOOLSET_TOOL_ID_MAP, toolsetToolId,
  getToolsetRegistry, getToolsetRegistry as get_toolset_registry,
  registerToolset, registerToolset as register_toolset,
  resolveToolset, resolveToolset as resolve_toolset,
  resolveToolsets, resolveToolsets as resolve_toolsets,
  resolveToolsetsForModel, resolveToolsetsForModel as resolve_toolsets_for_model,
  listToolsets, listToolsets as list_toolsets,
  getToolset, getToolset as get_toolset,
  unregisterToolset, unregisterToolset as unregister_toolset,
  hasToolset, hasToolset as has_toolset,
  resolveToolsetBuiltinIds,
} from './toolsets';
export type { ToolsetSpecConfig } from './toolsets';
export { loadTools } from './agent/features/toolsets';
export {
  HarnessProfile, DEFAULT_PROFILE, registerProfile, registerProfile as register_profile,
  resolveHarness, resolveHarness as resolve_harness, listHarnessProfiles, resetHarnessRegistry,
  ScriptedModel, ScriptExhausted, allowModelRequests, noModelRequests,
  modelRequestsAllowed, ModelRequestBlocked,
} from './model-harness';
export type {
  HarnessProfileConfig, HarnessResolverProtocol, HarnessRegistryEntry, ScriptedReply, ScriptedToolCall,
} from './model-harness';

// ---- runtime ----
export {
  RuntimeRegistry, RuntimeRegistryEntry, RuntimeRegistryError, PraisonAIRuntime, isAgentRuntime,
  getRuntimeRegistry, registerRuntime, registerRuntime as register_runtime,
  unregisterRuntime, listRuntimes, listRuntimes as list_runtimes,
  resolveRuntime, resolveRuntime as resolve_runtime, addRuntimeAlias, isRuntimeAvailable,
  RuntimeConfig, RuntimeResult, RuntimeDelta,
  RunJournal,
} from './runtime';
export type {
  RuntimeMode, TurnRuntimeProtocol, TurnContextBuilderProtocol,
  RuntimeDeltaType, RuntimeCapabilityMatrix, RunTurnOptions, AgentRuntimeProtocol, RuntimeRegistryEntryInit,
  RuntimeFactory, RuntimeRegistryProtocol,
  JournalEvent, JournalKind, RunMeta,
} from './runtime';
export { AdapterRegistry, BackendNotAvailableError as AdapterBackendNotAvailableError, AdapterCreationError, isBackendUnavailableError } from './utils/adapter-registry';
export type { AdapterKwargs, AdapterClass, AdapterFactory } from './utils/adapter-registry';
export {
  MemoryAdapterRegistry, getDefaultMemoryRegistry, resetDefaultMemoryRegistry,
  registerMemoryAdapter, registerMemoryAdapter as register_memory_adapter,
  registerMemoryFactory, registerMemoryFactory as register_memory_factory,
  getMemoryAdapter, getMemoryAdapter as get_memory_adapter,
  listMemoryAdapters, listMemoryAdapters as list_memory_adapters,
  addMemoryAdapter, addMemoryAdapter as add_memory_adapter,
  addMemoryFactory, addMemoryFactory as add_memory_factory,
  hasMemoryAdapter, hasMemoryAdapter as has_memory_adapter,
  MEMORY_PROVIDER_ALIASES, resolveMemoryAdapterName, getFirstAvailableMemoryAdapter,
  InMemoryAdapter, ChromaMemory, sanitizeChromaMetadata,
  createChromaMemoryAdapter, createMem0MemoryAdapter, createMongodbMemoryAdapter, createDakeraMemoryAdapter, createSqliteMemoryAdapter,
} from './memory/adapters';
export type { AgentMemoryConfig } from './memory/source';
export type { ManagedMemory, MaybePromise, MemoryRecord, MemoryProtocol, MemoryEmbedder, ChromaMemoryConfig } from './memory/adapters';

// ---- bots ----
// `RunStatus` collides with the session lifecycle type of the same name; the bots
// enum (praisonaiagents/bots/protocols.py) is re-exported under a qualified name.
export * from './bots';
export { RunStatus as BotRunStatus } from './bots/protocols';
// Disambiguate the star exports: the session lifecycle type keeps the bare name.
export type { RunStatus } from './session';

// ---- frameworks ----
export * from './frameworks';

// ---- cli-backend ----
export * from './cli-backend';

// ---- approval ----
export * from './approval';

// ---- escalation ----
export * from './escalation';

// ---- learn ----
// `LearnMode` is already exported from ./config (Python config/feature_configs.py);
// the learn package's own copy is re-exported under a qualified name.
export {
  LearnManager, resolveLearnConfig, BaseStore, LearnEntry, PersonaStore, InsightStore, ThreadStore,
  PatternStore, DecisionStore, FeedbackStore, ImprovementStore, SQLiteLearnBackend, RedisLearnBackend,
  MongoDBLearnBackend, getDataDir, getLearnDir, LearnError, LearnBackendNotAvailableError,
  toLearnEntryDict, LearnMode as LearnManagerMode,
} from './memory/learn';
export type {
  LearnManagerConfig, ResolvedLearnConfig, LearnExtractor, LearnStore, BaseStoreOptions,
  LearnEntryInit, LearnStorageBackend, LearnEntryData, LearnEntryConvertible, LearnEntryLike,
  LearnMessage, LearnProtocol, AsyncLearnProtocol, LearnManagerProtocol, ProcessConversationResult,
} from './memory/learn';

// ---- a2ui ----
export {
  A2UI, sendA2uiMessages, A2UI_MIME_TYPE, A2UINotInstalledError, createA2uiPart, isA2uiPart, parseA2uiResponse, getSchemaManager,
} from './ui/a2ui';
export type { A2UIToolResultProtocol, A2UISystemPromptOptions, A2UIAdapter } from './ui/a2ui';

// ---- knowledge protocols ----
export * from './knowledge/protocols';
export * from './knowledge/indexing';

// ---- context policy ----

// ---- version/logging/retry/heartbeat ----
export { VERSION, __version__, getVersion } from './version';
export {
  Logger, StructuredFormatter, PraisonLogger, getLogger, getLogger as get_logger,
  configureStructuredLogging, configureStructuredLogging as configure_structured_logging,
  normalizeLoggerName, ROOT_LOGGER_NAME,
} from './utils/logger';
export type { LogLevelName, LogRecord, LogFormatter, StructuredFormatterOptions, GetLoggerOptions } from './utils/logger';
export { RetryBackoffConfig, jitteredBackoff, interruptibleSleep } from './agent/retry-utils';
export type { RetryBackoffConfigOptions, JitteredBackoffOptions } from './agent/retry-utils';
export { Heartbeat, HeartbeatConfig, parseHeartbeatSchedule } from './agent/heartbeat';
export type { HeartbeatAgent, HeartbeatOnError, HeartbeatOptions } from './agent/heartbeat';

// ---- skills ----
export {
  SkillState, EnforcementLevel, discoverSkills, discoverSkill, loadSkill, getDefaultSkillDirs,
  validateSkill, validateMetadata, parseFrontmatter, findSkillMd, ParseError as SkillParseError,
  discoverSkills as discover_skills, loadSkill as load_skill, validateMetadata as validate_metadata, validateSkill as validate,
} from './skills';
export type { RemoteSkillSource } from './skills';

// ---- workflows patterns: exported by workflows stream ----
export {
  If, Parallel, Route, Include,
  when, if_, ifStep, include, routePattern, parallelPattern,
  MAX_NESTING_DEPTH, DEFAULT_MAX_PARALLEL_WORKERS, PARALLEL_ON_FAILURE_MODES,
  WorkflowStepError, NestingDepthError, evaluateWorkflowCondition, substituteWorkflowVariables,
  setRecipeResolver, getRecipeResolver, isControlFlowPattern,
} from './workflows';
export { YAMLWorkflowParser } from './workflows/yaml-parser';
export type {
  FlowStep, AgentLikeStep, IncludableWorkflow, RecipeResolver, ParallelOnFailure, ParallelBranchError,
} from './workflows';
// If, Parallel, Route, when (real classes land in src/workflows/patterns.ts)

// Compute providers: where an agent's tools run (Python parity: praisonai_sandbox.compute).
export {
  LocalCompute, DockerCompute, registerComputeProvider, listComputeProviders,
  resolveComputeProvider, ComputeError, ComputeToolPlace,
  type ComputeProvider, type ComputeConfig, type ComputeInstance, type ExecResult,
} from './compute';

// Where an agent, its tools or its code run: add a place of your own by name.
export { registerManagedRuntime, unregisterManagedRuntime, registerToolPlace, unregisterToolPlace } from './agent/features/placement';
export { registerSandboxRunner, unregisterSandboxRunner } from './agent/features/sandbox';

// Human sign-off on a task's output (Python parity: Task(human_input=True)).
export { reviewTaskOutput, type ReviewOutcome, type ReviewableTask, type ReviewApprovalManager } from './agent/task-review';

export * from './jobs';

export type { AgentModelInput, AgentModelSettings } from './agent/features/model-input';
export type { AgentKnowledgeInput, AgentKnowledgeStore } from './agent/features/knowledge-input';
export type { HandoffAgent } from './agent/handoff';
export type { MCPConnectionOptions } from './tools/mcpHttpStreaming';
export { ModelAnswerError } from './llm/answer-outcome';
