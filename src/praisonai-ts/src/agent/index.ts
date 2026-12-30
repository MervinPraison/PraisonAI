/**
 * Agent Module - Core agent classes for PraisonAI
 * 
 * The primary exports are:
 * - Agent: Single agent with instructions, tools, and optional persistence
 * - Agents: Multi-agent orchestration (alias for PraisonAIAgents)
 * - Router: Simplified keyword/pattern-based routing
 * - Workflow: Step-based workflow execution (from workflows module)
 */

// Core exports - the main API surface
export { Agent } from './simple';
// From './team', not './simple'. Re-exporting them through ./simple put the
// whole team subsystem on the webview graph that takes `Agent` from there;
// see the note at the bottom of ./simple.
export { AgentTeam, PraisonAIAgents, Agents } from './team';
export type { AgentOptions, RunOptions, SimpleAgentConfig, AgentTeamConfig, PraisonAIAgentsConfig, AgentEvent, AgentStreamOptions, StopReason, AgentMessage } from './simple';
// Python-parity surfaces (see src/praisonai-ts/SIGNATURE_PARITY.md)
export type {
  AgentChatOptions, AgentChatCallOptions, AgentExecuteTask, AgentTaskLike,
  AgentRetryConfig, AgentMemoryStore, AgentGuardrailFunction, AgentGuardrailEntry,
  AgentGuardrailInput, AgentHooksInput, AgentWebConfig, AgentTeamProcess, AgentTeamStartOptions,
  AgentTeamStartDictOptions, AgentTeamStartOptionsInput,
} from './simple';
export { RunSuspendedError } from './run-suspended';
export type { ApprovalResolution, PendingApproval } from './run-suspended';
export type { AgentTeamRunOptions, AgentTeamStartResultOptions, AgentTeamStreamOptions } from './team';
export type { TeamUsageMetrics, TeamUsageReport, TeamUsageSummary } from './team-usage';
export type { TeamEvent, TeamEventSource, TeamResult, TeamTaskResult, TeamRunError } from './team-run';

// AudioAgent - Speech synthesis and transcription
export { AudioAgent, createAudioAgent } from './audio';
export type { AudioAgentConfig, AudioConfig, SpeakOptions, TranscribeOptions, SpeakResult, TranscribeResult, AudioProvider } from './audio';

// CodeAgent - Code generation, execution, review, refactoring (Python parity)
export { CodeAgent, createCodeAgent, createSubprocessExecutor } from './code';
export type {
  CodeConfig,
  CodeAgentConfig,
  CodeExecutionResult,
  CodeExecutor,
  CodeExecutorContext,
} from './code';

// OCRAgent - Optical Character Recognition (Python parity)
export { OCRAgent, createOCRAgent } from './ocr';
export type { OCRConfig, OCRAgentConfig, OCRResult, OCRPage, OCRExtractor, OCRExtractRequest } from './ocr';

// VisionAgent - Image analysis (Python parity)
export { VisionAgent, createVisionAgent } from './vision';
export type { VisionConfig, VisionAgentConfig, VisionResult } from './vision';

// VideoAgent - Video analysis (Python parity)
export { VideoAgent, createVideoAgent } from './video';
export type { VideoConfig, VideoAgentConfig, VideoResult, GeneratedVideo, GenerateVideoOptions } from './video';

// EmbeddingAgent - Text embeddings (Python parity)
export { EmbeddingAgent, createEmbeddingAgent } from './embedding';
export type { EmbeddingConfig, EmbeddingAgentConfig, EmbeddingResult, BatchEmbeddingResult } from './embedding';

// RealtimeAgent - Real-time voice (Python parity)
export { RealtimeAgent, createRealtimeAgent } from './realtime';
export type { RealtimeConfig, RealtimeAgentConfig, RealtimeEvent, RealtimeEventType } from './realtime';

// DeepResearchAgent - Research with citations (Python parity enhanced)
export { DeepResearchAgent, createDeepResearchAgent, Provider } from './research';
export type {
  DeepResearchConfig,
  DeepResearchResponse,
  ResearchOptions,
  ResearchMCPServer,
  ResearchResponse,
  Citation,
  ReasoningStep,
  CodeExecutionStep,
  FileSearchCall,
  MCPCall,
  WebSearchCall,
} from './research';

// Router exports
export { Router, RouterAgent, createRouter, routeConditions } from './router';
export type { RouterConfig, RouteConfig, RouteContext, SimpleRouterConfig, SimpleRouteConfig } from './router';

// Task support (for advanced use cases)
export { Task } from './types';
export type { TaskConfig, AgentConfig as TaskAgentConfig, TaskOutput, TaskCallback, TaskGuardrail, TaskOnError } from './types';
export { TASK_STATUS } from './types';

// Legacy compatibility - setTaskMode is deprecated but kept for backward compat
let useTaskMode = false;

/**
 * @deprecated Task mode is no longer needed. Use Agent with role/goal/backstory instead.
 */
export function setTaskMode(enabled: boolean) {
  if (enabled) {
    console.warn(
      'setTaskMode() is deprecated. Use Agent({ role, goal, backstory }) instead of task mode.'
    );
  }
  useTaskMode = enabled;
}
