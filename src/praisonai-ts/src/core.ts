/**
 * `praisonai/core`: the parts most programs use, and nothing else.
 *
 * ```typescript
 * import { Agent, AgentTeam, Task, tool, handoff } from 'praisonai/core';
 * ```
 *
 * The names are the same objects that `praisonai` exports, so both entries can
 * be used in one program. This one starts faster and also loads in a browser or
 * on an edge runtime: `scripts/webview-gate.mjs` fails the build when something
 * here needs Node at import time. Everything else stays on `praisonai` or on its
 * own path, such as `praisonai/tools`.
 */

export { Agent } from './agent/simple';
export type { EndedRun } from './agent/run-outcome';
export type {
  AgentEvent,
  AgentOptions,
  AgentRunOptions,
  AgentStreamOptions,
  RunOptions,
  SimpleAgentConfig,
  StopReason,
} from './agent/simple';

export { AgentTeam } from './agent/team';
export type { AgentTeamConfig } from './agent/team';

export { Task, type TeamTask } from './agent/public-task';

export { tool, FunctionTool, type ToolConfig, type ToolContext } from './tools/decorator';
export { createTool, type ToolParameters } from './tools/base';
export type { Infer, Schema } from './tools/infer';

export { handoff, Handoff } from './agent/handoff';
export type { HandoffConfig } from './agent/handoff';

// What a run throws. `errors.ts` has more of them, and is larger.
export { PraisonAIError, LLMError } from './errors-base';
export type { AgentErrorKind } from './errors-base';
export { ModelAnswerError } from './llm/answer-outcome';
export { BudgetExceededError } from './tools/registry/types';
