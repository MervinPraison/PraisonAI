/**
 * Protocols Module for PraisonAI TypeScript SDK
 * 
 * Python parity with praisonaiagents protocols
 * 
 * Provides:
 * - A2A (Agent-to-Agent) server and protocol types
 * - AGUI (AG-UI) server
 * - AutoRagAgent: looks something up only when the message asks for it
 * - Tools class
 * - Global singletons (config, memory, obs, workflows)
 * - Guardrail policy resolver
 */
import type { Agent, AgentChatOptions } from '../agent/simple';
import type { RAG } from '../rag/pipeline';
import { notYetHonoured } from '../utils/parity-notice';

// ============================================================================
// A2A Protocol Types (Agent-to-Agent)
// ============================================================================

/**
 * A2A Task state.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export enum A2ATaskState {
  PENDING = 'pending',
  RUNNING = 'running',
  COMPLETED = 'completed',
  FAILED = 'failed',
  CANCELED = 'canceled',
  /** The states of A2A 0.3; `PENDING` and `RUNNING` are never sent. A2A 1.0 writes `TASK_STATE_COMPLETED`. */
  SUBMITTED = 'submitted',
  WORKING = 'working',
  INPUT_REQUIRED = 'input-required',
  AUTH_REQUIRED = 'auth-required',
  REJECTED = 'rejected',
}

/**
 * A2A Role.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export enum A2ARole {
  USER = 'user',
  AGENT = 'agent',
}

/**
 * A2A Text part.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2ATextPart {
  type: 'text';
  text: string;
}

/**
 * A2A File part.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2AFilePart {
  type: 'file';
  file: {
    name: string;
    mimeType: string;
    bytes?: string;
    uri?: string;
  };
}

/**
 * A2A Data part.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2ADataPart {
  type: 'data';
  data: Record<string, any>;
}

export type A2APart = A2ATextPart | A2AFilePart | A2ADataPart;

/**
 * A2A Message.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2AMessage {
  role: A2ARole;
  parts: A2APart[];
  metadata?: Record<string, any>;
}

/**
 * A2A Task status.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2ATaskStatus {
  state: A2ATaskState;
  message?: A2AMessage;
  timestamp?: string;
}

/**
 * A2A Task.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2ATask {
  id: string;
  sessionId?: string;
  status: A2ATaskStatus;
  artifacts?: A2AArtifact[];
  history?: A2AMessage[];
  metadata?: Record<string, any>;
}

/**
 * A2A Artifact.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2AArtifact {
  name: string;
  description?: string;
  parts: A2APart[];
  index?: number;
  append?: boolean;
  lastChunk?: boolean;
  metadata?: Record<string, any>;
}

/**
 * A2A Agent skill.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2AAgentSkill {
  id: string;
  name: string;
  description?: string;
  tags?: string[];
  examples?: string[];
  inputModes?: string[];
  outputModes?: string[];
}

/**
 * A2A Agent capabilities.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2AAgentCapabilities {
  streaming?: boolean;
  pushNotifications?: boolean;
  stateTransitionHistory?: boolean;
  /** Callers with the token can ask for a fuller card. */
  extendedAgentCard?: boolean;
}

/**
 * A2A Agent card.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2AAgentCard {
  name: string;
  description?: string;
  url: string;
  provider?: {
    organization: string;
    url?: string;
  };
  version: string;
  documentationUrl?: string;
  capabilities?: A2AAgentCapabilities;
  authentication?: {
    schemes: string[];
    credentials?: string;
  };
  defaultInputModes?: string[];
  defaultOutputModes?: string[];
  skills?: A2AAgentSkill[];
  /** A2A 1.0: where and how the agent can be called */
  supportedInterfaces?: Array<{ url: string; protocolBinding: string; protocolVersion: string }>;
  /** A2A 0.3 */
  protocolVersion?: string;
  /** A2A 0.3 */
  preferredTransport?: string;
  /** A2A 0.3 */
  supportsAuthenticatedExtendedCard?: boolean;
  securitySchemes?: Record<string, Record<string, unknown>>;
  /** A2A 0.3 */
  security?: Array<Record<string, string[]>>;
  /** A2A 1.0 */
  securityRequirements?: Array<{ schemes: Record<string, { list: string[] }> }>;
}

/**
 * A2A Send message request.
 * Python parity: praisonaiagents/ui/a2a/types.py
 */
export interface A2ASendMessageRequest {
  id: string;
  jsonrpc: '2.0';
  method: 'message/send';
  params: {
    id: string;
    sessionId?: string;
    message: A2AMessage;
    acceptedOutputModes?: string[];
    pushNotificationConfig?: {
      url: string;
      token?: string;
    };
    metadata?: Record<string, any>;
  };
}

export { A2A, type A2AOptions } from '../ui/a2a';
export { AGUI, type AGUIOptions } from '../ui/agui';

// ============================================================================
// AutoRagAgent Types
// ============================================================================

/**
 * Retrieval policy for AutoRagAgent.
 * Python parity: praisonaiagents/agents/auto_rag_agent.py
 */
export enum RetrievalPolicy {
  AUTO = 'auto',
  ALWAYS = 'always',
  NEVER = 'never',
}

/**
 * AutoRagAgent configuration.
 * Python parity: praisonaiagents/agents/auto_rag_agent.py
 */
export interface AutoRagAgentConfig {
  /** Who answers in `chat()`: an Agent with `knowledge`. What it remembers in `memory` is then not looked up. */
  agent?: Agent;
  /** Where `chat()` looks things up (default: the knowledge of the agent). */
  rag?: Pick<RAG, 'retrieve'>;
  /** When to look things up: "auto" (default) for a question, "always" or "never". */
  retrievalPolicy?: `${RetrievalPolicy}`;
  /** How many texts to find (default 5). */
  topK?: number;
  /** No effect yet: texts are found the way the knowledge store finds them. */
  hybrid?: boolean;
  /** Rank what was found again (default: as the knowledge of the agent is set up). */
  rerank?: boolean;
  /** Name the sources under the answer (default true). */
  includeCitations?: boolean;
  /** "append" (default) lists the sources under the answer, the others do not. */
  citationsMode?: 'append' | 'hidden' | 'none';
  /** Most tokens of found text in the prompt (default 4000). */
  maxContextTokens?: number;
  /** With "auto": words that ask for a search. */
  autoKeywords?: Set<string>;
  /** With "auto": a shorter message is answered without a search (default 10 characters). */
  autoMinLength?: number;
}

/** Options of one `AutoRagAgent.chat()`; the others go to `agent.chat()`. */
export interface AutoRagChatOptions extends AgentChatOptions {
  topK?: number;
  hybrid?: boolean;
  rerank?: boolean;
  /** Only texts of this user. */
  userId?: string;
  signal?: AbortSignal;
}

/**
 * Default auto keywords for RAG retrieval.
 */
export const DEFAULT_AUTO_KEYWORDS = new Set([
  'what', 'how', 'why', 'when', 'where', 'who', 'which',
  'explain', 'describe', 'summarize', 'find', 'search',
  'tell me', 'show me', 'according to', 'based on',
  'cite', 'source', 'reference', 'document', 'paper',
]);

/**
 * An agent that looks something up only when the message asks for it.
 * Python parity: praisonaiagents/agents/auto_rag_agent.py
 *
 * @example
 * const auto = new AutoRagAgent({ agent: new Agent({ knowledge: ['docs/manual.pdf'] }) });
 * await auto.chat('What are the key findings?'); // finds texts first
 * await auto.chat('Hello!');                     // does not
 */
export class AutoRagAgent {
  private config: AutoRagAgentConfig;

  constructor(config: AutoRagAgentConfig = {}) {
    this.config = {
      retrievalPolicy: RetrievalPolicy.AUTO,
      topK: 5,
      hybrid: false,
      includeCitations: true,
      citationsMode: 'append',
      maxContextTokens: 4000,
      autoKeywords: DEFAULT_AUTO_KEYWORDS,
      autoMinLength: 10,
      ...config,
    };
  }

  /** Answer with the agent, from texts found first when `shouldRetrieve()` says so. */
  async chat(message: string, options: AutoRagChatOptions = {}): Promise<string> {
    const { agent, includeCitations, citationsMode, maxContextTokens } = this.config;
    if (!agent) throw new Error('AutoRagAgent: chat() needs an agent. Pass one: new AutoRagAgent({ agent }).');
    const {
      topK = this.config.topK, hybrid = this.config.hybrid, rerank = this.config.rerank,
      userId, signal, forceRetrieval, skipRetrieval, ...rest
    } = options;
    if (hybrid) notYetHonoured('AutoRagAgent', 'hybrid', 'Texts are found the way the knowledge store finds them.');
    const own = agent.getKnowledge() !== undefined;
    const chatOptions = { ...rest, skipRetrieval: skipRetrieval || own }; // decided here: the agent does not search again
    const source = this.config.rag ?? (own ? agent : undefined);
    if (!source || skipRetrieval || !(forceRetrieval || this.shouldRetrieve(message))) {
      return agent.chat(message, undefined, signal, chatOptions);
    }
    const context = await source.retrieve(message, { topK, rerank, maxContextTokens, userId, signal });
    return agent.chatWithContext(message, context, {
      ...chatOptions, signal, citationsMode: includeCitations === false ? 'none' : citationsMode,
    });
  }

  /** The same as `chat()`, under Python's name. */
  run(message: string, options?: AutoRagChatOptions): Promise<string> {
    return this.chat(message, options);
  }

  /**
   * Check if query should trigger retrieval.
   */
  shouldRetrieve(query: string): boolean {
    if (this.config.retrievalPolicy === RetrievalPolicy.ALWAYS) {
      return true;
    }
    if (this.config.retrievalPolicy === RetrievalPolicy.NEVER) {
      return false;
    }

    // AUTO mode - check heuristics
    if (query.trim().length < (this.config.autoMinLength ?? 10)) {
      return false;
    }

    const lowerQuery = query.toLowerCase();
    for (const keyword of this.config.autoKeywords ?? DEFAULT_AUTO_KEYWORDS) {
      if (lowerQuery.includes(keyword)) {
        return true;
      }
    }

    return query.includes('?');
  }

  getConfig(): AutoRagAgentConfig {
    return { ...this.config };
  }
}

// ============================================================================
// Tools Class
// ============================================================================

/**
 * Tool definition.
 */
export interface ToolDefinition {
  name: string;
  description: string;
  parameters?: Record<string, any>;
  execute: (...args: any[]) => any | Promise<any>;
}

/**
 * Tools registry class.
 * Python parity: praisonaiagents/tools
 */
export class Tools {
  private _tools: Map<string, ToolDefinition> = new Map();

  /**
   * Register a tool.
   */
  register(tool: ToolDefinition): void {
    this._tools.set(tool.name, tool);
  }

  /**
   * Get a tool by name.
   */
  get(name: string): ToolDefinition | undefined {
    return this._tools.get(name);
  }

  /**
   * Check if tool exists.
   */
  has(name: string): boolean {
    return this._tools.has(name);
  }

  /**
   * List all tools.
   */
  list(): ToolDefinition[] {
    return Array.from(this._tools.values());
  }

  /**
   * Remove a tool.
   */
  remove(name: string): boolean {
    return this._tools.delete(name);
  }

  /**
   * Clear all tools.
   */
  clear(): void {
    this._tools.clear();
  }

  /**
   * Get tool count.
   */
  get count(): number {
    return this._tools.size;
  }
}

// ============================================================================
// Global Singletons
// ============================================================================

let _globalConfig: Record<string, any> = {};

/**
 * A store for settings that parts of your program share. No agent reads it:
 * pass a value on, as in `new Agent({ llm: config.get('model') })`. For a model
 * of every agent, set the environment variable `OPENAI_MODEL_NAME`.
 */
export const config = {
  get<T = any>(key: string, defaultValue?: T): T | undefined {
    return _globalConfig[key] ?? defaultValue;
  },
  set(key: string, value: any): void {
    _globalConfig[key] = value;
  },
  getAll(): Record<string, any> {
    return { ..._globalConfig };
  },
  clear(): void {
    _globalConfig = {};
  },
};

let _globalMemory: Map<string, any> = new Map();

/**
 * A store for values that parts of your program share while it runs. It is not
 * the memory of an agent: that is the `memory` option of `Agent`.
 */
export const memory = {
  get<T = any>(key: string): T | undefined {
    return _globalMemory.get(key);
  },
  set(key: string, value: any): void {
    _globalMemory.set(key, value);
  },
  has(key: string): boolean {
    return _globalMemory.has(key);
  },
  delete(key: string): boolean {
    return _globalMemory.delete(key);
  },
  clear(): void {
    _globalMemory.clear();
  },
  keys(): string[] {
    return Array.from(_globalMemory.keys());
  },
  size(): number {
    return _globalMemory.size;
  },
};

let _obsEnabled = false;
let _obsProvider: any = null;

/**
 * A switch for traces of your own code: `trace` and `span` go to the object given
 * to `enable`. No agent reports to it: that is `setObservabilityAdapter()`.
 */
export const obs = {
  enable(provider?: any): void {
    _obsEnabled = true;
    _obsProvider = provider;
  },
  disable(): void {
    _obsEnabled = false;
    _obsProvider = null;
  },
  isEnabled(): boolean {
    return _obsEnabled;
  },
  getProvider(): any {
    return _obsProvider;
  },
  trace(name: string, data?: Record<string, any>): void {
    if (_obsEnabled && _obsProvider?.trace) {
      _obsProvider.trace(name, data);
    }
  },
  span(name: string): { end: () => void } {
    if (_obsEnabled && _obsProvider?.span) {
      return _obsProvider.span(name);
    }
    return { end: () => {} };
  },
};

/**
 * Global workflows singleton.
 * Python parity: praisonaiagents.workflows
 */
let _workflows: Map<string, any> = new Map();

export const workflows = {
  register(name: string, workflow: any): void {
    _workflows.set(name, workflow);
  },
  get(name: string): any | undefined {
    return _workflows.get(name);
  },
  has(name: string): boolean {
    return _workflows.has(name);
  },
  list(): string[] {
    return Array.from(_workflows.keys());
  },
  remove(name: string): boolean {
    return _workflows.delete(name);
  },
  clear(): void {
    _workflows.clear();
  },
};

// ============================================================================
// Guardrail Policy Resolver
// ============================================================================

/**
 * Guardrail policy.
 */
export interface GuardrailPolicy {
  name: string;
  action: 'block' | 'warn' | 'log' | 'allow';
  conditions?: Record<string, any>;
  message?: string;
}

/**
 * Resolve guardrail policies.
 * Python parity: praisonaiagents/config/resolvers.py
 */
export function resolveGuardrailPolicies(
  policies: (string | GuardrailPolicy)[]
): GuardrailPolicy[] {
  const resolved: GuardrailPolicy[] = [];

  for (const policy of policies) {
    if (typeof policy === 'string') {
      // Resolve string preset
      const preset = GUARDRAIL_POLICY_PRESETS[policy];
      if (preset) {
        resolved.push(preset);
      } else {
        resolved.push({
          name: policy,
          action: 'warn',
        });
      }
    } else {
      resolved.push(policy);
    }
  }

  return resolved;
}

/**
 * Guardrail policy presets.
 */
export const GUARDRAIL_POLICY_PRESETS: Record<string, GuardrailPolicy> = {
  'block-pii': {
    name: 'block-pii',
    action: 'block',
    message: 'PII detected in content',
  },
  'warn-pii': {
    name: 'warn-pii',
    action: 'warn',
    message: 'PII detected in content',
  },
  'block-profanity': {
    name: 'block-profanity',
    action: 'block',
    message: 'Profanity detected',
  },
  'log-all': {
    name: 'log-all',
    action: 'log',
  },
  'allow-all': {
    name: 'allow-all',
    action: 'allow',
  },
};

// ============================================================================
// AgentManager Alias
// ============================================================================

/**
 * AgentManager is an alias for AgentTeam.
 * Python parity: praisonaiagents/agents/agents.py
 * 
 * Note: This is exported from the main index.ts as an alias.
 * The actual AgentTeam class is in the agents module.
 */
export type AgentManager = any; // Alias - actual type is AgentTeam
