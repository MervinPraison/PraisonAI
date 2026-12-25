/**
 * Run a whole agent, model calls and tools included, on Anthropic's Managed Agents (beta).
 *
 * ```ts
 * const agent = new Agent({ instructions: 'You write Python.', runOn: 'anthropic' });   // ANTHROPIC_API_KEY
 *
 * import { HostedAgent } from 'praisonai/managed/anthropic';
 * const agent = new Agent({ backend: new HostedAgent({ config: { model: 'claude-opus-5-6', packages: { pip: ['pandas'] } } }) });
 * ```
 *
 * Anthropic runs the loop and a container for the tools. The agent and its
 * environment are created on the first turn and reused; `saveIds()` keeps them
 * for the next run. Sessions stay on Anthropic's side until `deleteSession()`.
 *
 * API: https://platform.claude.com/docs/en/managed-agents/overview
 * Python parity: `praisonai.integrations.managed_agents.AnthropicManagedAgent`.
 */
import { readLines } from '../llm/sse';
import { withRetries } from '../llm/retry';
import { callJson } from '../utils/call-json';
import { setHidden } from '../utils/hidden';
import type { ManagedBackendKwargs, ManagedBackendProtocol } from './protocols';

const DEFAULT_MODEL = 'claude-haiku-4-5';
/** Times to reopen an event stream that closed before the turn ended. */
const MAX_RECONNECTS = 5;

/** What to create on Anthropic's side (Python `ManagedConfig`). Objects are sent as they are. */
export interface ManagedConfig {
  /** Default `Agent`. */
  name?: string;
  /** Default `claude-haiku-4-5`. */
  model?: string;
  /** Default: the agent's instructions. */
  system?: string;
  description?: string;
  /** Default: `[{ type: 'agent_toolset_20260401' }]`, which has a shell, files and the web. */
  tools?: Array<Record<string, unknown>>;
  mcpServers?: Array<Record<string, unknown>>;
  skills?: Array<Record<string, unknown>>;
  /** The only agents this one may hand work to: `{ type: 'agent', id, version }`, an id, or `{ type: 'self' }`. */
  callableAgents?: Array<string | Record<string, unknown>>;
  /** Anthropic's whole `multiagent` block, such as `{ type: 'multiagent_20261001' }`, in place of `callableAgents`. */
  multiagent?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  /** Default `praisonai-env`. */
  envName?: string;
  /** Installed in the container, such as `{ pip: ['pandas'] }`. */
  packages?: Record<string, string[]>;
  /** Default `{ type: 'unrestricted' }`. */
  networking?: Record<string, unknown>;
  sessionTitle?: string;
  resources?: Array<Record<string, unknown>>;
  vaultIds?: string[];
}

export interface ManagedToolCall {
  name: string;
  input: Record<string, unknown>;
  toolUseId: string;
}

export interface AnthropicManagedAgentOptions {
  provider?: 'anthropic';
  /** Default: ANTHROPIC_API_KEY, else CLAUDE_API_KEY. */
  apiKey?: string;
  config?: ManagedConfig;
  /** Seconds without a sign of life from Anthropic before a turn fails. Default 600. */
  timeout?: number;
  /** The system prompt when `config.system` is not set. */
  instructions?: string;
  /** Answers a tool call that waits for approval. Without it, such calls are denied. */
  onToolConfirmation?: (call: ManagedToolCall) => boolean | Promise<boolean>;
  /** Runs the `{ type: 'custom' }` tools of `config.tools`, in this process. */
  onCustomTool?: (name: string, input: Record<string, unknown>) => unknown;
  /** Default `https://api.anthropic.com`. */
  baseUrl?: string;
}

/** The ids Anthropic gave, to go on in another process. */
export interface ManagedIds {
  agentId?: string;
  agentVersion?: number;
  environmentId?: string;
  sessionId?: string;
}

/** An answer of the API that says the call failed. */
export class ManagedAgentError extends Error {
  constructor(message: string, readonly status?: number, readonly type?: string, readonly headers?: Headers) {
    super(message);
    this.name = 'ManagedAgentError';
    setHidden(this, { headers });
  }
}

/** The agent and environment, which forks share. Each is created once, also when turns start together. */
interface Shared {
  agent?: Promise<{ id: string; version?: number }>;
  environment?: Promise<string>;
}

export class AnthropicManagedAgent implements ManagedBackendProtocol {
  readonly provider = 'anthropic';
  readonly totals = { inputTokens: 0, outputTokens: 0 };
  private readonly options!: AnthropicManagedAgentOptions;
  private readonly apiKey!: string;
  private readonly baseUrl: string;
  private shared: Shared = {};
  private session?: Promise<string>;
  private currentSessionId?: string;
  private turn: Promise<unknown> = Promise.resolve();
  private readonly warned = new Set<string>();
  private agentInstructions?: string;

  constructor(options: AnthropicManagedAgentOptions = {}) {
    if (options.provider && options.provider !== 'anthropic') {
      throw new Error(
        `HostedAgent runs on 'anthropic' only, not '${options.provider}'. ` +
        `To run just the tools there, use new Agent({ toolsRunOn: '${options.provider}' }).`
      );
    }
    // `config.resources` can hold a repository token.
    setHidden(this, { options, apiKey: options.apiKey ?? process.env.ANTHROPIC_API_KEY ?? process.env.CLAUDE_API_KEY ?? '' });
    this.baseUrl = (options.baseUrl ?? 'https://api.anthropic.com').replace(/\/+$/, '');
  }

  /** The current session's id (`sesn_...`), once a turn created or `resumeSession()` set it. */
  get sessionId(): string | undefined { return this.currentSessionId; }
  get managedSessionId(): string | undefined { return this.currentSessionId; }

  /** The same agent and environment with a session of its own, for servers that answer many callers. */
  fork(): AnthropicManagedAgent {
    const copy = new AnthropicManagedAgent({ ...this.options, apiKey: this.apiKey });
    copy.shared = this.shared;
    copy.agentInstructions = this.agentInstructions;
    return copy;
  }

  /** The agent this backend was given to: its instructions are the default system prompt. */
  startFrom({ instructions, hasTools }: { instructions?: string; hasTools?: boolean }): void {
    this.agentInstructions ??= instructions;
    if (hasTools && !this.options.onCustomTool) {
      this.warnOnce("the agent's own tools are not used, as the whole agent runs on Anthropic; offer them with config.tools and onCustomTool");
    }
  }

  // ── the API ──────────────────────────────────────────────────────────────

  private headers(): Record<string, string> {
    if (!this.apiKey) throw new ManagedAgentError('Anthropic Managed Agents need an API key: set ANTHROPIC_API_KEY or pass apiKey.');
    return { 'x-api-key': this.apiKey, 'anthropic-version': '2026-10-21', 'anthropic-beta': 'managed-agents-2026-04-01' };
  }

  private async call(method: string, path: string, json?: unknown, signal?: AbortSignal): Promise<any> {
    const headers = this.headers();
    return withRetries(async () => {
      const answer = await callJson(`${this.baseUrl}/v1/${path}`, { method, json, headers, signal, timeoutMs: 120_000 });
      if (answer.status >= 400) throw apiError(answer.status, answer.body, answer.headers);
      return answer.body;
    }, { signal });
  }

  private ensureAgent(): Promise<{ id: string; version?: number }> {
    const c = this.options.config ?? {};
    return (this.shared.agent ??= this.call('POST', 'agents', {
      name: c.name ?? 'Agent',
      model: c.model ?? DEFAULT_MODEL,
      system: c.system ?? this.options.instructions ?? this.agentInstructions ?? 'You are a helpful coding assistant.',
      tools: c.tools ?? [{ type: 'agent_toolset_20260401' }],
      ...filled({
        description: c.description, mcp_servers: c.mcpServers, skills: c.skills,
        multiagent: c.multiagent ?? delegatesTo(c.callableAgents), metadata: c.metadata,
      }),
    }).then(({ id, version }) => ({ id, version })).catch((error) => { this.shared.agent = undefined; throw error; }));
  }

  private ensureEnvironment(): Promise<string> {
    const c = this.options.config ?? {};
    return (this.shared.environment ??= this.call('POST', 'environments', {
      name: c.envName ?? 'praisonai-env',
      config: { type: 'cloud', networking: c.networking ?? { type: 'unrestricted' }, ...filled({ packages: c.packages }) },
    }).then(({ id }) => id).catch((error) => { this.shared.environment = undefined; throw error; }));
  }

  private ensureSession(): Promise<string> {
    if (!this.session) {
      const c = this.options.config ?? {};
      const created: Promise<string> = Promise.all([this.ensureAgent(), this.ensureEnvironment()])
        .then(([agent, environment]) => this.call('POST', 'sessions', {
          agent: agent.version === undefined ? agent.id : { type: 'agent', id: agent.id, version: agent.version },
          environment_id: environment,
          title: c.sessionTitle ?? 'PraisonAI session',
          ...filled({ resources: c.resources, vault_ids: c.vaultIds }),
        }))
        .then(({ id }) => {
          if (this.session === created) this.currentSessionId = id;
          return id as string;
        });
      this.session = created;
      created.catch(() => { if (this.session === created) this.session = undefined; });
    }
    return this.session;
  }

  private send(sessionId: string, event: Record<string, unknown>, signal?: AbortSignal): Promise<any> {
    return this.call('POST', `sessions/${encodeURIComponent(sessionId)}/events`, { events: [event] }, signal);
  }

  // ── a turn ───────────────────────────────────────────────────────────────

  async execute(prompt: string, kwargs: ManagedBackendKwargs = {}): Promise<string> {
    let text = '';
    for await (const piece of this.run(prompt, kwargs, false)) text += piece;
    return text;
  }

  /** The answer as it is written. */
  stream(prompt: string, kwargs: ManagedBackendKwargs = {}): AsyncIterable<string> {
    return this.run(prompt, kwargs, true);
  }

  /** One turn at a time: a session has one conversation, and its events do not say which message they answer. */
  private async *run(prompt: string, kwargs: ManagedBackendKwargs, live: boolean): AsyncGenerator<string, void, undefined> {
    this.warnAbout(kwargs);
    const before = this.turn;
    let done!: () => void;
    this.turn = new Promise<void>((resolve) => { done = resolve; });
    await before;
    const signal = kwargs.signal as AbortSignal | undefined;
    let sessionId: string | undefined;
    const state = { over: false };
    try {
      signal?.throwIfAborted();
      sessionId = await this.ensureSession();
      yield* this.answer(sessionId, prompt, live, state, signal);
    } finally {
      // The caller stopped reading, cancelled, or the stream was lost: the agent would work on, and cost.
      if (!state.over && sessionId) await this.send(sessionId, { type: 'user.interrupt' }).catch(() => undefined);
      done();
    }
  }

  private async *answer(
    sessionId: string, prompt: string, live: boolean, state: { over: boolean }, signal?: AbortSignal,
  ): AsyncGenerator<string, void, undefined> {
    /** How much of a message's text went out already, by event id and block. */
    const shown = new Map<string, number>();
    const seen = new Set<string>();
    let started = false;
    let wrote = false;
    let lastError = '';
    let messageId: string | undefined;

    for (let connection = 0; connection <= MAX_RECONNECTS; connection++) {
      // The stream has no past, so it is opened before the message is sent.
      const events = await this.openStream(sessionId, live, signal);
      try {
        if (connection === 0) {
          const sent = await this.send(sessionId, { type: 'user.message', content: [{ type: 'text', text: prompt }] }, signal);
          messageId = sent?.data?.[0]?.id;
        }
        started ||= connection > 0;
        for await (const event of join(connection > 0 ? this.missed(sessionId, messageId, signal) : undefined, events)) {
          // The end of a turn that was stopped just before can still come in; ours starts here.
          started ||= event.id === messageId || event.type === 'session.status_running';
          if (!started && event.type !== 'session.status_terminated') continue;
          if (event.type === 'event_delta') {
            const piece = event.delta?.content?.text;
            if (!piece) continue;
            const key = `${event.event_id}:${event.delta.index}`;
            shown.set(key, (shown.get(key) ?? 0) + piece.length);
            wrote = true;
            yield piece;
            continue;
          }
          if (event.id) {
            if (seen.has(event.id)) continue;
            seen.add(event.id);
          }
          switch (event.type) {
            case 'agent.message':
              for (const [index, block] of (event.content ?? []).entries()) {
                // Pieces sent ahead are always the start of the final text, but may stop early.
                const rest = String(block.text ?? '').slice(shown.get(`${event.id}:${index}`) ?? 0);
                if (!rest) continue;
                wrote = true;
                yield rest;
              }
              break;
            case 'agent.tool_use':
            case 'agent.mcp_tool_use':
            case 'agent.custom_tool_use':
              await this.settle(sessionId, event, signal);
              break;
            case 'span.model_request_end':
              this.totals.inputTokens += event.model_usage?.input_tokens ?? 0;
              this.totals.outputTokens += event.model_usage?.output_tokens ?? 0;
              break;
            case 'session.error':
              // Anthropic tries again by itself, so this is the reason only if the turn also ends.
              lastError = event.error?.message ?? 'unknown error';
              break;
            case 'session.status_terminated':
              state.over = true;
              this.resetSession();
              if (wrote && !lastError) return;
              throw new ManagedAgentError(`The managed session ended${lastError ? `: ${lastError}` : ' without an answer'}`);
            case 'session.status_idle': {
              const reason = event.stop_reason?.type;
              if (reason === 'requires_action') break;
              state.over = true;
              if (reason === 'budget_reached') throw new ManagedAgentError('The managed session reached its budget', undefined, reason);
              if (event.stop_details?.type === 'refusal' && !wrote) throw new ManagedAgentError('The model refused to answer', undefined, 'refusal');
              if (reason === 'retries_exhausted' || (!wrote && lastError)) {
                throw new ManagedAgentError(`The managed agent failed: ${lastError || 'it gave up after several tries'}`, undefined, reason);
              }
              return;
            }
          }
        }
      } finally {
        await events.return?.(undefined);
      }
      signal?.throwIfAborted();
    }
    throw new ManagedAgentError('The event stream of the managed session kept closing before the turn ended');
  }

  /** Answer a tool call that waits for us. Calls Anthropic allowed or denied by itself need nothing. */
  private async settle(sessionId: string, event: any, signal?: AbortSignal): Promise<void> {
    let allowed = event.evaluated_permission !== 'deny';
    const { onToolConfirmation, onCustomTool } = this.options;
    if (event.evaluated_permission === 'ask') {
      allowed = onToolConfirmation
        ? await onToolConfirmation({ name: event.name, input: event.input ?? {}, toolUseId: event.id }) === true
        : false;
      if (!onToolConfirmation) this.warnOnce(`denied the tool call "${event.name}", which waits for approval: pass onToolConfirmation to decide`);
      await this.send(sessionId, {
        type: 'user.tool_confirmation', tool_use_id: event.id, result: allowed ? 'allow' : 'deny',
        ...(allowed ? {} : { deny_message: 'The user did not approve this call.' }),
      }, signal);
    }
    if (event.type !== 'agent.custom_tool_use' || !allowed) return;
    let text: string;
    let failed = false;
    try {
      if (!onCustomTool) throw new Error(`no onCustomTool is set to run "${event.name}"`);
      const result = await onCustomTool(event.name, event.input ?? {});
      text = typeof result === 'string' ? result : JSON.stringify(result) ?? '';
    } catch (error) {
      failed = true;
      text = `Error: ${(error as Error)?.message ?? error}`;
    }
    await this.send(sessionId, {
      type: 'user.custom_tool_result', custom_tool_use_id: event.id, is_error: failed,
      content: [{ type: 'text', text: text || '(no output)' }],
    }, signal);
  }

  /** Open the event stream. Resolves once the server accepted it; the generator ends when it closes. */
  private async openStream(sessionId: string, live: boolean, signal?: AbortSignal): Promise<AsyncGenerator<any, void, undefined>> {
    const silence = new AbortController();
    const seconds = this.options.timeout ?? 600;
    const quiet = () => silence.abort(new ManagedAgentError(`No sign of life from the managed session for ${seconds} s`, undefined, 'timeout'));
    const cancel = () => silence.abort(signal!.reason);
    signal?.addEventListener('abort', cancel, { once: true });
    let timer = setTimeout(quiet, seconds * 1000);
    const close = () => { clearTimeout(timer); signal?.removeEventListener('abort', cancel); };
    try {
      const response = await withRetries(async () => {
        const answer = await fetch(`${this.baseUrl}/v1/sessions/${encodeURIComponent(sessionId)}/events/stream${live ? '?event_deltas%5B%5D=agent.message' : ''}`, {
          headers: { ...this.headers(), accept: 'text/event-stream' }, signal: silence.signal,
        });
        if (!answer.ok) throw apiError(answer.status, await answer.json().catch(() => ({})), answer.headers);
        return answer;
      }, { signal });
      const read = async function* () {
        try {
          for await (const lines of readLines(response)) {
            clearTimeout(timer);
            for (const line of lines) if (line.startsWith('data:')) yield JSON.parse(line.slice(5));
            timer = setTimeout(quiet, seconds * 1000);
          }
        } catch (error) {
          if (silence.signal.aborted) throw silence.signal.reason;
          // A dropped connection ends the stream like a closed one: the caller reopens it.
          if (error instanceof SyntaxError) throw error;
        } finally {
          close();
          silence.abort();
        }
      };
      const events = read();
      // Started now, so that leaving before the first read still closes the connection.
      return Object.assign(events, { return: async () => { close(); silence.abort(); return { done: true as const, value: undefined }; } });
    } catch (error) {
      close();
      throw silence.signal.aborted ? silence.signal.reason : error;
    }
  }

  /** What happened since our message, which a reopened stream does not repeat. */
  private async *missed(sessionId: string, messageId: string | undefined, signal?: AbortSignal): AsyncGenerator<any, void, undefined> {
    let ours = false;
    let page: string | null | undefined;
    do {
      const query = page ? `?page=${encodeURIComponent(page)}` : '';
      const answer = await this.call('GET', `sessions/${encodeURIComponent(sessionId)}/events${query}`, undefined, signal);
      for (const event of answer.data ?? []) {
        if (event.id === messageId) ours = true;
        else if (ours && event.processed_at) yield event;
      }
      page = answer.next_page;
    } while (page);
  }

  private warnOnce(what: string): void {
    if (this.warned.has(what)) return;
    this.warned.add(what);
    console.warn(`[praisonai] AnthropicManagedAgent: ${what}.`);
  }

  private warnAbout(kwargs: ManagedBackendKwargs): void {
    // Not `temperature`: an agent always passes one, so it says nothing about what the caller set.
    const hosted = ['tools', 'outputJson', 'outputPydantic', 'attachments', 'toolChoice', 'reasoningSteps', 'config'];
    const ignored = hosted.filter((name) => kwargs[name] !== undefined && kwargs[name] !== false);
    if (ignored.length) this.warnOnce(`${ignored.join(', ')} cannot be set for one call of a managed agent, and ${ignored.length > 1 ? 'are' : 'is'} ignored; use its config`);
  }

  // ── sessions ─────────────────────────────────────────────────────────────

  /** The next turn starts a new conversation. The old one stays on Anthropic's side. */
  resetSession(): void {
    this.session = undefined;
    this.currentSessionId = undefined;
  }

  /** Forget the agent and environment too. */
  resetAll(): void {
    this.resetSession();
    this.shared = {};
    this.totals.inputTokens = 0;
    this.totals.outputTokens = 0;
  }

  /** Go on with a session of an earlier run. */
  resumeSession(sessionId: string): void {
    this.session = Promise.resolve(sessionId);
    this.currentSessionId = sessionId;
  }

  async saveIds(): Promise<ManagedIds> {
    const agent = await this.shared.agent;
    return { agentId: agent?.id, agentVersion: agent?.version, environmentId: await this.shared.environment, sessionId: this.currentSessionId };
  }

  /** Take the ids of `saveIds()`, also those that Python saved. */
  restoreIds(ids: ManagedIds | Record<string, any>): void {
    const saved = ids as Record<string, any>;
    const agentId = saved.agentId ?? saved.agent_id;
    const environmentId = saved.environmentId ?? saved.environment_id;
    const sessionId = saved.sessionId ?? saved.session_id;
    const version = saved.agentVersion ?? saved.agent_version ?? undefined;
    this.resetSession();
    this.shared = {
      agent: agentId ? Promise.resolve({ id: agentId, version }) : undefined,
      environment: environmentId ? Promise.resolve(environmentId) : undefined,
    };
    if (sessionId) this.resumeSession(sessionId);
  }

  /** Change the agent, with the API's own field names (`system`, `model`, `tools`, ...). The next turn starts a new session. */
  async updateAgent(fields: ManagedBackendKwargs = {}): Promise<void> {
    const agent = await this.ensureAgent();
    const { version } = await this.call('POST', `agents/${encodeURIComponent(agent.id)}`, { version: agent.version, ...fields });
    this.shared.agent = Promise.resolve({ id: agent.id, version: version ?? agent.version });
    this.resetSession();
  }

  /** Stop the turn that is running. */
  async interrupt(): Promise<void> {
    if (this.currentSessionId) await this.send(this.currentSessionId, { type: 'user.interrupt' });
  }

  /** The current session's status, title and token usage. */
  async retrieveSession(): Promise<Record<string, any>> {
    if (!this.currentSessionId) return { id: '', status: 'unknown', title: '', usage: null };
    const { id, status, title, usage } = await this.call('GET', `sessions/${encodeURIComponent(this.currentSessionId)}`);
    return { id, status, title, usage: usage ?? null };
  }

  async listSessions({ limit }: ManagedBackendKwargs = {}): Promise<Array<Record<string, any>>> {
    const agent = await this.shared.agent;
    if (!agent) return [];
    const query = new URLSearchParams({ agent_id: agent.id, ...(limit ? { limit: String(limit) } : {}) });
    const { data } = await this.call('GET', `sessions?${query}`);
    return (data ?? []).map(({ id, status, title }: any) => ({ id, status, title }));
  }

  /** Make a session read-only. Default: the current one. */
  async archiveSession(sessionId = this.currentSessionId): Promise<void> {
    if (!sessionId) return;
    await this.call('POST', `sessions/${encodeURIComponent(sessionId)}/archive`, {});
    if (sessionId === this.currentSessionId) this.resetSession();
  }

  /** Delete a session and its history for good. Default: the current one. */
  async deleteSession(sessionId = this.currentSessionId): Promise<void> {
    if (!sessionId) return;
    await this.call('DELETE', `sessions/${encodeURIComponent(sessionId)}`);
    if (sessionId === this.currentSessionId) this.resetSession();
  }
}

/** Python's names for the same class and its settings. */
export { AnthropicManagedAgent as HostedAgent };
export type HostedAgentConfig = ManagedConfig;

function apiError(status: number, body: any, headers: Headers): ManagedAgentError {
  const { type, message } = body?.error ?? {};
  return new ManagedAgentError(`Anthropic answered ${status}${message ? `: ${message}` : ''}`, status, type, headers);
}

/** Without the fields that are not set or empty. */
/** Workflows and agents that the model makes up itself are on unless they are turned off. */
function delegatesTo(agents: ManagedConfig['callableAgents']): Record<string, unknown> | undefined {
  return agents?.length ? {
    type: 'multiagent_20261001',
    subagents: { type: 'enabled', inline_agents: { type: 'disabled' }, predefined_agents: agents },
    workflows: { type: 'disabled' },
  } : undefined;
}

function filled(fields: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(fields).filter(([, value]) => value && Object.keys(value as object).length > 0));
}

async function* join<T>(first: AsyncIterable<T> | undefined, then: AsyncIterable<T>): AsyncGenerator<T, void, undefined> {
  if (first) yield* first;
  yield* then;
}
