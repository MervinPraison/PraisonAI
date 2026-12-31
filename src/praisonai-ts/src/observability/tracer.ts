/**
 * Turns runs into traces and spans on every tracing target that is switched on:
 * the adapter given to `setObservabilityAdapter`, OpenTelemetry, and the usage
 * counts of agents with `telemetry: true`.
 *
 * | What runs             | Trace name (when it is the outermost) | Span kind and name       |
 * |-----------------------|---------------------------------------|--------------------------|
 * | `Agent` turn          | `agent-run-<agent>`                   | `agent`, the agent       |
 * | request to a model    | `llm-call`                            | `llm`, `llm-call`        |
 * | tool call             | the tool                              | `tool`, the tool         |
 * | handoff               | the target agent                      | `handoff`, the target    |
 * | `AgentTeam` run       | `workflow-run-<team>`                 | `workflow`, the team     |
 * | task of a team        | -                                     | `task`, the task         |
 * | `AgentFlow` run       | `workflow-run-<flow>`                 | `workflow`, the flow     |
 * | step or pattern in it | -                                     | `step`, the step         |
 *
 * The parent of a span is the one it was started in, followed through
 * `AsyncLocalStorage`, so runs that overlap stay apart. A runtime without it
 * (a browser, Node before 20.16) knows only the span that started last.
 *
 * A trace has names, models, token counts, times and the type of an error.
 * Prompts, answers, tool data and error texts are recorded only on request
 * ({@link TraceOptions}), and pass {@link redact} first.
 */

import { createAsyncStore, type AsyncStore } from '../agent/run-scope';
import { setActiveTracer } from '../trace/active';
import { incompleteAnswerError } from '../llm/answer-outcome';
import type { LLMProvider } from '../llm/providers/types';
import { redact, redactText } from './redact';
import type { AttributionContext, ObservabilityAdapter, ProviderMetadata, SpanContext, SpanKind, SpanStatus, TraceContext } from './types';

/** What a trace may contain besides names, counts and times. Both are off by default. */
export interface TraceOptions {
  /** Record prompts, messages and tool arguments. */
  recordInputs?: boolean;
  /** Record answers, tool results and error texts. */
  recordOutputs?: boolean;
}

/** The part of an adapter that runs are recorded through. */
export type TraceTarget = Pick<ObservabilityAdapter, 'startTrace'>;

export interface SpanInfo<T = unknown> {
  attributes?: Record<string, unknown>;
  input?: unknown;
  attribution?: AttributionContext;
  /** What can cancel it. Default: the signal of the span around it. */
  signal?: AbortSignal;
  /** The agent, for a span that is its run. */
  agent?: TracedAgent;
  /** What came of it. Default: the result is the output, and it did not fail. */
  outcome?: (result: T) => { output?: unknown; failed?: boolean };
}

/** Only what the tracer reads of an `Agent`. */
export interface TracedAgent {
  name: string;
  getRunId(): string;
  getSessionId(): string;
  /** Its `telemetry` option. */
  readonly telemetryEnabled?: boolean;
}
type ModelNames = Pick<ProviderMetadata, 'provider' | 'model'>;
export type AgentEventSink = (event: any) => void;

interface SinkOptions extends TraceOptions {
  /** Record only the runs of these agents, and what belongs to them. */
  onlyAgents?: (agent: TracedAgent) => boolean;
}
interface Sink {
  target: TraceTarget;
  options: SinkOptions;
}
interface OpenTrace {
  context: TraceContext;
  ended: boolean;
}
/** A span as one target knows it. */
interface Part {
  sink: Sink;
  trace: OpenTrace;
  span: SpanContext;
  /** This span started the trace, so it also ends it. */
  root: boolean;
}
interface OpenSpan {
  kind: SpanKind;
  startedAt: number;
  parts: Part[];
  parent?: OpenSpan;
  ended?: boolean;
  signal?: AbortSignal;
  agentName?: string;
  /** The agent run this belongs to, and how often each tool started in it. */
  toolStarts?: Map<string, number>;
}

/** Tracing must never disturb a run: not by throwing, and not by a promise nobody handles. */
function safely<T>(work: () => T): T | undefined {
  try {
    const result = work();
    if (typeof (result as any)?.then === 'function') (result as any).then(undefined, () => {});
    return result;
  } catch {
    return undefined;
  }
}

/** One value for the whole process; right as long as runs do not overlap. */
function singleStore<T>(): AsyncStore<T> {
  const running: Array<{ value: T }> = [];
  return {
    getStore: () => running[running.length - 1]?.value,
    run: (value, fn) => {
      const entry = { value };
      running.push(entry);
      const remove = () => { running.splice(running.indexOf(entry), 1); };
      try {
        return fn().finally(remove);
      } catch (error) {
        remove();
        throw error;
      }
    },
  };
}

const TRACE_PREFIX: Partial<Record<SpanKind, string>> = { agent: 'agent-run-', workflow: 'workflow-run-' };
const MODEL_CALLS = new Set<PropertyKey>(['generateText', 'generateObject', 'streamText']);

export class Tracer {
  private readonly open: AsyncStore<OpenSpan> = createAsyncStore<OpenSpan>() ?? singleStore<OpenSpan>();
  private sinks: readonly Sink[] = [];

  setSinks(sinks: readonly Sink[]): void {
    this.sinks = sinks;
  }

  /** Run `run`, started before this returns, inside a new span. */
  span<T>(kind: SpanKind, name: string, info: SpanInfo<T>, run: () => Promise<T>): Promise<T> {
    const span = this.start(kind, name, info);
    return this.within(span, run, (result) => {
      const { output, failed } = info.outcome ? info.outcome(result) : { output: result, failed: false };
      this.end(span, failed ? 'failed' : 'completed', output);
    });
  }

  /** One turn of an agent. `run` gets the event sink to use in place of `onEvent`. */
  agent<T>(
    agent: TracedAgent, input: unknown, onEvent: AgentEventSink | undefined, signal: AbortSignal | undefined,
    run: (onEvent?: AgentEventSink) => Promise<T>,
  ): Promise<T> {
    const span = this.start('agent', agent.name, {
      input, signal, agent,
      attribution: { agentId: agent.name, runId: agent.getRunId(), sessionId: agent.getSessionId() },
    });
    const starts = (span.toolStarts = new Map<string, number>());
    // A call that a hook, an approval or bad arguments stopped never reaches
    // the tool's own span, so it is seen here, by what the model was told.
    const asked = new Map<string, { startsBefore: number; args: unknown }>();
    const watch: AgentEventSink = (event) => {
      if (event.type === 'tool_call') {
        asked.set(event.callId, { startsBefore: starts.get(event.name) ?? 0, args: event.args });
      } else if (event.type === 'tool_result') {
        const call = asked.get(event.callId);
        asked.delete(event.callId);
        if (call && !event.ok && call.startsBefore === (starts.get(event.name) ?? 0)) {
          const refused = this.start('tool', event.name, { input: call.args }, span);
          this.fail(refused, Object.assign(new Error(event.output), { name: 'ToolCallRefused' }));
        }
      }
      onEvent?.(event);
    };
    return this.within(span, () => run(watch), (result) => this.end(span, 'completed', result));
  }

  /** One Chat Completions request; a streamed one ends with its last chunk. */
  async chat(
    provider: string, params: { model: string; messages?: unknown; stream?: boolean }, signal: AbortSignal | undefined, send: () => Promise<any>,
  ): Promise<any> {
    if (this.open.getStore()?.kind === 'llm') return send();
    const span = this.start('llm', 'llm-call', { input: params.messages, signal });
    const about = { provider, model: params.model };
    if (!params.stream) {
      return this.request(span, about, send, (answer) => {
        const choice = answer?.choices?.[0];
        this.describeModelCall(span, about, answer?.usage, choice?.finish_reason);
        this.end(span, 'completed', choice?.message);
      });
    }
    return this.stream(span, about, await this.request(span, about, send), (chunk, seen) => {
      const choice = chunk?.choices?.[0];
      seen.text += choice?.delta?.content ?? '';
      if (choice?.delta?.tool_calls) seen.toolCalls.push(...choice.delta.tool_calls);
      return [chunk?.usage, choice?.finish_reason];
    }, true);
  }

  /** `provider`, with a span for each request made through it. */
  provider<P extends LLMProvider>(provider: P): P {
    const about = { provider: provider.providerId, model: provider.modelId };
    return new Proxy(provider, {
      get: (target, property) => {
        const value = Reflect.get(target, property, target);
        if (!MODEL_CALLS.has(property) || typeof value !== 'function') return value;
        return async (request: any) => {
          const span = this.start('llm', 'llm-call', { input: request?.messages, signal: request?.signal });
          const send = () => Promise.resolve(value.call(target, request));
          if (property !== 'streamText') {
            return this.request(span, about, send, (answer: any) => {
              const output = property === 'generateObject' ? answer?.object : { content: answer?.text, tool_calls: answer?.toolCalls };
              this.describeModelCall(span, about, answer?.usage, answer?.finishReason);
              this.end(span, 'completed', output);
            });
          }
          return this.stream(span, about, await this.request(span, about, send), (chunk, seen) => {
            seen.text += chunk?.text ?? '';
            if (chunk?.toolCalls) seen.toolCalls.push(...chunk.toolCalls);
            return [chunk?.usage, chunk?.finishReason];
          });
        };
      },
    });
  }

  /** Send a request to a model. One that fails has no usage, but it has a model. */
  private request<T>(span: OpenSpan, about: ModelNames, send: () => Promise<T>, done?: (answer: T) => void): Promise<T> {
    return this.within(span, async () => {
      try {
        return await send();
      } catch (error) {
        this.describeModelCall(span, about);
        throw error;
      }
    }, done);
  }

  /**
   * The chunks of `source`; the span ends when they do, or when the reader stops.
   * With `saysFinished`, chunks that end without a finish reason are an answer that was cut.
   */
  private async *stream(
    span: OpenSpan,
    about: ModelNames,
    source: AsyncIterable<any>,
    read: (chunk: any, seen: { text: string; toolCalls: unknown[] }) => [usage: unknown, finishReason: string | undefined],
    saysFinished = false,
  ): AsyncGenerator<any, void, undefined> {
    const seen = { text: '', toolCalls: [] as unknown[] };
    const chunks = source[Symbol.asyncIterator]();
    let usage: unknown;
    let finishReason: string | undefined;
    let ended = false;
    let failure: { error: unknown } | undefined;
    try {
      while (true) {
        // The request may only be sent now, so this too belongs to the span.
        const { done, value } = await this.open.run(span, () => chunks.next());
        if (done) { ended = true; break; }
        const [newUsage, newReason] = read(value, seen);
        usage = newUsage ?? usage;
        finishReason = newReason ?? finishReason;
        yield value;
      }
      // An aborted request can end its stream just as quietly.
      if (saysFinished && !finishReason && !span.signal?.aborted) failure = { error: incompleteAnswerError() };
    } catch (error) {
      failure = { error };
      throw error;
    } finally {
      this.describeModelCall(span, about, usage, finishReason);
      if (failure) {
        this.fail(span, failure.error);
      } else {
        const output = { content: seen.text, ...(seen.toolCalls.length > 0 ? { tool_calls: seen.toolCalls } : {}) };
        this.end(span, finishReason || (ended && !span.signal?.aborted) ? 'completed' : 'cancelled', output);
        if (!ended) await chunks.return?.();
      }
    }
  }

  /** Run `run` with `span` as the current one. It fails with `run`; ending it otherwise is up to `done`. */
  private async within<T>(span: OpenSpan, run: () => Promise<T>, done?: (result: T) => void): Promise<T> {
    let result: T;
    try {
      result = await this.open.run(span, run);
    } catch (error) {
      this.fail(span, error);
      throw error;
    }
    if (done) safely(() => done(result));
    return result;
  }

  private start(kind: SpanKind, name: string, info: SpanInfo<any>, parent = this.open.getStore()): OpenSpan {
    // Only an agent runs tools. Without `AsyncLocalStorage` another tool of the same round can be in between.
    if (kind === 'tool') while (parent?.kind === 'tool') parent = parent.parent;
    const agentName = kind === 'agent' ? name : (info.attributes?.agentName as string | undefined) ?? parent?.agentName;
    const attributes = { ...(agentName !== undefined ? { agentName } : {}), ...info.attributes };
    if (kind === 'tool') parent?.toolStarts?.set(name, (parent.toolStarts.get(name) ?? 0) + 1);

    const parts: Part[] = [];
    for (const sink of this.sinks) {
      safely(() => {
        // Work that outlives the run it came from gets a trace of its own.
        const above = parent?.parts.find((part) => part.sink === sink && !part.trace.ended);
        const { onlyAgents } = sink.options;
        if (onlyAgents && (info.agent ? !onlyAgents(info.agent) : !above)) return;
        const trace = above?.trace ?? {
          context: sink.target.startTrace(
            `${TRACE_PREFIX[kind] ?? ''}${name}`,
            kind === 'workflow' ? { workflowName: name, ...attributes } : { ...attributes },
            info.attribution,
          ),
          ended: false,
        };
        const span = trace.context.startSpan(name, kind, above?.span.spanId);
        parts.push({ sink, trace, span, root: !above });
        safely(() => span.setAttributes({
          ...attributes,
          ...(sink.options.recordInputs && info.input !== undefined ? { input: redact(info.input) } : {}),
        }));
      });
    }
    return { kind, startedAt: Date.now(), parts, parent, agentName, signal: info.signal ?? parent?.signal };
  }

  private end(span: OpenSpan, status: SpanStatus, output?: unknown): void {
    this.close(span, status, ({ sink, span: context }) => {
      if (sink.options.recordOutputs && output !== undefined) context.setAttributes({ output: redact(output) });
    });
  }

  private describeModelCall(
    span: OpenSpan,
    about: ModelNames,
    usage?: any,
    finishReason?: string,
  ): void {
    const promptTokens = usage?.prompt_tokens ?? usage?.promptTokens ?? usage?.inputTokens;
    const completionTokens = usage?.completion_tokens ?? usage?.completionTokens ?? usage?.outputTokens;
    // Zero prompt tokens is how a provider client says that it was told nothing.
    const counts = promptTokens > 0
      ? { promptTokens, completionTokens: completionTokens ?? 0, totalTokens: usage.total_tokens ?? usage.totalTokens ?? promptTokens + (completionTokens ?? 0) }
      : {};
    const metadata: ProviderMetadata = {
      ...about, ...counts, latencyMs: Date.now() - span.startedAt, ...(finishReason ? { finishReason } : {}),
    };
    for (const part of span.parts) safely(() => part.span.setProviderMetadata?.(metadata));
  }

  private fail(span: OpenSpan, error: unknown): void {
    const { name, message, code, status, stack } = (error ?? {}) as Record<string, any>;
    // `Error` says nothing; the classes of the OpenAI client leave it like that.
    const type = String((name && name !== 'Error' ? name : (error as object | undefined)?.constructor?.name) ?? 'Error');
    if (code !== 'TIME_LIMIT' && (span.signal?.aborted || type === 'AbortError' || type === 'APIUserAbortError' || code === 'CANCELLED')) return this.close(span, 'cancelled');
    this.close(span, 'failed', ({ sink, span: context }) => {
      const detailed = sink.options.recordOutputs;
      const shown = new Error(detailed ? redactText(String(message ?? error)) : `${type}${status ? ` (${status})` : ''}`);
      shown.name = type;
      shown.stack = detailed && typeof stack === 'string' ? redactText(stack) : undefined;
      context.recordError?.(shown);
    });
  }

  private close(span: OpenSpan, status: SpanStatus, before?: (part: Part) => void): void {
    if (span.ended) return;
    span.ended = true;
    for (const part of span.parts) {
      if (before) safely(() => before(part));
      safely(() => part.span.end(status));
      if (!part.root) continue;
      part.trace.ended = true;
      safely(() => part.trace.context.end(status));
    }
  }
}

const tracer = new Tracer();
const sinks = new Map<string, Sink>();

/** Switch one kind of target on, or off with `null`. The hook is live while any is on. */
export function setTraceTarget(slot: 'adapter' | 'opentelemetry' | 'usage', target: TraceTarget | null, options: SinkOptions = {}): void {
  if (target) sinks.set(slot, { target, options });
  else sinks.delete(slot);
  tracer.setSinks([...sinks.values()]);
  setActiveTracer(sinks.size > 0 ? tracer : null);
}
