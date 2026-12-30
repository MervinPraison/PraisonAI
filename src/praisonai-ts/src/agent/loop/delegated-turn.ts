/**
 * A turn that does not run here: a managed backend (`backend`, `runOn`) or a `runtime` makes the
 * model calls and runs the tools. Loaded by the first turn of an agent that has one of them.
 */
import { cancelledOr } from '../../llm/answer-outcome';
import { jsonSchemaOf } from '../../schema/to-json-schema';
import { setHidden } from '../../utils/hidden';
import { randomUUID } from '../../utils/uuid';
import { startHooks } from '../features/agent-hooks';
import { ensureSharedBudget, noteUncounted } from '../features/budget';
import { resolveTaskContext, typedOutputOf, withTaskContext } from '../features/chat-options';
import { delegateToBackend, type BackendDelegationOptions, type ManagedBackendLike } from '../features/placement';
import { DEFAULT_RUNTIME_ID, runTurnOnRuntime, type ResolvedAgentRuntime } from '../features/runtime';
import { promptInTemplate } from '../features/templates';
import type { AgentChatOptions } from '../options';
import { runScopeOf } from '../run-scope';
import type { Agent, AgentEvent } from '../simple';
import { retrieveFor } from './prepare';
import type { TurnNotes } from './record';
import { runToolCalls, toolFunction, toolRunsAlone, type ToolTurn } from './tool-calls';
import type { RunToolCall } from './types';

export interface DelegatedTurn {
  prompt: string;
  previousResult?: string;
  onToken?: (token: string) => void;
  onEvent?: (event: AgentEvent) => void;
  signal?: AbortSignal;
  options?: AgentChatOptions;
  /** Hears how the turn ended, when the runtime says so. */
  notes?: Pick<TurnNotes, 'stopReason'>;
}

/**
 * Hand the turn to the managed backend (Python `execution_mixin.py::_delegate_to_backend`). Every
 * per-call option the caller passed -- `config` included -- is forwarded verbatim, because the
 * backend, not this process, decides what to do with them. Beyond Python, its answer passes the
 * same checks as one made here. An answer that fails is not asked for again.
 */
export async function turnOnBackend(agent: Agent, backend: ManagedBackendLike, turn: DelegatedTurn): Promise<string> {
  const { prompt, previousResult, onToken, signal, options: opts = {} } = turn;
  ensureSharedBudget();
  const task = agent['_taskContext'] = resolveTaskContext(opts);
  const asked = await startHooks(agent, prompt, withTaskContext({}, task));
  const delegation: BackendDelegationOptions = {
    temperature: opts.temperature ?? agent['defaultTemperature'],
    tools: opts.tools,
    outputJson: typedOutputOf(opts)?.json ?? opts.outputJson ?? (opts.outputPydantic ? undefined : jsonSchemaOf(agent['outputSchema'])),
    outputPydantic: opts.outputPydantic,
    reasoningSteps: opts.reasoningSteps,
    stream: opts.reasoningSteps === true ? false : (opts.stream ?? agent['streamEnabled']),
    taskName: opts.taskName,
    taskDescription: opts.taskDescription,
    taskId: opts.taskId,
    config: opts.config,
    forceRetrieval: opts.forceRetrieval,
    skipRetrieval: opts.skipRetrieval,
    attachments: opts.attachments,
    toolChoice: opts.toolChoice,
    ...(signal && { signal }),
  };
  try {
    ensureSharedBudget(); // a hook may have asked an agent
    const response = await delegateToBackend(backend, withPrevious(asked, previousResult), delegation, onToken);
    noteUncounted(`the backend of ${agent.name}`);
    if (signal?.aborted) throw cancelledOr(undefined, signal, response);
    const { answerSchema } = agent['schemasOf'](opts);
    const answer = answerSchema ? await agent['fitAnswer']({ answerSchema, stopReason: null }, response) : response;
    // Who listens to the stream has seen the text before it is checked, as in the built-in loop.
    return await agent['finishTurn'](prompt, answer, { task, toolsUsed: [] }, signal, typedOutputOf(opts));
  } catch (error) {
    throw cancelledOr(agent['notAskedAgain'](error), signal);
  }
}

/** Hand the turn to the runtime (Python `_chat_via_runtime`). Its answer passes the same checks as one made here. */
export async function turnOnRuntime(agent: Agent, resolved: ResolvedAgentRuntime, turn: DelegatedTurn): Promise<string> {
  const { previousResult, onToken, signal, options: opts = {}, notes = {} } = turn;
  ensureSharedBudget();
  const prompt = withPrevious(turn.prompt, previousResult);
  const task = agent['_taskContext'] = resolveTaskContext(opts);
  const asked = await startHooks(agent, prompt, withTaskContext({}, task));
  try {
    await agent['ensureAuthCredentials']();
    if (agent['_instructionFiles']) await agent['ensureProjectInstructions'](); // says that they are not read here
    await agent['ensureSkills']();
    await agent['loadConfiguredTools']();
    const { outputSchema, answerSchema } = agent['schemasOf'](opts);
    const maxTokens = agent['defaultMaxTokens'];
    const found = opts.skipRetrieval ? [] : await retrieveFor({ agent, knowledge: agent['_knowledgeInput'], memory: agent['_memorySource'] }, asked, signal);
    ensureSharedBudget(); // a hook may have asked an agent
    const response = await runTurnOnRuntime(resolved, promptInTemplate(agent['_templates'], asked), {
      temperature: agent['defaultTemperature'],
      ...(maxTokens !== undefined && { maxTokens }),
      ...resolved.config.configOverrides,
      ...(opts.temperature !== undefined && { temperature: opts.temperature }),
      agentConfig: setHidden({}, {
        model: agent['_modelInput'], llm: agent['_llmConfig'], apiKey: agent['_apiKey'], baseURL: agent['_baseURL'],
        fetch: agent['attributedFetch'](), reasoningEffort: agent['reasoningEffort'], stream: opts.stream ?? agent['streamEnabled'],
        outputContinuation: agent['outputContinuation'],
        name: agent.name, runId: agent['runId'], // for its errors and its log
      }),
      systemPrompt: agent['systemMessages'](found)[0]?.content ?? null,
      modelRef: agent['llm'],
      tools: toolsFor(agent, asked, turn),
      ...(opts.toolChoice !== undefined && { toolChoice: opts.toolChoice }),
      ...(outputSchema && { outputJson: outputSchema }),
      ...(opts.seed !== undefined && { seed: opts.seed }),
      ...(opts.attachments?.length && { attachments: opts.attachments }),
      taskName: opts.taskName,
      taskDescription: opts.taskDescription,
      taskId: opts.taskId,
      config: opts.config,
      ...(signal && { signal }),
    }, notes);
    // The built-in runtime asks through an agent, which counts.
    if (resolved.runtime.runtimeName !== DEFAULT_RUNTIME_ID) noteUncounted(`the runtime of ${agent.name}`);
    if (signal?.aborted) throw cancelledOr(undefined, signal, response);
    const answer = answerSchema ? await agent['fitAnswer']({ answerSchema, stopReason: notes.stopReason ?? null }, response) : response;
    const final = await agent['finishTurn'](prompt, answer, { task, toolsUsed: [] }, signal, typedOutputOf(opts));
    // A runtime answers in one piece, so a streaming caller still gets its text rather than nothing at all.
    if (final) onToken?.(final);
    return final;
  } catch (error) {
    throw cancelledOr(agent['notAskedAgain'](error), signal);
  }
}

const withPrevious = (prompt: string, previous?: string): string =>
  (previous ? prompt.replace('{{previous}}', () => previous) : prompt);

/**
 * This turn's tools, each with an `execute(args)` for the runtime to call. It runs the tool here, past
 * the same hooks and approval as in the built-in loop, and throws when the tool failed or was refused.
 */
function toolsFor(agent: Agent, prompt: string, { signal, onEvent, options }: DelegatedTurn): any[] | undefined {
  const own = agent['toolFunctions'];
  const functions: Record<string, Function> = options?.tools ? Object.create(own) : own;
  const definitions: any[] | undefined = options?.tools ? agent['processToolInputs'](options.tools, [], functions) : agent['tools'];
  const host = agent['hostOfToolCalls']();
  const turn: ToolTurn = { functions, scope: runScopeOf(options), prompt };
  return definitions?.map((definition) => {
    const name = definition.function?.name;
    // Without a function here it is a tool that the provider runs.
    if (!name || !toolFunction(host, name, turn)) return definition;
    const execute = async (args: unknown, context?: { toolCallId?: string; signal?: AbortSignal }) => {
      const call = { id: context?.toolCallId ?? randomUUID(), function: { name, arguments: JSON.stringify(args ?? {}) } };
      const record: RunToolCall[] = [];
      await runToolCalls(host, [call], { turn, signal: context?.signal ?? signal, onEvent, record });
      const [{ ok, output }] = record;
      if (!ok) throw new Error(output.replace(/^Error: /, ''));
      return output;
    };
    // People are asked one question at a time.
    const alone = host.approval || host.config?.parallel === false || toolRunsAlone(host, name, turn);
    return { ...definition, ...(alone && { parallel: false }), execute };
  });
}
