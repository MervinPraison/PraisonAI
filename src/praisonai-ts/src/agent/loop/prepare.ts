/**
 * What happens before the first model call of a run: the options of the call and
 * those of the agent become one `PreparedTurn`. An optional part (memory,
 * knowledge, learning, planning, tool search) is loaded by the first turn of an
 * agent that has it; without any, a turn passes them by.
 */
import type { DurableRun } from './durable';
import type { TypedOutput } from './typed-output';
import type { AgentTools } from '../../tools/agent-tools';
import type { Plan } from '../../planning';
import type { ToolSearchConfig } from '../../config';
import { Logger } from '../../utils/logger';
import { notYetHonoured, unhonouredFor } from '../../utils/parity-notice';
import { hasAnyHook, startHooks, type HookedAgent } from '../features/agent-hooks';
import type { AgentMemory } from '../features/agent-memory';
import type { DoomLoopTracker } from '../features/autonomy';
import { buildMultimodalPrompt, resolveTaskContext, withTaskContext, type PromptPart, type TaskContext } from '../features/chat-options';
import type { ResolvedKnowledge } from '../features/knowledge-input';
import type { Learning } from '../features/learning';
import type { ReflectionRound } from '../features/reflection';
import { RepeatGuard } from '../features/step-limit';
import { promptInTemplate, type TemplateConfig } from '../features/templates';
import type { ToolSearchAssembly } from '../features/tool-search';
import { TurnTranscript } from '../features/turn-transcript';
import type { ProjectInstructions } from '../project-instructions';
import { runScopeOf, runStepOf, type RunScope } from '../run-scope';
import type { AgentChatOptions, StopReason } from '../simple';
import type { LoopToolChoice, ModelReply, ModelRequest } from './types';

/** Options resolved for one turn (agent defaults merged with per-call options), and what the turn keeps of itself. */
export interface PreparedTurn {
  /** The prompt actually sent (after {{previous}}, hooks and planning). */
  prompt: string;
  /** The caller's prompt, as recorded in memory/context/hooks. */
  userPrompt: string;
  extraSystem: string[];
  temperature: number | undefined;
  tools?: any[];
  /** What runs each tool: the agent's own, and in front of them those given for this call. */
  functions: Record<string, Function>;
  streaming: boolean;
  outputSchema?: Record<string, any>;
  /** See `RunStep.ownWords`. */
  ownWords?: boolean;
  /** What the answer is checked against. */
  answerSchema?: Record<string, any> | TypedOutput;
  /** Given when the caller wants to see the answer to `outputSchema` while it is written. */
  watchObject?: ModelRequest['watchObject'];
  /** The token limit cut the answer off, and asking for the rest failed. */
  restMissing?: boolean;
  /** The provider has checked the answer already. */
  answerFits?: boolean;
  /** Reflection had the answer written again, maybe in the same words. */
  rewritten?: boolean;
  /** The provider has read the answer as JSON and found a string. */
  answerDecoded?: boolean;
  toolChoice?: LoopToolChoice;
  seed?: number;
  /**
   * The user message actually sent. A plain string normally; an OpenAI
   * multimodal `content` array when the call carried `attachments`
   * (Python `_build_multimodal_prompt`). `prompt` stays the text, because
   * that -- and only that -- is what goes into history.
   */
  promptContent: string | PromptPart[];
  /** Python `task_name`/`task_description`/`task_id` for this turn. */
  task?: TaskContext;
  /**
   * The tool-search decision for this turn: which tools were sent, and which
   * were held back behind the bridge. `undefined` when `toolSearch` is off.
   */
  toolSearch?: ToolSearchAssembly;
  /** The turn's messages, kept across retries so that no tool runs twice. */
  transcript: TurnTranscript;
  /** The caller's scope, when the run is not part of the agent's own conversation. */
  scope?: RunScope;
  /** Tool names used in this run (the skill review's input). */
  toolsUsed: string[];
  /** Tool calls the model asked for in this run (the learning nudge's input). */
  toolCalls: number;
  /** What the model said about its answer, with `reflection`; published as `lastReflections`. */
  reflections: ReflectionRound[];
  /** Notices when the model repeats one call without getting further. */
  repeats: RepeatGuard;
  /** The same for `autonomy`, which notices it sooner. */
  doomLoop?: DoomLoopTracker;
  /** The agent whose turn it is, also while a stand-in asks a fallback model. */
  owner: object;
  /** The same object in every turn of a run that takes several. */
  run?: object;
  /** Writes down what the turn does, with `durable`. */
  durable?: DurableRun;
  /** How this run ended; published as `lastStopReason`. */
  stopReason: StopReason | null;
  /** Given when somebody wants to know every reply of the model. */
  replies?: ModelReply[];
  /** Given when the answer is printed: prints one that was not streamed. */
  print?(answer: string): void;
}

/** What a turn takes from its agent. */
export interface PrepareHost {
  agent: HookedAgent;
  knowledge?: ResolvedKnowledge;
  memory?: AgentMemory;
  learning?: Learning;
  templates?: TemplateConfig;
  toolSearch?: ToolSearchConfig;
  doomLoop?: DoomLoopTracker;
  /** Whether requests can carry the `seed` of a call. */
  sendsSeed: boolean;
  /** Hears what the turn is about before any hook runs. */
  begin(task: TaskContext | undefined): void;
  /** Loads, once, what the agent was given and every turn needs. */
  ready(): Promise<void> | undefined;
  /** Known once it is ready. */
  projectInstructions(): ProjectInstructions | null | undefined;
  /** Only with `planning`. */
  draftPlan?(prompt: string, signal?: AbortSignal): Promise<Plan>;
  /** The agent's own settings, asked for once it is ready. */
  defaults(): { temperature: number | undefined; streaming: boolean; tools?: any[]; functions: Record<string, Function>; history: readonly any[] };
  /** The definitions of tools given for this call; what runs them goes into `functions`. */
  define(tools: AgentTools, functions: Record<string, Function>): any[];
  schemasOf(options: AgentChatOptions): Pick<PreparedTurn, 'outputSchema' | 'answerSchema' | 'watchObject'>;
}

// Loaded with the first turn that needs them, and kept: `import()` of a loaded module still costs a few microseconds.
let knowing: typeof import('../features/knowledge-search') | undefined;
let remembering: typeof import('../features/agent-memory') | undefined;
let learning: typeof import('../features/learning') | undefined;

export async function prepareTurn(
  host: PrepareHost, prompt: string, previousResult: string | undefined, options: AgentChatOptions | undefined, signal: AbortSignal | undefined,
): Promise<PreparedTurn> {
  const { agent } = host;
  const opts = options ?? {};
  if (previousResult) prompt = prompt.replace('{{previous}}', () => previousResult);
  sayWhatIsNotHonoured(opts, host.sendsSeed);

  const userPrompt = prompt;
  // Python parity (`chat_mixin.py`): task_name/task_description/task_id are metadata
  // for the whole turn. Hooks are this SDK's observers, so they travel with those.
  const task = resolveTaskContext(opts);
  host.begin(task);
  if (hasAnyHook(agent.getHooks(), 'agent_start')) prompt = await startHooks(agent, prompt, withTaskContext({}, task));

  const extraSystem: string[] = [];
  const loading = host.ready();
  if (loading) await loading;
  const instructions = host.projectInstructions();
  if (instructions?.forFilesIn) {
    const said = [...(runScopeOf(opts)?.history ?? host.defaults().history).map((m: any) => m.content), prompt];
    const forFiles = instructions.forFilesIn(said.filter((text) => typeof text === 'string').join('\n'));
    if (forFiles) extraSystem.push(forFiles);
  }
  if (!opts.skipRetrieval && (host.knowledge || host.memory)) extraSystem.push(...await retrieveFor(host, prompt, signal));
  if (host.learning) {
    learning ??= await import('../features/learning');
    extraSystem.push(...await learning.learnedSoFar(host.learning, agent.name));
  }
  if (host.draftPlan && !runStepOf(options)?.planned) prompt = withPlan(prompt, await host.draftPlan(prompt, signal));
  prompt = promptInTemplate(host.templates, prompt);

  const own = host.defaults();
  // Turns that overlap may each bring a tool of the same name.
  const functions: Record<string, Function> = opts.tools ? Object.create(own.functions) : own.functions;
  const requested = opts.tools ? host.define(opts.tools, functions) : own.tools;
  // Progressive disclosure: a large deferrable tool list is replaced by the
  // three bridge tools, and the model searches for what it needs.
  const toolSearch = host.toolSearch && (await import('../features/tool-search')).assembleToolDefs(requested, host.toolSearch);
  const offered = toolSearch?.bridgeMode ? toolSearch.tools : requested;

  // Attachments are ephemeral: the multimodal content is sent, the plain
  // text is what history, memory and the context manager keep.
  const promptContent = opts.attachments?.length
    ? await buildMultimodalPrompt(prompt, opts.attachments, {
      onWarning: (message) => { void Logger.warn(`Agent ${agent.name}: ${message}`); },
    })
    : prompt;

  return {
    prompt,
    userPrompt,
    extraSystem,
    temperature: opts.temperature ?? own.temperature,
    // Providers refuse an empty tools list: no tools means no list.
    tools: offered?.length ? offered : undefined,
    functions,
    // Python (`llm/llm.py`): "If reasoning_steps is True, do a single
    // non-streaming call" -- a reasoning answer is only readable whole, so the
    // flag overrides both the agent default and a per-call `stream: true`.
    streaming: opts.reasoningSteps !== true && (opts.stream ?? own.streaming),
    // Only the answer of a run of several turns has to fit.
    ...(!runStepOf(options)?.draft && host.schemasOf(opts)),
    ownWords: runStepOf(options)?.ownWords,
    toolChoice: toolChoiceOf(opts.toolChoice),
    seed: opts.seed,
    promptContent,
    task,
    toolSearch,
    transcript: new TurnTranscript(),
    scope: runScopeOf(options),
    toolsUsed: [],
    toolCalls: 0,
    reflections: [],
    repeats: new RepeatGuard(),
    // A new turn is a new task: no actions yet, but the escalation count goes
    // on, so an agent that loops twice does not get the gentlest advice again.
    doomLoop: host.doomLoop?.forTurn(),
    owner: agent,
    run: runStepOf(options)?.run,
    stopReason: null,
  };
}

/** What the knowledge and the memory hold about `prompt`, for the system prompt. */
export async function retrieveFor(
  { knowledge, memory, agent }: Pick<PrepareHost, 'knowledge' | 'memory' | 'agent'>, prompt: string, signal?: AbortSignal,
): Promise<string[]> {
  const found: string[] = [];
  if (knowledge && knowledge.store.autoRetrieve !== false) {
    knowing ??= await import('../features/knowledge-search');
    const known = await knowing.retrieveKnowledge(knowledge, prompt, signal);
    if (known) found.push(`Relevant knowledge:\n${known}`);
  }
  if (memory) {
    remembering ??= await import('../features/agent-memory');
    const memories = await remembering.recallMemory(memory, agent.name, prompt);
    if (memories) found.push(`Relevant memories:\n${memories}`);
  }
  return found;
}

/** One turn that follows a plan. `start()` runs every step in a turn of its own instead. */
function withPlan(prompt: string, { steps }: Plan): string {
  if (steps.length === 0) return prompt;
  return `${prompt}\n\nFollow this plan:\n${steps.map((step, i) => `${i + 1}. ${step.description}`).join('\n')}`;
}

function sayWhatIsNotHonoured(options: AgentChatOptions, sendsSeed: boolean): void {
  // The ledger in utils/parity-notice.ts is the single list; see it for why.
  for (const name of unhonouredFor('Agent.chat')) {
    const value = (options as Record<string, unknown>)[name];
    if (value !== undefined && value !== false) notYetHonoured('Agent.chat', name);
  }
  if (options.seed !== undefined && !sendsSeed) {
    notYetHonoured('Agent.chat', 'seed', 'No fetch implementation is available to carry it.');
  }
}

function toolChoiceOf(choice: string | undefined): LoopToolChoice | undefined {
  if (choice === undefined || choice === 'auto' || choice === 'none' || choice === 'required') return choice;
  return { type: 'function', function: { name: choice } };
}
