/**
 * What `learn` adds to a turn: what the agent has learned goes into the system
 * prompt, and the answer is searched for something new. Loaded by the first turn
 * of an agent that has the option.
 */
import type { LearnManager } from '../../memory/learn';
import { Logger } from '../../utils/logger';
import { throwIfCancelled, untilAborted } from '../cancelled';
import type { LearnConfig } from './learn';
import { loadNodeOnly } from './node-only';

/** The learning of one agent, over all its runs. */
export interface Learning {
  config: LearnConfig;
  /** Whom the learnings belong to. Without it they are the agent's own. */
  userId?: string;
  /** The random name of an agent that was given none. What it learns under it is not found again. */
  generatedName?: string;
  manager?: LearnManager;
  opening?: Promise<LearnManager | undefined>;
  turnsSinceNudge: number;
  /** Tool calls of the runs that ended since the last turn began. */
  toolCalls: number;
}

let saidNameless = false;

/** The store behind `learn`, made once. `undefined` where it cannot be loaded: the agent then answers without it. */
export async function openLearning(learning: Learning, agentName: string): Promise<LearnManager | undefined> {
  return (learning.manager ??= await (learning.opening ??= makeManager(learning, agentName).catch((error) => {
    learning.opening = undefined; // the next turn tries again
    throw error;
  })));
}

async function makeManager({ config, userId, generatedName }: Learning, agentName: string): Promise<LearnManager | undefined> {
  let mod: typeof import('../../memory/learn');
  try {
    // It needs fs, os and path. An app bundled into one file does not contain it.
    mod = await loadNodeOnly('memory/learn/index');
  } catch (error) {
    await Logger.warn(`Agent ${agentName}: learn is off. ${(error as Error)?.message ?? error}`);
    return undefined;
  }
  const { mode, backend, storePath } = config;
  const nameless = agentName === generatedName;
  if (nameless && userId === undefined && mode !== 'disabled' && backend === 'file' && !storePath && !saidNameless) {
    saidNameless = true;
    await Logger.warnAlways('An agent without a `name` learns under a random one, so a later agent does not find it again. Give the agent a name, or its memory a userId.');
  }
  // Nothing is found again under a random name: where an option names the place, such agents share it.
  const shares = nameless && userId === undefined && (storePath || backend === 'sqlite');
  // `scope: 'global'` is one of Python's too; the manager reads it as text.
  return new mod.LearnManager(
    (shares ? { ...config, scope: 'shared' } : config) as unknown as ConstructorParameters<typeof mod.LearnManager>[0],
    userId,
    storePath ?? null,
    null,
    nameless && userId !== undefined ? undefined : agentName,
  );
}

/** What was learned so far, and now and then a reminder, for the system prompt of the turn that begins. */
export async function learnedSoFar(learning: Learning, agentName: string): Promise<string[]> {
  const { toolCalls } = learning;
  learning.toolCalls = 0;
  const manager = await openLearning(learning, agentName);
  if (!manager) return [];
  return [manager.toSystemPromptContext(), nudge(learning, toolCalls)].filter((text): text is string => Boolean(text));
}

/**
 * Python `_maybe_emit_nudge`: every `nudgeInterval` turns, and only when the agent
 * has done some work (`nudgeMinToolIters` tool calls). Python adds it after the
 * turn that did the work; here the next turn begins with it.
 */
function nudge(learning: Learning, toolCalls: number): string | undefined {
  const { nudgeInterval, nudgeMinToolIters } = learning.config;
  if (nudgeInterval <= 0 || ++learning.turnsSinceNudge < nudgeInterval) return undefined;
  learning.turnsSinceNudge = 0;
  if (toolCalls < nudgeMinToolIters) return undefined;
  return (
    '[System nudge] Review the recent conversation. If you discovered a ' +
    'non-trivial procedure or pattern, consider using available tools to ' +
    'persist this knowledge for future use. Skip if nothing noteworthy.'
  );
}

/**
 * Python `_process_auto_learning`: `agentic` stores what the turn taught, `propose`
 * queues it for a person to approve. It must never break the turn, so a failure is only logged,
 * and once `signal` aborts the turn does not wait for it.
 */
export async function captureLearnings(
  { manager, config }: Learning, agentName: string, prompt: string, response: string,
  ask: (prompt: string, model?: string, signal?: AbortSignal) => Promise<string>, signal?: AbortSignal,
): Promise<void> {
  if (!manager || (config.mode !== 'agentic' && config.mode !== 'propose')) return;
  try {
    await manager.processAutoLearning(
      [{ role: 'user', content: prompt }, { role: 'assistant', content: response }],
      async (extractionPrompt: string) => {
        throwIfCancelled(signal);
        return untilAborted(ask(extractionPrompt, config.llm, signal), signal);
      },
    );
  } catch (error) {
    await Logger.debug(`Agent ${agentName}: auto-learning extraction failed`, error);
  }
}
