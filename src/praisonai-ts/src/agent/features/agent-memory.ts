/** What `memory` does in a turn of an Agent: recall before it, remember after it. Loaded by the first turn that has one. */
import type { MemorySource, MemoryStoreLike } from '../../memory/source';
import { Logger } from '../../utils/logger';
import { recallFor } from './recall';

export interface AgentMemory {
  /** The store, once it is open. */
  store?: MemoryStoreLike;
  /** How to open it. */
  source?: MemorySource;
  userId?: string;
  autoMemory?: boolean;
  /** Why it could not be opened, as it was said last. */
  problem?: string;
}

/** The store, opened if need be. One that cannot be opened is reported once, and the turn goes on without it. */
export async function openMemory(memory: AgentMemory, agentName: string): Promise<MemoryStoreLike | undefined> {
  if (memory.store || !memory.source) return memory.store;
  try {
    memory.store = await memory.source.open();
    memory.problem = undefined;
  } catch (error) {
    const problem = (error as Error)?.message ?? String(error);
    if (problem !== memory.problem) await Logger.warnAlways(`Agent ${agentName} works without its memory: ${problem}`);
    memory.problem = problem;
  }
  return memory.store;
}

/** What the memory holds about `prompt`, one line each; '' for nothing. */
export async function recallMemory(memory: AgentMemory, agentName: string, prompt: string): Promise<string> {
  const store = await openMemory(memory, agentName);
  if (!store) return '';
  const { userId } = memory;
  try {
    return await recallFor(store, prompt, undefined, undefined, userId === undefined ? undefined : ({ metadata }) => metadata?.user_id === userId);
  } catch (error) {
    await Logger.warn('Memory recall failed:', error);
    return '';
  }
}

export async function rememberTurn(memory: AgentMemory, agentName: string, sessionId: string, prompt: string, response: string): Promise<void> {
  const store = await openMemory(memory, agentName);
  if (!store) return;
  const about = { agent: agentName, sessionId, ...(memory.userId !== undefined && { user_id: memory.userId }) };
  try {
    await store.add(prompt, 'user', about);
    await store.add(response, 'assistant', about);
    if (memory.autoMemory) await (await import('../../memory/facts')).rememberFacts(store, prompt, about);
  } catch (error) {
    await Logger.warn('Memory write failed:', error);
  }
}
