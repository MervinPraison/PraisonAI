/**
 * The shared memory an AgentTeam holds on behalf of its tasks.
 *
 * Python parity: `AgentTeam(memory=...)` builds one `Memory` for the whole team
 * and assigns it to every task that did not bring its own. The effect on a run
 * is in `_prepare_task_prompt`: retrieved memory is appended to the task prompt
 * (bare bullet lines, no section headers), and each finished task writes its
 * result back. This module is that effect, held by the team rather than pushed
 * into member agents -- an Agent's own `memory=` stays its own.
 */

import { Logger } from '../utils/logger';
import { Memory } from '../memory/memory';
import { MemorySource, resolveMemory, type AgentMemoryConfig } from '../memory/source';
import { notYetHonoured } from '../utils/parity-notice';
import type { MemoryProtocol } from '../memory/adapters';

/** The minimum a team memory store must do. Matches `Agent`'s memory contract. */
export interface TeamMemoryStore {
  search(query: string, limit?: number): Promise<Array<{ entry: { content: string; role: string; metadata?: Record<string, any> }; score: number }>>;
  add(content: string, role: 'user' | 'assistant' | 'system', metadata?: Record<string, any>): Promise<unknown>;
}

/** The value `AgentTeam({ memory })` accepts. */
export type TeamMemoryInput =
  | boolean
  | string
  | AgentMemoryConfig
  | TeamMemoryStore
  | MemoryProtocol
  | { userId?: string; user_id?: string; config?: AgentMemoryConfig; [key: string]: unknown };

/** What {@link resolveTeamMemory} works out from the `memory` option. */
export interface TeamMemorySettings {
  /** Python parity: AgentTeam.shared_memory. Undefined when memory is off. A file or database is opened on first use. */
  store?: TeamMemoryStore;
  /** Python parity: AgentTeam.user_id (default "praison"). */
  userId: string;
}

const isStore = (value: object): boolean =>
  ['search', 'searchLongTerm'].some((name) => typeof (value as Record<string, unknown>)[name] === 'function');

/**
 * Resolve `memory` into a shared store, mirroring what Python's resolver
 * accepts: `False`/`None` off, `True` on with defaults, a backend name, a
 * config, a memory instance, or a `MultiAgentMemoryConfig`-shaped object carrying `user_id`.
 */
export function resolveTeamMemory(value: unknown): TeamMemorySettings {
  const off: TeamMemorySettings = { userId: 'praison' };
  if (value === undefined || value === null || value === false) return off;
  if (typeof value !== 'object' && typeof value !== 'string' && value !== true) {
    notYetHonoured('AgentTeam', 'memory', `A ${typeof value} is not a memory config; pass true, a backend name, a config, a file path or a memory instance.`);
    return off;
  }

  const settings = value as Record<string, unknown>;
  const given = [settings.userId, settings.user_id].find((id) => typeof id === 'string' || typeof id === 'number');
  const owner = given === undefined ? off.userId : String(given);
  const { config } = settings;
  // Without a user, a backend gives the team a store of its own and says so, as it does for an agent. Python names
  // the store after the default user, so that all teams share it: a server for several customers would mix them.
  let inner: unknown = settings;
  // MultiAgentMemoryConfig: the store, or its settings, are in `config`.
  if (!(settings.backend ?? settings.provider) && config && typeof config === 'object') {
    inner = isStore(config) ? config : { ...(given === undefined ? {} : { userId: owner }), ...config };
  }
  const { store, source, learn } = resolveMemory(inner);
  if (learn) notYetHonoured('AgentTeam', 'memory', "'learn' keeps the team's memories in a file. For learning, pass `learn` to the agents.");
  return { store: store ?? source, userId: owner };
}

/**
 * The team's shared memory: recall before a task, remember after it.
 *
 * Created only when `memory` is truthy, so a team without it does no work and
 * allocates no store.
 */
export class TeamMemory {
  private store?: TeamMemoryStore;
  /** Python parity: AgentTeam.user_id. */
  readonly userId: string;

  constructor(settings: TeamMemorySettings) {
    this.store = settings.store;
    this.userId = settings.userId;
  }

  /** The underlying store (Python parity: `team.shared_memory`). A file or database is itself from its first use on. */
  getStore(): TeamMemoryStore | undefined {
    return this.store;
  }

  private async opened(): Promise<TeamMemoryStore> {
    if (this.store instanceof MemorySource) this.store = await this.store.open();
    return this.store!;
  }

  /**
   * Memory relevant to `prompt`, formatted the way Python appends it to a task
   * prompt: bare bullet lines, no section header. Empty string when nothing is
   * recalled, so the caller can leave the prompt untouched.
   */
  async recall(prompt: string, limit: number = 3): Promise<string> {
    if (!this.store) return '';
    try {
      const store = await this.opened();
      // Search wide, then keep only this team's own entries. A store shared
      // across teams/users tags each write with its userId (see `remember`);
      // untagged entries predate scoping and stay visible. Without this filter
      // a reused store leaks one user's memories into another's prompt.
      const { recallFor } = await import('./features/recall');
      return await recallFor(store, prompt, limit, (text) => `• ${text}`, ({ metadata }) => this.ownedByTeam(metadata));
    } catch (error) {
      await Logger.warn('Team memory recall failed:', error);
      return '';
    }
  }

  /** An entry belongs to this team when its userId matches, or it carries none. */
  private ownedByTeam(metadata?: Record<string, any>): boolean {
    const owner = metadata?.userId ?? metadata?.user_id;
    return owner === undefined || owner === null || owner === this.userId;
  }

  /**
   * Write a finished task back to the shared store.
   *
   * @param again - it was finished before a `durable` run was cut off. Only a store that ended with the program lacks it.
   */
  async remember(prompt: string, result: string, taskName: string, again = false): Promise<void> {
    if (!this.store) return;
    try {
      const store = await this.opened();
      // Both: a task that has several turns may be asked the same in each.
      const has = (text: string) => !(store instanceof Memory) || store.getAll().some(({ content, metadata }) => content === text && metadata?.task === taskName);
      if (again && has(prompt) && has(result)) return;
      await store.add(prompt, 'user', { task: taskName, userId: this.userId });
      if (result) await store.add(result, 'assistant', { task: taskName, userId: this.userId });
    } catch (error) {
      await Logger.warn('Team memory write failed:', error);
    }
  }
}

/** Build the team's shared memory, or undefined when `memory` is off. */
export function createTeamMemory(value: unknown): { memory?: TeamMemory; userId: string } {
  const settings = resolveTeamMemory(value);
  if (!settings.store) return { userId: settings.userId };
  return { memory: new TeamMemory(settings), userId: settings.userId };
}
