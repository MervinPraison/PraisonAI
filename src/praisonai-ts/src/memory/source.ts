/**
 * What the `memory` option of an agent, a task or a team means.
 *
 * This file is on the Agent's graph, so it only decides. The stores behind a
 * file, SQLite, MongoDB or Chroma are loaded by `./backends` on first use.
 */
import { Memory, type MemoryConfig, type SearchResult } from './memory';

/** What an agent needs from a memory: `Memory`, `FileMemory` and your own store fit. */
export interface MemoryStoreLike {
  search(query: string, limit?: number): Promise<Array<{ entry: { content: string; role: string; metadata?: Record<string, any> }; score: number }>>;
  add(content: string, role: 'user' | 'assistant' | 'system', metadata?: Record<string, any>): Promise<unknown>;
}

/** Settings for the `memory` option. Python's snake_case names work too. */
export interface AgentMemoryConfig extends MemoryConfig {
  /**
   * Where memories are kept: `'file'`, `'sqlite'`, `'redis'` (REDIS_URL), `'postgres'` (DATABASE_URL),
   * `'mongodb'`, `'chroma'`, `'in_memory'` or a name given to `registerMemoryAdapter()`. Default, and for
   * a name without a backend: in memory, until the program ends.
   */
  backend?: string;
  /** Another name for `backend`. */
  provider?: string;
  /**
   * Whose memories these are. Only memories saved for this user are recalled, and the
   * default file or database gets the user's name.
   */
  userId?: string;
  /** Also save facts the user states (name, role, place, preferences) as their own entries. Default: false. */
  autoMemory?: boolean;
  /** Settings of the backend, such as `{ dbPath: './memory.db' }` or `{ connectionString: 'mongodb://...' }`. */
  config?: Record<string, unknown>;
}

/** After a failure, wait this long before the file or server is tried again: an agent must not stop at each turn. */
const RETRY_MS = 30_000;

/** A memory that is opened on first use, once, however many agents share it. */
export class MemorySource implements MemoryStoreLike {
  private opened?: Promise<MemoryStoreLike>;
  private failedAt?: number;

  constructor(private readonly load: () => Promise<MemoryStoreLike>) {}

  open(): Promise<MemoryStoreLike> {
    if (this.failedAt !== undefined && Date.now() - this.failedAt >= RETRY_MS) this.opened = this.failedAt = undefined;
    return (this.opened ??= this.load().catch((error) => {
      this.failedAt = Date.now();
      throw error;
    }));
  }

  async search(query: string, limit?: number): Promise<SearchResult[]> {
    return (await this.open()).search(query, limit) as Promise<SearchResult[]>;
  }

  async add(content: string, role: 'user' | 'assistant' | 'system', metadata?: Record<string, any>): Promise<unknown> {
    return (await this.open()).add(content, role, metadata);
  }
}

/** What {@link resolveMemory} makes of the option. */
export interface ResolvedMemory {
  /** The store, when it needs no file or server. */
  store?: MemoryStoreLike;
  /** Otherwise how to open it. */
  source?: MemorySource;
  userId?: string;
  autoMemory?: boolean;
  /** `memory: 'learn'`: memories in a file, and `learn: true`, as in Python. */
  learn?: boolean;
  /** Settings of Python's MemoryConfig that this package does not act on. */
  unused?: string[];
}

const SCHEMES: Record<string, string> = {
  sqlite: 'sqlite', mongodb: 'mongodb', 'mongodb+srv': 'mongodb', redis: 'redis', rediss: 'redis', upstash: 'redis',
  postgres: 'postgres', postgresql: 'postgres', neon: 'postgres',
};
/** Python's MemoryConfig fields that have another option on the JavaScript Agent. */
const ELSEWHERE = ['learn', 'history', 'history_limit', 'historyLimit', 'session_id', 'sessionId', 'db', 'auto_save', 'autoSave',
  'claude_memory', 'claudeMemory', 'prefetch', 'prefetch_limit', 'prefetchLimit', 'prefetch_token_budget', 'prefetchTokenBudget'];

const has = (value: object, ...methods: string[]): boolean =>
  methods.every((name) => typeof (value as Record<string, unknown>)[name] === 'function');

function backend(name: string, config: Record<string, unknown>, userId?: string): MemorySource {
  return new MemorySource(async () => (await import('./backends')).openMemoryBackend(name, config, userId));
}

/** Work out the `memory` option. An unknown backend name is reported when it is opened. */
export function resolveMemory(input: unknown): ResolvedMemory {
  if (input === undefined || input === null || input === false) return {};
  if (input === true) return { store: new Memory() };

  if (typeof input === 'string') {
    // Two letters or more, so that "C:\\data" stays a path.
    const scheme = /^(?:([a-z][a-z0-9+.-]+):\/\/|(sqlite):)/i.exec(input)?.slice(1).find(Boolean)?.toLowerCase();
    if (scheme) return { source: backend(SCHEMES[scheme] ?? scheme, { url: input }) };
    if (/[/\\]|\.jsonl?$/.test(input)) return { source: backend('file', { filePath: input }) };
    return named(input, {});
  }
  if (typeof input !== 'object') return {};

  // A tiered adapter (ChromaMemory, InMemoryAdapter): its own add() and search() have other shapes.
  if (has(input, 'storeLongTerm', 'searchLongTerm')) {
    return { source: new MemorySource(async () => new (await import('./backends')).TieredMemory(input as any)) };
  }
  if (has(input, 'search', 'add')) return { store: input as MemoryStoreLike };

  const settings = input as Record<string, any>;
  const userId = settings.userId ?? settings.user_id;
  const nested = settings.config && typeof settings.config === 'object' ? settings.config : {};
  const name = nested.provider ?? nested.backend ?? settings.provider ?? settings.backend;
  const resolved: ResolvedMemory = {
    autoMemory: Boolean(settings.autoMemory ?? settings.auto_memory),
    ...(userId === undefined ? {} : { userId: String(userId) }),
    unused: ELSEWHERE.filter((key) => settings[key] !== undefined && settings[key] !== false),
  };
  if (name === undefined || name === 'in_memory' || name === 'none') resolved.store = new Memory(input as MemoryConfig);
  else Object.assign(resolved, named(String(name), { ...settings, ...nested }, resolved.userId));
  return resolved;
}

/** The memory behind a name alone. */
function named(given: string, config: Record<string, unknown>, userId?: string): ResolvedMemory {
  const name = given.trim().toLowerCase();
  if (name === 'memory') return { store: new Memory(config as MemoryConfig) };
  if (name === 'learn') return { source: backend('file', config, userId), learn: true };
  return { source: backend(name, config, userId) };
}
