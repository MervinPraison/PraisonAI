/**
 * The stores behind `memory: 'sqlite'`, `{ backend: 'chroma' }` and the like.
 * Loaded on the first turn of an agent that names one.
 */
import { getMemoryAdapter, listMemoryAdapters, resolveMemoryAdapterName, type MemoryProtocol, type MemoryRecord } from './adapters';
import { loadNodeOnly } from '../agent/features/node-only';
import { FileMemory } from './file-memory';
import { Logger } from '../utils/logger';
import { MissingPackageError } from '../utils/optional-import';
import { randomUUID } from '../utils/uuid';
import { Memory, type MemoryEntry, type SearchResult } from './memory';
import type { MemoryStoreLike } from './source';

/** `_<user>` for a file name. As in Python, a user id must not reach another folder. */
function suffixOf(userId: string): string {
  if (/\.\.|[/\\\0]/.test(userId)) throw new Error('memory userId must not contain path separators or parent references');
  return userId.trim().replace(/[^\p{L}\p{N}_.-]/gu, '_');
}

/** Why a name has no memory behind it, now or after waiting. */
class NoBackend extends Error {}

/**
 * Open the memory an agent named. Where there is none, for lack of a backend, an
 * address or a package, the agent remembers until the program ends, and is told so.
 */
export async function openMemoryBackend(name: string, config: Record<string, any>, userId?: string): Promise<MemoryStoreLike> {
  try {
    const store = await openBackend(name, config, userId);
    if (config.hooks) void Logger.warnAlways(`Agent memory "${name}" runs no hooks: only a memory in the program does.`);
    return store;
  } catch (error) {
    if (!(error instanceof NoBackend || error instanceof MissingPackageError)) throw error;
    await Logger.warnAlways(`Agent memory "${name}" lasts only until the program ends. ${error.message}`);
    return new Memory(config);
  }
}

/**
 * Without a user id and a place of its own, the store gets a name that no other
 * agent has, as in Python: two people's memories must not end up in one file.
 */
async function openBackend(name: string, config: Record<string, any>, userId?: string): Promise<MemoryStoreLike> {
  const owner = (what: string): string => {
    if (userId) return suffixOf(userId);
    const made = `agent-${randomUUID().replace(/-/g, '').slice(0, 12)}`;
    void Logger.warn(`Agent memory "${name}" has no userId, so it uses ${what} of its own (${made}). Pass { backend: '${name}', userId } to find these memories again.`);
    return made;
  };
  const path = await import('path');
  const folder = path.join(process.cwd(), '.praisonai');

  if (name === 'file') {
    const filePath = config.filePath ?? config.storePath ?? path.join(folder, 'memory', `${owner('a file')}.jsonl`);
    if (await isSqliteFile(filePath)) return openBackend('sqlite', { ...config, dbPath: filePath }, userId);
    const store = new FileMemory({ ...config, filePath });
    await store.initialize();
    return store;
  }

  const adapterName = resolveMemoryAdapterName(name);
  if (!adapterName && name !== 'redis' && name !== 'postgres') {
    throw new NoBackend(`There is no memory backend of that name. Available: ${available()}. ` +
      'Add your own with registerMemoryAdapter(), or pass any object with search() and add().');
  }

  if (config.maxEntries !== undefined) void Logger.warn(`Agent memory "${name}" has no limit: maxEntries is not used.`);
  const byMeaning = adapterName === 'chroma' || (adapterName === 'mongodb' && (config.useVectorSearch ?? config.use_vector_search));
  if (config.embeddingProvider && !byMeaning) {
    void Logger.warn(`Agent memory "${name}" is searched by words: embeddingProvider is not used.${adapterName === 'mongodb' ? ' Set useVectorSearch: true in config.' : ' Use "chroma" to search by meaning.'}`);
  }

  if (!adapterName) {
    // Not in a bundle: a page cannot reach these servers.
    const { DbMemoryAdapter, openServer } = await loadNodeOnly<typeof import('./db-memory')>('memory/db-memory')
      .catch((error) => { throw new NoBackend(error.message); });
    const server = await openServer(name as 'redis' | 'postgres', config);
    if (typeof server === 'string') throw new NoBackend(server);
    const adapter = new DbMemoryAdapter(server, userId ?? owner('entries'));
    await adapter.connect();
    return new TieredMemory(adapter, userId);
  }

  let settings = config;
  if (adapterName === 'sqlite') {
    const file = config.dbPath ?? config.db_path ?? (config.url === undefined ? undefined : sqliteFile(config.url));
    let short = config.shortDb ?? config.short_db ?? file;
    let long = config.longDb ?? config.long_db ?? file;
    if (short === undefined || long === undefined) {
      const mine = owner('a database');
      short ??= path.join(folder, `short_term_${mine}.db`);
      long ??= path.join(folder, `long_term_${mine}.db`);
    }
    settings = { ...config, shortDb: short, longDb: long };
  } else if (adapterName === 'chroma' && (config.collectionName ?? config.collection_name) === undefined) {
    settings = { ...config, collectionName: `memory_${owner('a collection')}`.replace(/[^a-zA-Z0-9._-]/g, '_') };
  }

  // connect() below says which package is missing.
  if (adapterName === 'sqlite' || adapterName === 'mongodb') settings = { ...settings, assumeInstalled: true };
  const adapter = getMemoryAdapter(adapterName, settings);
  if (!adapter) throw new NoBackend(`It has no JavaScript adapter. Available: ${available()}. Add your own with registerMemoryAdapter().`);
  await adapter.connect?.();
  return new TieredMemory(adapter, userId);
}

/** The names that work here. Python's `mem0` and `dakera` are registered, but have no adapter. */
function available(): string {
  return ['file', 'redis', 'postgres', ...listMemoryAdapters().filter((name) => name !== 'mem0' && name !== 'dakera')].join(', ');
}

/** `sqlite:///abs.db`, `sqlite://rel.db` and `sqlite:rel.db`; a path as it is. Same rule as `db()`. */
function sqliteFile(url: string): string {
  return url.replace(/^sqlite:(\/\/)?/i, '') || ':memory:';
}

/** `memory: './app.db'`, where `app.db` is a database already: lines of text behind it would be overwritten. */
async function isSqliteFile(file: string): Promise<boolean> {
  const { open } = await import('fs/promises');
  const handle = await open(file, 'r').catch(() => undefined);
  if (!handle) return false;
  try {
    return (await handle.read(Buffer.alloc(15), 0, 15, 0)).buffer.toString('latin1') === 'SQLite format 3';
  } finally {
    await handle.close();
  }
}

/** A short and long term adapter as the memory of an agent. */
export class TieredMemory implements MemoryStoreLike, MemoryProtocol {
  constructor(readonly adapter: MemoryProtocol & { sharedTiers?: boolean }, readonly userId?: string) {}

  /** Save one message of a turn: for this conversation, and to find in a later one. */
  async add(content: string, role: 'user' | 'assistant' | 'system', metadata: Record<string, any> = {}): Promise<MemoryEntry> {
    const saved = { role, ...metadata };
    const id = await this.storeLongTerm(content, saved);
    if (!this.adapter.sharedTiers) await this.storeShortTerm(content, saved);
    return { id, content, role, timestamp: Date.now(), metadata: this.owned(saved) };
  }

  /** The best of both tiers. One tier that fails does not hide the other. */
  async search(query: string, limit: number = 5): Promise<SearchResult[]> {
    const tiers = this.adapter.sharedTiers ? [this.searchLongTerm(query, limit)] : [this.searchLongTerm(query, limit), this.searchShortTerm(query, limit)];
    const results = await Promise.allSettled(tiers);
    if (results.every(({ status }) => status === 'rejected')) throw (results[0] as PromiseRejectedResult).reason;
    const found = new Map<string, SearchResult>();
    for (const result of results) {
      for (const record of result.status === 'fulfilled' ? result.value : []) {
        const hit = toResult(record);
        const key = `${hit.entry.role}\n${hit.entry.content}`;
        if (!found.has(key)) found.set(key, hit);
      }
    }
    return [...found.values()].sort((a, b) => b.score - a.score).slice(0, limit);
  }

  async storeShortTerm(text: string, metadata?: Record<string, unknown> | null): Promise<string> {
    return this.adapter.storeShortTerm(text, this.owned(metadata));
  }

  async storeLongTerm(text: string, metadata?: Record<string, unknown> | null): Promise<string> {
    return this.adapter.storeLongTerm(text, this.owned(metadata));
  }

  async searchShortTerm(query: string, limit: number = 5): Promise<MemoryRecord[]> {
    return this.mine(await this.adapter.searchShortTerm(query, limit, this.scope()));
  }

  async searchLongTerm(query: string, limit: number = 5): Promise<MemoryRecord[]> {
    return this.mine(await this.adapter.searchLongTerm(query, limit, this.scope()));
  }

  async getAllMemories(): Promise<MemoryRecord[]> {
    return this.mine(await this.adapter.getAllMemories(this.scope()));
  }

  private scope(): Record<string, unknown> {
    return this.userId === undefined ? {} : { userId: this.userId };
  }

  private owned(metadata?: Record<string, unknown> | null): Record<string, unknown> {
    const kept = Object.entries(metadata ?? {}).filter(([, value]) => value !== undefined);
    return { ...(this.userId === undefined ? {} : { user_id: this.userId }), ...Object.fromEntries(kept) };
  }

  /** An adapter of your own may not know about users. */
  private mine(records: MemoryRecord[]): MemoryRecord[] {
    return this.userId === undefined ? records : records.filter(({ metadata }) => String(metadata?.user_id) === this.userId);
  }
}

function toResult({ id, text, metadata, score }: MemoryRecord): SearchResult {
  const role = metadata?.role;
  return {
    entry: { id, content: text, role: role === 'assistant' || role === 'system' ? role : 'user', timestamp: 0, metadata: metadata ?? undefined },
    score: score ?? 0,
  };
}
