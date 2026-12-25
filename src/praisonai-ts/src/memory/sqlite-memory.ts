/**
 * Short and long term memory in SQLite files, with Python's tables
 * (`memory/adapters/sqlite_adapter.py`), so either SDK reads what the other wrote.
 */
import type { SqliteConnection } from '../db/sqlite-adapter';
import { createKeywordSearch } from '../search/keyword';
import type { AdapterKwargs } from '../utils/adapter-registry';
import { pick, userOf, type ManagedMemory, type MemoryRecord } from './adapters';

type Tier = 'short' | 'long';
type Row = { id: string; content: string; record: MemoryRecord };

export interface SqliteMemoryConfig {
  /** File of the short term memories. Default `"short_term.db"`. */
  shortDb?: string;
  /** File of the long term memories; may be the same file. Default `"long_term.db"`. */
  longDb?: string;
  /** One file for both. */
  dbPath?: string;
}

export class SqliteMemoryAdapter implements ManagedMemory {
  private readonly files: Record<Tier, string>;
  private readonly open: Partial<Record<Tier, Promise<SqliteConnection>>> = {};
  /** The rows as last read, and the state of the file then. */
  private readonly read: Partial<Record<Tier, { version: unknown; rows: Row[] }>> = {};
  private readonly words = { short: createKeywordSearch<Row>(true), long: createKeywordSearch<Row>(true) };

  constructor(config: SqliteMemoryConfig & AdapterKwargs = {}) {
    const both = pick<string>(config, 'dbPath', 'db_path');
    this.files = {
      short: pick<string>(config, 'shortDb', 'short_db') ?? both ?? 'short_term.db',
      long: pick<string>(config, 'longDb', 'long_db') ?? both ?? 'long_term.db',
    };
  }

  /** Open the files now, to learn of a wrong path before the first memory. */
  async connect(): Promise<void> {
    await this.connection('short');
    await this.connection('long');
  }

  private connection(tier: Tier): Promise<SqliteConnection> {
    return (this.open[tier] ??= this.openFile(tier).catch((error) => {
      delete this.open[tier];
      throw error;
    }));
  }

  private async openFile(tier: Tier): Promise<SqliteConnection> {
    const file = this.files[tier];
    if (file !== ':memory:') {
      const [fs, path] = await Promise.all([import('fs/promises'), import('path')]);
      await fs.mkdir(path.dirname(path.resolve(file)), { recursive: true });
    }
    const { openWithAnyDriver } = await import('../db/sqlite-adapter');
    const { connection } = await openWithAnyDriver(file);
    connection.exec(`CREATE TABLE IF NOT EXISTS ${tier}_term_memory (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      content TEXT NOT NULL,
      metadata TEXT,
      timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )`);
    return connection;
  }

  /** Every row, read again only when this adapter or another process changed the file. */
  private async rows(tier: Tier): Promise<Row[]> {
    const db = await this.connection(tier);
    const version = db.prepare('PRAGMA data_version').get()?.data_version;
    const known = this.read[tier];
    if (known && known.version === version) return known.rows;
    const rows = db.prepare(`SELECT id, content, metadata, timestamp FROM ${tier}_term_memory ORDER BY id`).all()
      .map(({ id, content, metadata, timestamp }) => ({
        id: String(id),
        content: String(content),
        record: { id: String(id), text: String(content), metadata: parsed(metadata), type: tier, timestamp },
      }));
    this.read[tier] = { version, rows };
    return rows;
  }

  private async store(tier: Tier, text: string, metadata: Record<string, unknown> | null): Promise<string> {
    const db = await this.connection(tier);
    db.prepare(`INSERT INTO ${tier}_term_memory (content, metadata) VALUES (?, ?)`).run(text, JSON.stringify(metadata ?? {}));
    delete this.read[tier];
    return String(db.prepare('SELECT last_insert_rowid() AS id').get().id);
  }

  private async search(tier: Tier, query: string, limit: number, kwargs: AdapterKwargs): Promise<MemoryRecord[]> {
    const rows = await this.rows(tier);
    return this.words[tier].search(rows, query, limit, ofUser(kwargs)).map(({ item, score }) => ({ ...item.record, score }));
  }

  storeShortTerm(text: string, metadata: Record<string, unknown> | null = null): Promise<string> { return this.store('short', text, metadata); }
  storeLongTerm(text: string, metadata: Record<string, unknown> | null = null): Promise<string> { return this.store('long', text, metadata); }

  /** The memories that share words with the query, best first. */
  searchShortTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> { return this.search('short', query, limit, kwargs); }
  searchLongTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> { return this.search('long', query, limit, kwargs); }

  async getAllMemories(kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> {
    const keep = ofUser(kwargs) ?? (() => true);
    return [...await this.rows('short'), ...await this.rows('long')].filter(keep).map(({ record }) => ({ ...record }));
  }

  /** The tiers count their ids separately, so name the tier when you know it. */
  async deleteMemory(memoryId: string, tier: string | null = null): Promise<boolean> {
    const tiers = (['short', 'long'] as const).filter((name) => tier === null || tier === name);
    let removed = false;
    for (const name of tiers) removed = await this.remove(name, memoryId) || removed;
    return removed;
  }

  private async remove(tier: Tier, memoryId?: string): Promise<boolean> {
    const db = await this.connection(tier);
    const result = memoryId === undefined
      ? db.prepare(`DELETE FROM ${tier}_term_memory`).run()
      : db.prepare(`DELETE FROM ${tier}_term_memory WHERE id = ?`).run(memoryId);
    delete this.read[tier];
    return Number((result as { changes?: number | bigint }).changes ?? 0) > 0;
  }

  async resetShortTerm(): Promise<void> { await this.remove('short'); }
  async resetLongTerm(): Promise<void> { await this.remove('long'); }

  async close(): Promise<void> {
    for (const tier of ['short', 'long'] as const) {
      const opened = this.open[tier];
      delete this.open[tier];
      delete this.read[tier];
      (await opened)?.close();
    }
  }
}

function ofUser(kwargs: AdapterKwargs): ((row: Row) => boolean) | undefined {
  const userId = userOf(kwargs);
  if (userId === undefined) return undefined;
  return ({ record }) => record.metadata?.user_id !== undefined && String(record.metadata.user_id) === userId;
}

function parsed(metadata: unknown): Record<string, unknown> {
  try {
    const value = JSON.parse(String(metadata || '{}'));
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  } catch {
    return {};
  }
}
