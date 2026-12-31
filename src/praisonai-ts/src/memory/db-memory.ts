/** Memories in Redis or Postgres: the messages of a conversation of their own, in the tables or keys of `db()`. */
import type { DbAdapter } from '../db/types';
import { createKeywordSearch } from '../search/keyword';
import { randomUUID } from '../utils/uuid';
import type { MemoryProtocol, MemoryRecord } from './adapters';

/** The connections of this program. Nothing says when an agent is done with its memory, so all at one address share one. */
const servers = new Map<string, DbAdapter>();

function shared(address: string, open: () => DbAdapter): DbAdapter {
  let server = servers.get(address);
  if (!server) servers.set(address, (server = open()));
  return server;
}

/** `db()` at the given address or the one in the environment; or what to do when there is none. */
export async function openServer(type: 'redis' | 'postgres', config: Record<string, any>): Promise<DbAdapter | string> {
  const { db, createDbAdapter } = await import('../db');
  const url = config.url ?? config.connectionString ?? config.connection_string;
  if (url) return shared(url, () => db(url));
  const { host, port, database, password } = config;
  if (host) {
    const parts = { type, host, port, database, username: config.username ?? config.user, password };
    return shared(JSON.stringify(parts), () => createDbAdapter(parts));
  }
  const variable = type === 'redis' ? 'REDIS_URL' : 'DATABASE_URL';
  const known = process.env[variable];
  if (known && (type === 'redis' ? /^(rediss?|upstash):/ : /^(postgres(ql)?|neon):/).test(known)) return shared(known, () => db(known));
  return `Set ${variable} to a ${type}:// address, or pass { backend: '${type}', config: { url } }.`;
}

/** How many of the newest memories are compared with a question. */
const COMPARED = 1000;

const recordOf = ({ id, content, metadata, createdAt }: Awaited<ReturnType<DbAdapter['getMessages']>>[number]): MemoryRecord =>
  ({ id, text: content ?? '', metadata: metadata ?? {}, type: 'long', created_at: createdAt });

export class DbMemoryAdapter implements MemoryProtocol {
  readonly sharedTiers = true;
  private readonly conversation: string;
  private readonly words = createKeywordSearch<{ id: string; content: string; record: MemoryRecord }>(true);

  constructor(private readonly db: DbAdapter, owner: string) {
    this.conversation = `praisonai-memory:${owner}`;
  }

  connect(): Promise<void> {
    return this.db.connect();
  }

  async storeLongTerm(text: string, metadata: Record<string, unknown> | null = null): Promise<string> {
    const id = randomUUID();
    const role = metadata?.role === 'assistant' || metadata?.role === 'system' ? metadata.role : 'user';
    await this.db.saveMessage({ id, sessionId: this.conversation, role, content: text, createdAt: Date.now(), metadata: metadata ?? {} });
    return id;
  }

  async searchLongTerm(query: string, limit: number = 5): Promise<MemoryRecord[]> {
    const entries = (await this.db.getMessages(this.conversation, COMPARED))
      .map((message) => ({ id: message.id, content: message.content ?? '', record: recordOf(message) }));
    return this.words.search(entries, query, limit).map(({ item, score }) => ({ ...item.record, score }));
  }

  async getAllMemories(): Promise<MemoryRecord[]> {
    return (await this.db.getMessages(this.conversation)).map(recordOf);
  }

  storeShortTerm(text: string, metadata: Record<string, unknown> | null = null): Promise<string> { return this.storeLongTerm(text, metadata); }
  searchShortTerm(query: string, limit: number = 5): Promise<MemoryRecord[]> { return this.searchLongTerm(query, limit); }
}
