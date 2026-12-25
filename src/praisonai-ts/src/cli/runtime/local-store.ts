/**
 * What the CLI keeps between commands.
 *
 * Without `--db` it lives in `<data dir>/cli` (`~/.praisonai/cli`, or below
 * PRAISONAI_HOME); with `--db` or PRAISONAI_DB conversations and lists go to that
 * database. Every function here either has written its data when it returns, or throws.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import type { DbAdapter, DbMessage, DbSession } from '../../db/types';
import { getDataDir } from '../../utils/data-dir';
import { randomUUID } from '../../utils/uuid';
import { ENV_VARS } from '../spec/cli-spec';

export { readJson, updateJson, writeJson } from './json-file';

/** A path in the CLI's own folder. */
export function cliPath(...names: string[]): string {
  return path.join(getDataDir(), 'cli', ...names);
}

// ----------------------------------------------------- conversations and lists

/** The part of a database adapter that the CLI uses. */
export type CliStore = Pick<DbAdapter,
  'createSession' | 'getSession' | 'listSessions' | 'deleteSession' | 'saveMessage' | 'getMessages'>;

/**
 * One file per conversation: a line for the session, then a line per message.
 * Adding is a single append, so commands that run at the same time keep each
 * other's lines.
 */
export class FileStore implements CliStore {
  constructor(private readonly dir: string = cliPath('sessions')) {}

  private fileOf(id: string): string {
    if (!id) throw new Error('A session needs an id.');
    return path.join(this.dir, `${encodeURIComponent(id).replace(/\*/g, '%2A')}.jsonl`);
  }

  private read(file: string): { session: DbSession; messages: DbMessage[] } | null {
    let text: string;
    try {
      text = fs.readFileSync(file, 'utf8');
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
      throw error;
    }
    let session: DbSession | undefined;
    const messages: DbMessage[] = [];
    text.split('\n').forEach((line, index) => {
      if (!line.trim()) return;
      let entry: { session?: DbSession; message?: DbMessage };
      try {
        entry = JSON.parse(line);
      } catch {
        throw new Error(`${file}, line ${index + 1} is not valid JSON. Repair or remove that line.`);
      }
      if (entry.session) session = entry.session;
      if (entry.message) messages.push(entry.message);
    });
    if (!session) return null;
    return { session: { ...session, updatedAt: messages[messages.length - 1]?.createdAt ?? session.updatedAt }, messages };
  }

  private append(id: string, entry: { session: DbSession } | { message: DbMessage }): void {
    fs.mkdirSync(this.dir, { recursive: true, mode: 0o700 });
    fs.appendFileSync(this.fileOf(id), `${JSON.stringify(entry)}\n`, { mode: 0o600 });
  }

  async createSession(session: DbSession): Promise<void> {
    this.append(session.id, { session });
  }

  async getSession(id: string): Promise<DbSession | null> {
    return this.read(this.fileOf(id))?.session ?? null;
  }

  async listSessions(limit = 100, offset = 0): Promise<DbSession[]> {
    let names: string[];
    try {
      names = fs.readdirSync(this.dir);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
      throw error;
    }
    return names
      .filter((name) => name.endsWith('.jsonl'))
      .map((name) => this.read(path.join(this.dir, name))?.session)
      .filter((session): session is DbSession => session !== undefined)
      .sort((a, b) => a.createdAt - b.createdAt)
      .slice(offset, offset + limit);
  }

  async deleteSession(id: string): Promise<void> {
    fs.rmSync(this.fileOf(id), { force: true });
  }

  async saveMessage(message: DbMessage): Promise<void> {
    this.append(message.sessionId, { message });
  }

  async getMessages(id: string, limit?: number): Promise<DbMessage[]> {
    const messages = this.read(this.fileOf(id))?.messages ?? [];
    return limit ? messages.slice(-limit) : messages;
  }
}

export interface OpenStore {
  store: CliStore;
  /** Where the data is, for people to read. */
  place: string;
}

/** The store that `--db`, PRAISONAI_DB or the CLI's own folder names. */
export async function openStore(options: { db?: unknown }): Promise<OpenStore> {
  const url = options.db ?? process.env[ENV_VARS.PRAISONAI_DB];
  if (url === undefined || url === '') {
    const dir = cliPath('sessions');
    return { store: new FileStore(dir), place: dir.replace(os.homedir(), '~') };
  }
  if (typeof url !== 'string') throw new Error('--db needs a database URL, such as sqlite:./data.db');
  const { db } = await import('../../db');
  if (/^:?memory:?$|:memory:/.test(url) || url === 'sqlite:') {
    throw new Error(`${url} is lost when this command ends. Use sqlite:./data.db, or leave out --db.`);
  }
  return { store: db(url), place: url };
}

export type ListType = 'memory' | 'knowledge' | 'vector';

/** Entries that are not a conversation (memories, knowledge), kept as one session of their own. */
export class SavedList {
  readonly id: string;

  constructor(private readonly store: CliStore, readonly type: ListType, owner = 'default') {
    this.id = `cli-${type}:${owner}`;
  }

  async add(content: string, extra: { id?: string; role?: DbMessage['role']; metadata?: Record<string, unknown> } = {}): Promise<string> {
    const now = Date.now();
    if (!(await this.store.getSession(this.id))) {
      await this.store.createSession({ id: this.id, createdAt: now, updatedAt: now, metadata: { type: this.type } });
    }
    const id = extra.id ?? randomUUID();
    await this.store.saveMessage({
      id, sessionId: this.id, role: extra.role ?? 'user', content, createdAt: now, metadata: extra.metadata,
    });
    return id;
  }

  async all(): Promise<Array<DbMessage & { content: string }>> {
    return (await this.store.getMessages(this.id)).map((entry) => ({ ...entry, content: entry.content ?? '' }));
  }

  /** The entries that answer the query, best first, ranked as an agent's memory is. */
  async search(query: string): Promise<Array<{ entry: DbMessage & { content: string }; score: number }>> {
    const { createKeywordSearch } = await import('../../search/keyword');
    const entries = await this.all();
    return createKeywordSearch<(typeof entries)[number]>().search(entries, query, entries.length)
      .map(({ item, score }) => ({ entry: item, score }));
  }

  /** Remove every entry of this list, and nothing else. Returns how many there were. */
  async clear(): Promise<number> {
    const count = (await this.store.getMessages(this.id)).length;
    await this.store.deleteSession(this.id);
    return count;
  }
}

/** True for a conversation, false for the lists above that share its table. */
export function isConversation(session: DbSession): boolean {
  return !session.id.startsWith('cli-') || session.metadata?.type === undefined;
}
