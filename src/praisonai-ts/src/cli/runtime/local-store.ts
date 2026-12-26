/**
 * What the CLI keeps between commands.
 *
 * Without `--db` it lives in `<data dir>/cli` (`~/.praisonai/cli`, or below
 * PRAISONAI_HOME); with `--db` or PRAISONAI_DB conversations and lists go to that
 * database. Every function here either has written its data when it returns, or throws.
 */
import * as os from 'os';
import * as path from 'path';
import type { DbAdapter, DbMessage, DbSession } from '../../db/types';
import { SessionFileStore } from '../../session/file-store';
import { redactText } from '../../observability/redact';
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

/** The conversations in the CLI's own folder, which agents with a `sessionId` and no `db` use as well. */
export class FileStore extends SessionFileStore implements CliStore {}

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
  return { store: db(url), place: redactText(url) };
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
