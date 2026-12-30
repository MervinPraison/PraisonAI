/**
 * Conversations in files, for an agent that has a `sessionId` and no `db`, and
 * for the CLI. Both use `<data dir>/cli/sessions`, so `praisonai-ts session`
 * lists, shows and deletes what an agent kept.
 *
 * Python parity: an agent with a `session_id` and no `db` keeps its history in
 * `<data dir>/sessions`. The format differs, so the folder does too.
 *
 * The Node modules are loaded on use: this file is on the Agent's import graph,
 * which must also load in a webview (scripts/webview-gate.mjs).
 */
import type { DbAdapter, DbMessage, DbSession } from '../db/types';
import { findDataDir } from '../utils/find-data-dir';
import { Logger } from '../utils/logger';
import { nodeBuiltin } from '../utils/node-builtin';

type SessionStore = Pick<DbAdapter,
  'createSession' | 'updateSession' | 'getSession' | 'listSessions' | 'deleteSession' | 'saveMessage' | 'getMessages' | 'deleteMessages'>;

const isMissing = (error: unknown) => (error as NodeJS.ErrnoException).code === 'ENOENT';

/** Broken files, and failures of `sessionFiles()`, that were reported. */
const reported = new Set<string>();

/**
 * One file per conversation: a line for the session, then a line per message.
 * Adding is a single append, so programs that run at the same time keep each
 * other's lines.
 */
export class SessionFileStore implements SessionStore {
  /** @param dir The folder; without one, that of the CLI. */
  constructor(private readonly dir?: string) {}

  async folder(): Promise<string> {
    if (this.dir !== undefined) return this.dir;
    const [fs, os, path] = await Promise.all([import('fs'), nodeBuiltin('os'), import('path')]);
    return path.join(findDataDir(fs, os, path), 'cli', 'sessions');
  }

  private async fileOf(given: string): Promise<string> {
    const id = String(given ?? ''); // JavaScript may pass a number
    if (!id) throw new Error('A session needs an id.');
    const path = await import('path');
    const dir = await this.folder();
    const name = encodeURIComponent(id).replace(/\*/g, '%2A');
    const plain = path.join(dir, `${name}.jsonl`);
    if (id === id.toLowerCase() && name.length <= 200) return plain;
    // `Bob` and `bob` are one file name on macOS and Windows, and may be two
    // people. A digest keeps them apart, and shortens a name that is too long.
    const { existsSync } = await import('fs');
    if (name.length <= 200 && existsSync(plain) && (await this.read(plain, id))) return plain;
    const { createHash } = await nodeBuiltin('crypto');
    const digest = createHash('sha256').update(id).digest('hex').slice(0, 32);
    return path.join(dir, `${name.toLowerCase().slice(0, 64)}~${digest}.jsonl`);
  }

  /** What a file holds, or what it holds of the session `id`. */
  private async read(file: string, id?: string): Promise<{ session: DbSession; messages: DbMessage[] } | null> {
    const fs = await import('fs/promises');
    let text: string;
    try {
      text = await fs.readFile(file, 'utf8');
    } catch (error) {
      if (isMissing(error)) return null;
      throw error;
    }
    let session: DbSession | undefined;
    let messages: DbMessage[] = [];
    const broken: number[] = [];
    text.split('\n').forEach((line, index) => {
      if (!line.trim()) return;
      let entry: { session?: DbSession; message?: DbMessage };
      try {
        entry = JSON.parse(line);
      } catch {
        // A program that was killed, or a full disk, leaves half a line. The others are whole.
        broken.push(index + 1);
        return;
      }
      const owner = entry.session?.id ?? entry.message?.sessionId;
      if (id !== undefined && owner !== String(id)) return;
      if (entry.session) session = entry.session;
      if (entry.message) messages.push(entry.message);
    });
    // A run that was resumed writes the rows again that it had written: the last one counts.
    const latest = new Map(messages.map((message) => [message.id, message]));
    if (latest.size < messages.length) messages = messages.filter((message) => !message.id || latest.get(message.id) === message);
    // Turns that overlap write their lines among each other's. As in a database, the time says what belongs together.
    messages.sort((a, b) => a.createdAt - b.createdAt);
    if (broken.length > 0 && !reported.has(file)) {
      reported.add(file);
      await Logger.warnAlways(`${file}: left out line ${broken.join(', ')}, which is not valid JSON.`);
    }
    // An agent saves messages only, so the first one also starts the session.
    if (!session && messages.length > 0) {
      const [{ sessionId, createdAt }] = messages;
      session = { id: sessionId, createdAt, updatedAt: createdAt };
    }
    if (!session) return null;
    return { session: { ...session, updatedAt: messages[messages.length - 1]?.createdAt ?? session.updatedAt }, messages };
  }

  private async append(id: string, entry: { session: DbSession } | { message: DbMessage }): Promise<void> {
    const fs = await import('fs/promises');
    await fs.mkdir(await this.folder(), { recursive: true, mode: 0o700 });
    const file = await fs.open(await this.fileOf(id), 'a+', 0o600);
    try {
      const { size } = await file.stat();
      const last = size > 0 ? (await file.read(Buffer.alloc(1), 0, 1, size - 1)).buffer.toString('latin1') : '\n';
      // Not behind half a line, or both are lost.
      await file.appendFile(`${last === '\n' ? '' : '\n'}${JSON.stringify(entry)}\n`);
    } finally {
      await file.close();
    }
  }

  async createSession(session: DbSession): Promise<void> {
    await this.append(session.id, { session: { ...session, id: String(session.id) } });
  }

  /** Adds a line: of the lines about the session, the last one counts. */
  async updateSession(id: string, updates: Partial<DbSession>): Promise<void> {
    const session = await this.getSession(id);
    if (session) await this.createSession({ ...session, ...updates, id });
  }

  async getSession(id: string): Promise<DbSession | null> {
    return (await this.read(await this.fileOf(id), id))?.session ?? null;
  }

  async listSessions(limit = 100, offset = 0): Promise<DbSession[]> {
    const [fs, path] = await Promise.all([import('fs/promises'), import('path')]);
    const dir = await this.folder();
    const names = await fs.readdir(dir).catch((error) => {
      if (isMissing(error)) return [] as string[];
      throw error;
    });
    const read = await Promise.all(names.filter((name) => name.endsWith('.jsonl')).map((name) => this.read(path.join(dir, name))));
    return read
      .flatMap((one) => (one ? [one.session] : []))
      .sort((a, b) => a.createdAt - b.createdAt)
      .slice(Math.max(0, offset), limit > 0 ? Math.max(0, offset) + limit : Math.max(0, offset));
  }

  async deleteSession(id: string): Promise<void> {
    const fs = await import('fs/promises');
    await fs.rm(await this.fileOf(id), { force: true });
  }

  async saveMessage(message: DbMessage): Promise<void> {
    await this.append(message.sessionId, { message: { ...message, sessionId: String(message.sessionId) } });
  }

  async getMessages(id: string, limit?: number): Promise<DbMessage[]> {
    const messages = (await this.read(await this.fileOf(id), id))?.messages ?? [];
    return limit === undefined ? messages : limit > 0 ? messages.slice(-limit) : [];
  }

  async deleteMessages(id: string): Promise<void> {
    const session = await this.getSession(id);
    await this.deleteSession(id);
    if (session) await this.createSession(session);
  }
}

/**
 * The store of an agent that has a `sessionId` and no `db`, or `undefined` where
 * there are no files (a browser). A folder that cannot be written is reported
 * once: the conversation then lasts as long as the agent. With `say`, the first
 * message that is saved also says where, because nobody asked for a file.
 *
 * Cloudflare Workers have files that last for one request: worse than none, so
 * that is said (when the agent is to save at all) and nothing is written.
 */
export function sessionFiles(say = false, saves = true): DbAdapter | undefined {
  if (globalThis.navigator?.userAgent === 'Cloudflare-Workers') {
    if (saves && !reported.has('workers')) {
      reported.add('workers');
      void Logger.warnAlways(
        'Cloudflare Workers keep no files, so the conversation of an agent with a sessionId lasts only as long as the agent. ' +
        'Give the agent a db to keep it: https://praison.ai/docs/js/database.');
    }
    return undefined;
  }
  if (typeof process === 'undefined' || !process.versions?.node) return undefined;
  const files = new SessionFileStore();
  const saveMessage = files.saveMessage.bind(files);
  files.saveMessage = (message) => saveMessage(message).then(async () => {
    if (!say || reported.has('saved')) return;
    reported.add('saved');
    await Logger.warnAlways(
      `Conversations with a sessionId are saved in ${await files.folder()}. ` +
      'autoPersist: false turns this off, autoPersist: true only this message, and db saves them elsewhere.');
  }, async (error) => {
    const kind = (error as NodeJS.ErrnoException)?.code ?? String(error);
    if (reported.has(kind)) return;
    reported.add(kind);
    await Logger.warnAlways(
      'An agent with a sessionId keeps its conversation in a file, and this one could not be written, so it lasts only ' +
      'as long as the agent. Set PRAISONAI_HOME to a folder that can be written, or give the agent a db:', error);
  });
  // The Agent uses these methods, and looks before it uses others.
  return files as unknown as DbAdapter;
}
