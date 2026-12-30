/**
 * `db("redis://...")`: sessions, messages, runs, tool calls, traces and spans in
 * Redis, or a server that speaks its protocol (Valkey, Upstash over
 * `upstash://` or `rediss://`). Needs the `redis` package.
 *
 * Every record is a JSON text at `praisonai:<kind>:<id>`. What belongs together
 * is found through a sorted set at `praisonai:<kind>:of:<owner>`, by time.
 */

import { optionalImport } from '../utils/optional-import';
import { setHidden } from '../utils/hidden';
import type {
  DbAdapter, DbMessage, DbRun, DbSession, DbSpan, DbToolCall, DbTrace,
} from './types';

export interface RedisDbOptions {
  /** `redis://user:password@host:port/0`, or `rediss://` for TLS. */
  url: string;
  /** In front of each key (default `praisonai:`). */
  keyPrefix?: string;
}

type Kind = 'session' | 'message' | 'run' | 'tool_call' | 'trace' | 'span';

/** The owner of the list of all sessions. */
const ALL = '*';

const TIMEOUT_MS = 10_000;

const SET_IF_UNCHANGED =
  "if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end redis.call('SET', KEYS[1], ARGV[2]) return 1";

export class RedisDbAdapter implements DbAdapter {
  private readonly url!: string;
  private readonly prefix: string;
  private client: any = null;
  private connecting: Promise<void> | null = null;
  private pending = 0;
  private lastTime = 0;
  private sameTime = 0;

  constructor(options: RedisDbOptions) {
    setHidden(this, { url: options.url, client: null });
    this.prefix = options.keyPrefix ?? 'praisonai:';
  }

  // -- Lifecycle ------------------------------------------------------------

  async connect(): Promise<void> {
    if (this.client?.isOpen) return;
    this.connecting ??= this.open().finally(() => { this.connecting = null; });
    return this.connecting;
  }

  private async open(): Promise<void> {
    // @ts-ignore -- optional peer dependency
    const redis: any = await optionalImport<any>('redis', () => import('redis'), { neededBy: 'db("redis://...")' });
    // Version 6 has a RedisClient too, as version 3 had, but no version before 4 has clusters.
    if ((redis.RedisClient ?? redis.default?.RedisClient) && !(redis.createCluster ?? redis.default?.createCluster)) {
      throw new Error('db("redis://...") needs version 4.6 or later of the \'redis\' package, and an older one is installed. Upgrade it with: npm install redis@latest');
    }
    const createClient = redis.createClient ?? redis.default.createClient;
    const client = createClient({
      url: this.url,
      socket: {
        connectTimeout: TIMEOUT_MS,
        // The default is to try for ever, and the agent would wait as long. The next operation connects again.
        reconnectStrategy: (tries: number) => (tries < 3 ? 100 * 2 ** tries : false),
      },
    });
    // The operation that fails reports it; without a listener it ends the process.
    client.on('error', () => undefined);
    await client.connect();
    this.client = client;
    if (this.pending === 0) client.unref();
  }

  async disconnect(): Promise<void> {
    await this.connecting?.catch(() => undefined);
    const { client } = this;
    this.client = null;
    if (!client?.isOpen) return;
    // Nothing else may keep the program running until the server has answered.
    client.ref();
    // The answer to PING comes after all others. Not quit(): it never returns when the connection breaks.
    // A server that hangs answers nothing, and keeps the connection.
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.race([
      client.sendCommand(['PING']).catch(() => undefined),
      new Promise((resolve) => { timer = setTimeout(resolve, TIMEOUT_MS); }),
    ]);
    clearTimeout(timer);
    if (client.isOpen) await client.disconnect();
  }

  isConnected(): boolean {
    return Boolean(this.client?.isReady);
  }

  /** Send one command. The connection keeps the process running only while one is waited for. */
  private async send(...command: Array<string | number>): Promise<any> {
    this.pending++;
    try {
      await this.connect();
      this.client.ref();
      return await this.client.sendCommand(command.map(String));
    } finally {
      if (--this.pending === 0) this.client?.unref();
    }
  }

  // -- Records --------------------------------------------------------------

  private key(kind: Kind, id: string): string {
    return `${this.prefix}${kind}:${id}`;
  }

  private listKey(kind: Kind, owner: string): string {
    return `${this.prefix}${kind}:of:${owner}`;
  }

  /** The place in the list: the time, with a fraction that keeps records of one millisecond in order. */
  private score(time: number): number {
    this.sameTime = time === this.lastTime ? Math.min(this.sameTime + 1, 999) : 0;
    this.lastTime = time;
    return time + this.sameTime / 1000;
  }

  private async put(kind: Kind, record: { id: string }, owner: string, time: number): Promise<void> {
    await this.send('SET', this.key(kind, record.id), JSON.stringify(record));
    await this.send('ZADD', this.listKey(kind, owner), this.score(time), record.id);
  }

  private async read<T>(kind: Kind, id: string): Promise<T | null> {
    const text = await this.send('GET', this.key(kind, id));
    return text === null ? null : JSON.parse(text);
  }

  /** Change some fields of a record, and keep what another program writes to the others at the same time. */
  private async change(kind: Kind, id: string, updates: object): Promise<void> {
    const key = this.key(kind, id);
    let refused: string | undefined;
    for (;;) {
      const before: string | null = await this.send('GET', key);
      if (before === null) return;
      const after = JSON.stringify({ ...JSON.parse(before), ...updates });
      // Read again and still not what is stored: it is not UTF-8, and its text never will be.
      if (before === refused) return void await this.send('SET', key, after);
      const written = await this.send('EVAL', SET_IF_UNCHANGED, 1, key, before, after).catch((error) => {
        // For a user of the server who may not run scripts.
        if (/^(NOPERM|ERR unknown command)/.test(error?.message)) return this.send('SET', key, after);
        throw error;
      });
      if (written) return;
      refused = before;
    }
  }

  private async ids(kind: Kind, owner: string, from = 0, to = -1): Promise<string[]> {
    return this.send('ZRANGE', this.listKey(kind, owner), from, to);
  }

  /** The records of `owner`, oldest first. */
  private async list<T>(kind: Kind, owner: string, from = 0, to = -1): Promise<T[]> {
    const ids = await this.ids(kind, owner, from, to);
    if (ids.length === 0) return [];
    const texts: Array<string | null> = await this.send('MGET', ...ids.map((id) => this.key(kind, id)));
    return texts.filter((text): text is string => text !== null).map((text) => JSON.parse(text));
  }

  private async removeAll(kind: Kind, owner: string): Promise<void> {
    const ids = await this.ids(kind, owner);
    await this.send('DEL', this.listKey(kind, owner), ...ids.map((id) => this.key(kind, id)));
  }

  // -- Sessions -------------------------------------------------------------

  async createSession(session: DbSession): Promise<void> {
    await this.put('session', session, ALL, session.createdAt ?? Date.now());
  }

  async getSession(id: string): Promise<DbSession | null> {
    return this.read('session', id);
  }

  async updateSession(id: string, updates: Partial<DbSession>): Promise<void> {
    await this.change('session', id, { ...updates, updatedAt: updates.updatedAt ?? Date.now() });
  }

  /** Remove the session with everything recorded in it. */
  async deleteSession(id: string): Promise<void> {
    await this.deleteMessages(id);
    for (const traceId of await this.ids('trace', id)) await this.removeAll('span', traceId);
    await this.removeAll('trace', id);
    await this.removeAll('run', id);
    await this.send('ZREM', this.listKey('session', ALL), id);
    await this.send('DEL', this.key('session', id));
  }

  async listSessions(limit = 100, offset = 0): Promise<DbSession[]> {
    return limit > 0 ? this.list('session', ALL, offset, offset + limit - 1) : [];
  }

  // -- Messages -------------------------------------------------------------

  async saveMessage(message: DbMessage): Promise<void> {
    await this.put('message', message, message.sessionId, message.createdAt ?? Date.now());
  }

  async getMessages(sessionId: string, limit?: number): Promise<DbMessage[]> {
    if (limit == null) return this.list('message', sessionId);
    return limit >= 1 ? this.list('message', sessionId, -limit) : [];
  }

  /** Remove what was said: the messages, and the tool calls, which hold the same text. */
  async deleteMessages(sessionId: string): Promise<void> {
    for (const runId of await this.ids('run', sessionId)) await this.removeAll('tool_call', runId);
    await this.removeAll('message', sessionId);
  }

  // -- Runs and tool calls --------------------------------------------------

  async createRun(run: DbRun): Promise<void> {
    await this.put('run', run, run.sessionId, run.startedAt ?? Date.now());
  }

  async getRun(id: string): Promise<DbRun | null> {
    return this.read('run', id);
  }

  async updateRun(id: string, updates: Partial<DbRun>): Promise<void> {
    await this.change('run', id, updates);
  }

  async listRuns(sessionId: string, limit = 100): Promise<DbRun[]> {
    return limit > 0 ? this.list('run', sessionId, -limit) : [];
  }

  async saveToolCall(toolCall: DbToolCall): Promise<void> {
    await this.put('tool_call', toolCall, toolCall.runId, toolCall.startedAt ?? Date.now());
  }

  async getToolCalls(runId: string): Promise<DbToolCall[]> {
    return this.list('tool_call', runId);
  }

  // -- Traces and spans -----------------------------------------------------

  async createTrace(trace: DbTrace): Promise<void> {
    await this.put('trace', trace, trace.sessionId, trace.startedAt ?? Date.now());
  }

  async getTrace(id: string): Promise<DbTrace | null> {
    return this.read('trace', id);
  }

  async updateTrace(id: string, updates: Partial<DbTrace>): Promise<void> {
    await this.change('trace', id, updates);
  }

  async createSpan(span: DbSpan): Promise<void> {
    await this.put('span', span, span.traceId, span.startedAt ?? Date.now());
  }

  async getSpans(traceId: string): Promise<DbSpan[]> {
    return this.list('span', traceId);
  }

  async updateSpan(id: string, updates: Partial<DbSpan>): Promise<void> {
    await this.change('span', id, updates);
  }
}
