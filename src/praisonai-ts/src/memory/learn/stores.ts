/**
 * Learning stores - storage backends for each learning capability.
 *
 * Python parity: praisonaiagents/memory/learn/stores.py
 *
 * Each store owns one kind of learning data (stores.py:4-11):
 * - PersonaStore: user preferences and profile
 * - InsightStore: observations and learnings
 * - ThreadStore: session/conversation context
 * - PatternStore: reusable knowledge patterns
 * - DecisionStore: decision logging
 * - FeedbackStore: outcome signals
 * - ImprovementStore: self-improvement proposals
 *
 * Persistence: `BaseStore` keeps entries in memory and writes them as one
 * JSON object (`{ [id]: entryDict }`) either to a file (Python
 * `BaseJSONStore`, storage/base.py:119-160) or through a pluggable
 * key/value backend (`LearnStorageBackend`, Python `StorageBackendProtocol`).
 *
 * Backends ported here:
 * - FILE: JSON on disk, fully implemented (the default).
 * - SQLITE: `SQLiteLearnBackend`, same table shape as Python
 *   `storage/backends.py:160-300` (`SQLiteBackend`), driven by the optional
 *   `better-sqlite3` package; the constructor throws
 *   {@link LearnBackendNotAvailableError} when the driver is missing.
 * - REDIS / MONGODB: constructors that throw {@link LearnBackendNotAvailableError}.
 *   Python does the same in spirit - `praisonaiagents` has no Redis/Mongo
 *   backend of its own and raises `ImportError` from
 *   `storage/backends.py:337-380` unless the `praisonai` package is installed.
 */

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { keepDamaged } from '../../cli/runtime/json-file';
import { getDataDir } from '../../utils/data-dir';
import { Logger } from '../../utils/logger';
import { nodeRequire } from '../../utils/node-require';
import { digestName, folderOfId, nameOfId, resolveInside } from '../../utils/safe-path';
import { builtinSqlite } from './builtin-sqlite';
import { LearnBackendNotAvailableError, type LearnEntryData, type LearnProtocol } from './protocols';

// ============================================================================
// Paths (Python parity: praisonaiagents/paths.py)
// ============================================================================

export { getDataDir };

/**
 * Directory holding the learning stores (`<data dir>/learn`).
 * Python parity: praisonaiagents/paths.py:342-349 (`get_learn_dir`)
 */
export function getLearnDir(): string {
  return path.join(getDataDir(), 'learn');
}

/** ISO-8601 UTC timestamp (Python: `datetime.utcnow().isoformat()`). */
function utcNow(): string {
  return new Date().toISOString();
}

// ============================================================================
// LearnEntry
// ============================================================================

/** Constructor input for {@link LearnEntry} (camelCase mirror of the dataclass fields). */
export interface LearnEntryInit {
  id: string;
  content: string;
  metadata?: Record<string, any>;
  createdAt?: string;
  updatedAt?: string;
  useCount?: number;
  lastUsed?: string | null;
}

/**
 * Base entry for all learning stores.
 * Python parity: praisonaiagents/memory/learn/stores.py:27-59 (`LearnEntry`)
 */
export class LearnEntry {
  id: string;
  content: string;
  metadata: Record<string, any>;
  createdAt: string;
  updatedAt: string;
  useCount: number;
  lastUsed: string | null;

  constructor(init: LearnEntryInit) {
    this.id = init.id;
    this.content = init.content;
    this.metadata = init.metadata ?? {};
    this.createdAt = init.createdAt ?? utcNow();
    this.updatedAt = init.updatedAt ?? utcNow();
    this.useCount = init.useCount ?? 0;
    this.lastUsed = init.lastUsed ?? null;
  }

  /** stores.py:38-47 - snake_case keys so files interoperate with Python. */
  toDict(): LearnEntryData {
    return {
      id: this.id,
      content: this.content,
      metadata: this.metadata,
      created_at: this.createdAt,
      updated_at: this.updatedAt,
      use_count: this.useCount,
      last_used: this.lastUsed,
    };
  }

  /** stores.py:49-59 */
  static fromDict(data: Record<string, any>): LearnEntry {
    return new LearnEntry({
      id: String(data.id),
      content: String(data.content),
      metadata: data.metadata ?? {},
      createdAt: data.created_at ?? utcNow(),
      updatedAt: data.updated_at ?? utcNow(),
      useCount: data.use_count ?? 0,
      lastUsed: data.last_used ?? null,
    });
  }
}

// ============================================================================
// Storage backends (Python parity: praisonaiagents/storage/protocols.py StorageBackendProtocol)
// ============================================================================

/**
 * Key/value backend used by `BaseStore` instead of the JSON file.
 * Python parity: `StorageBackendProtocol` (storage/protocols.py) as consumed by
 * `BaseJSONStore` (storage/base.py:155-160, :173-176, :195-199).
 */
export interface LearnStorageBackend {
  load(key: string): Record<string, any> | null;
  save(key: string, data: Record<string, any>): void;
  delete(key: string): boolean;
  exists(key: string): boolean;
  listKeys?(prefix?: string): string[];
  /** Run `work`, which reads and then saves, while no other program writes. Without it, two that write at once can lose entries. */
  transaction?<R>(work: () => R): R;
}

/**
 * SQLite key/value backend.
 * Python parity: praisonaiagents/storage/backends.py:160-300 (`SQLiteBackend`)
 *
 * Same schema as Python (`key TEXT PRIMARY KEY, data TEXT, created_at,
 * updated_at`) so a database written by either SDK is readable by the other.
 * Uses `better-sqlite3` when it is installed and works, else the driver built into Node
 * 22.5 and later; without either it throws {@link LearnBackendNotAvailableError}
 * at construction.
 */
export class SQLiteLearnBackend implements LearnStorageBackend {
  readonly dbPath: string;
  readonly tableName: string;
  /** `better-sqlite3` is there and does not work. Versions before 1.15 then wrote to a JSON file, which the stores still read. */
  readonly afterFile: boolean = false;
  private _db: any;

  /**
   * @param dbPath     Path to the SQLite database file (backends.py:177).
   *                   Defaults to `<data dir>/learn/learn.db` when omitted.
   * @param tableName  Storage table name (backends.py:178, default `praison_storage`).
   * @param autoCreate Create the table if it does not exist (backends.py:179).
   */
  constructor(dbPath?: string | null, tableName: string = 'praison_storage', autoCreate: boolean = true) {
    if (!/^[a-zA-Z0-9_]+$/.test(tableName)) {
      // backends.py:191-192
      throw new Error('tableName must contain only alphanumeric characters and underscores');
    }
    this.dbPath = dbPath ? expandUser(dbPath) : path.join(getLearnDir(), 'learn.db');
    this.tableName = tableName;

    const open = (Database: any) => {
      fs.mkdirSync(path.dirname(this.dbPath), { recursive: true });
      return new Database(this.dbPath);
    };
    try {
      // Optional dependency; resolved synchronously so the store API stays sync like Python.
      // It loads its native part when a file is opened, so that can still fail here.
      const Database = nodeRequire()('better-sqlite3');
      this.afterFile = true;
      this._db = open(Database);
      this.afterFile = false;
    } catch (err) {
      // The driver works, and the file is at fault.
      if (String((err as { code?: unknown })?.code).startsWith('SQLITE_')) throw err;
      const Builtin = builtinSqlite();
      if (Builtin) this._db = open(Builtin);
      else throw new LearnBackendNotAvailableError(
        'sqlite',
        `Learn backend 'sqlite' requires the optional 'better-sqlite3' package, which could not be loaded: ${
          (err as Error)?.message ?? String(err)
        }. Install it with: npm install better-sqlite3`,
        'npm install better-sqlite3',
      );
    }

    // backends.py:211-213
    try {
      this._db.pragma('journal_mode = WAL');
    } catch {
      // SQLite does not wait here while another program makes the same change, which stays in the file.
    }
    this._db.pragma('synchronous = NORMAL');
    if (autoCreate) this._createTable();
  }

  /** backends.py:219-238 */
  private _createTable(): void {
    this._db.exec(`
      CREATE TABLE IF NOT EXISTS ${this.tableName} (
        key TEXT PRIMARY KEY,
        data TEXT NOT NULL,
        created_at REAL DEFAULT (strftime('%s', 'now')),
        updated_at REAL DEFAULT (strftime('%s', 'now'))
      )
    `);
    this._db.exec(`CREATE INDEX IF NOT EXISTS idx_${this.tableName}_key ON ${this.tableName}(key)`);
  }

  /** backends.py:240-255 */
  save(key: string, data: Record<string, any>): void {
    this._db
      .prepare(
        `INSERT INTO ${this.tableName} (key, data, updated_at)
         VALUES (?, ?, strftime('%s', 'now'))
         ON CONFLICT(key) DO UPDATE SET data = excluded.data, updated_at = strftime('%s', 'now')`,
      )
      .run(key, JSON.stringify(data));
  }

  /** backends.py:257-271 */
  load(key: string): Record<string, any> | null {
    const row = this._db.prepare(`SELECT data FROM ${this.tableName} WHERE key = ?`).get(key);
    if (!row) return null;
    try {
      return JSON.parse(row.data);
    } catch {
      return null;
    }
  }

  /** The second in which `key` was saved, 0 when it was not. */
  savedAt(key: string): number {
    return Number(this._db.prepare(`SELECT updated_at FROM ${this.tableName} WHERE key = ?`).get(key)?.updated_at ?? 0);
  }

  /** backends.py:273-284 */
  delete(key: string): boolean {
    const info = this._db.prepare(`DELETE FROM ${this.tableName} WHERE key = ?`).run(key);
    return info.changes > 0;
  }

  exists(key: string): boolean {
    const row = this._db.prepare(`SELECT 1 FROM ${this.tableName} WHERE key = ?`).get(key);
    return row !== undefined;
  }

  /** backends.py:286-300 */
  listKeys(prefix: string = ''): string[] {
    const rows: Array<{ key: string }> = prefix
      ? this._db.prepare(`SELECT key FROM ${this.tableName} WHERE key LIKE ? ORDER BY key`).all(`${prefix}%`)
      : this._db.prepare(`SELECT key FROM ${this.tableName} ORDER BY key`).all();
    return rows.map((r) => r.key);
  }

  transaction<R>(work: () => R): R {
    try {
      this._db.exec('BEGIN IMMEDIATE');
    } catch {
      return work(); // Still busy after the time that SQLite waits: save() reports it.
    }
    try {
      const result = work();
      this._db.exec('COMMIT');
      return result;
    } catch (error) {
      try { this._db.exec('ROLLBACK'); } catch { /* it is already undone */ }
      throw error;
    }
  }

  /** Close the underlying connection (no Python counterpart; connections are per-thread there). */
  close(): void {
    try {
      this._db?.close?.();
    } catch {
      /* ignore */
    }
  }
}

/**
 * Redis backend placeholder.
 * Python parity: `RedisBackend` is not part of `praisonaiagents`; it is lazily
 * imported from the `praisonai` package and raises `ImportError` otherwise
 * (storage/backends.py:337-380). `LearnManager` requests it with
 * `RedisBackend(url=..., prefix="praison:learn:")` (manager.py:197-204).
 *
 * Not yet ported to TypeScript: the constructor always throws
 * {@link LearnBackendNotAvailableError}.
 */
export class RedisLearnBackend implements LearnStorageBackend {
  readonly url: string;
  readonly prefix: string;

  constructor(url: string = 'redis://localhost:6379', prefix: string = 'praison:learn:') {
    this.url = url;
    this.prefix = prefix;
    throw new LearnBackendNotAvailableError(
      'redis',
      "Learn backend 'redis' is not available in the TypeScript SDK yet " +
        '(Python needs the separate praisonai package for it too). ' +
        "Use backend 'file' or 'sqlite', or pass a custom LearnStorageBackend.",
      "pip install 'praisonai[redis]' (Python) - no TypeScript driver is wired up",
    );
  }

  load(_key: string): Record<string, any> | null {
    return null;
  }
  save(_key: string, _data: Record<string, any>): void {
    /* unreachable */
  }
  delete(_key: string): boolean {
    return false;
  }
  exists(_key: string): boolean {
    return false;
  }
}

/**
 * MongoDB backend placeholder.
 * Python parity: `MongoDBBackend` is lazily imported from the `praisonai`
 * package (storage/backends.py:337-380); `LearnManager` requests it with
 * `MongoDBBackend(url=..., collection="praison_learn")` (manager.py:206-213).
 *
 * Not yet ported to TypeScript: the constructor always throws
 * {@link LearnBackendNotAvailableError}.
 */
export class MongoDBLearnBackend implements LearnStorageBackend {
  readonly url: string;
  readonly collection: string;

  constructor(url: string = 'mongodb://localhost:27017/', collection: string = 'praison_learn') {
    this.url = url;
    this.collection = collection;
    throw new LearnBackendNotAvailableError(
      'mongodb',
      "Learn backend 'mongodb' is not available in the TypeScript SDK yet " +
        '(Python needs the separate praisonai package for it too). ' +
        "Use backend 'file' or 'sqlite', or pass a custom LearnStorageBackend.",
      "pip install 'praisonai[mongodb]' (Python) - no TypeScript driver is wired up",
    );
  }

  load(_key: string): Record<string, any> | null {
    return null;
  }
  save(_key: string, _data: Record<string, any>): void {
    /* unreachable */
  }
  delete(_key: string): boolean {
    return false;
  }
  exists(_key: string): boolean {
    return false;
  }
}

function expandUser(p: string): string {
  if (p === '~') return os.homedir();
  if (p.startsWith('~/')) return path.join(os.homedir(), p.slice(2));
  return p;
}

// ============================================================================
// JSON persistence (Python parity: storage/base.py BaseJSONStore, minimal port)
// ============================================================================

const said = new Set<string>();

function sayOnce(message: string): void {
  if (said.has(message)) return;
  said.add(message);
  void Logger.warnAlways(message);
}

/** A change takes milliseconds. A lock this old was left behind by a program that was killed. */
const STALE_LOCK_MS = 5_000;

/**
 * Minimal port of `BaseJSONStore` (storage/base.py:119-256): a JSON object on
 * disk, or a key in a {@link LearnStorageBackend}. As long as nothing is saved there, it has what is in `old`,
 * with what was saved in `files` after that.
 */
class JSONStore {
  readonly storagePath: string;
  private readonly _backend: LearnStorageBackend | null;
  private _damaged = false;

  constructor(
    storagePath: string,
    backend: LearnStorageBackend | null,
    private readonly _key: string,
    private readonly _old?: { file?: string; key: string },
    private readonly _files?: JSONStore,
  ) {
    this.storagePath = storagePath;
    this._backend = backend;
  }

  /** Whether nothing is saved in its own place yet, and it has another one to read. */
  readsOld(): boolean {
    if (!this._old) return false;
    if (!this._backend) return !fs.existsSync(this.storagePath);
    return !this._backend.exists(this._key) && (this._backend.exists(this._old.key) || Boolean(this._files?.readsOld()));
  }

  private _file(): string {
    return this._old?.file && this.readsOld() ? this._old.file : this.storagePath;
  }

  /** The second in which the file was saved, 0 without one. */
  savedAt(): number {
    return Math.floor((fs.statSync(this._file(), { throwIfNoEntry: false })?.mtimeMs ?? 0) / 1000);
  }

  /** `null` for a damaged file, which the next save keeps under another name. Throws when there is a file that cannot be read. */
  load(): Record<string, any> | null {
    this._damaged = false;
    if (this._backend) {
      // Only versions that write no file give an owner a key of its own.
      if (this._old && this._backend.exists(this._key)) return this._backend.load(this._key) ?? {};
      const key = this._old?.key ?? this._key;
      // A file of the owner alone is newer than all of its own rows: there is none.
      const own = this._old && !this._files?.readsOld();
      const since = this._files && (own || this._files.savedAt() > (this._backend as SQLiteLearnBackend).savedAt(key));
      return { ...this._backend.load(key), ...(since && this._files!.load()) };
    }
    const file = this._file();
    let text: string;
    try {
      text = fs.readFileSync(file, 'utf-8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return {};
      throw err;
    }
    if (!text.trim()) return {};
    try {
      const parsed = JSON.parse(text);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    } catch {
      /* said below */
    }
    this._damaged = file === this.storagePath;
    if (!this._damaged) sayOnce(`The learning file ${file} is damaged, so it is not used.`);
    return null;
  }

  /** Run `work`, which loads and then saves, while no other program does. It waits without a promise, as the stores do. */
  exclusive<R>(work: () => R): R {
    if (this._backend) return this._backend.transaction ? this._backend.transaction(work) : work();
    const lock = `${this.storagePath}.lock`;
    fs.mkdirSync(path.dirname(lock), { recursive: true });
    for (;;) {
      try {
        fs.closeSync(fs.openSync(lock, 'wx'));
        break;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
        const age = Date.now() - (fs.statSync(lock, { throwIfNoEntry: false })?.mtimeMs ?? Date.now());
        if (age > STALE_LOCK_MS) fs.rmSync(lock, { force: true });
        else Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 1 + Math.random() * 5);
      }
    }
    try {
      return work();
    } finally {
      fs.rmSync(lock, { force: true });
    }
  }

  /** Atomic write (storage/base.py:194 "atomic write"): tmp file then rename. False when a backend did not take it. */
  save(data: Record<string, any>): boolean {
    if (this._backend) {
      try {
        this._backend.save(this._key, data);
        return true;
      } catch (err) {
        void Logger.error(`Failed to save to backend: ${(err as Error)?.message ?? err}`);
        return false;
      }
    }
    fs.mkdirSync(path.dirname(this.storagePath), { recursive: true });
    const tmp = `${this.storagePath}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(data, null, 2), 'utf-8');
    if (this._damaged) {
      void Logger.warnAlways(`The damaged learning file ${this.storagePath} is now ${keepDamaged(this.storagePath)}, and a new one was started.`);
      this._damaged = false;
    }
    fs.renameSync(tmp, this.storagePath);
    return true;
  }
}

// ============================================================================
// BaseStore
// ============================================================================

/**
 * Constructor options for {@link BaseStore}.
 * Python parity: praisonaiagents/memory/learn/stores.py:70-78 (`BaseStore.__init__`)
 */
export interface BaseStoreOptions {
  /** Explicit file path; defaults to `<learn dir>/<scope>/<owner>/<storeName>.json` (stores.py:121-126). */
  storePath?: string | null;
  /** Folder to use in place of the learn dir. */
  storeDir?: string | null;
  /** Owner id; `agentName`, else `"default"`, when omitted (stores.py:79). */
  userId?: string | null;
  /** The agent that learns. With a `userId`, each user has a place of their own for each agent. */
  agentName?: string | null;
  /** `"private"` (default) keeps owners apart. `"shared"` and `"global"` share a `storeDir` or a backend (stores.py:74, :124). */
  scope?: string;
  /** Pluggable key/value backend; `null` means JSON file (stores.py:75). */
  backend?: LearnStorageBackend | null;
  /** Per-store cap, 0 = unbounded (stores.py:76). */
  maxEntries?: number;
  /** Archive entries unused for this many days, 0 = never (stores.py:77). */
  retentionDays?: number;
}

/**
 * Abstract base class for learning stores.
 * Python parity: praisonaiagents/memory/learn/stores.py:62-343 (`BaseStore`)
 */
export abstract class BaseStore implements LearnProtocol {
  readonly userId: string;
  readonly scope: string;
  readonly maxEntries: number;
  readonly retentionDays: number;
  readonly storePath: string;
  protected _backend: LearnStorageBackend | null;
  protected _entries: Map<string, LearnEntry> = new Map();
  protected _wasUpdated: boolean = false;
  private _store: JSONStore;
  /** A user, an agent, or a user and then the agent. */
  private readonly _owners: string[];
  /** Their names in a file path or a key. In a `storeDir` or a database, no user has the name of an agent. */
  private readonly _ownerNames: string[];
  private readonly _storeDir?: string;
  /** Each entry as it was last read or written, to tell what another program changed since. */
  private _seen: Map<string, string> = new Map();

  constructor(options: BaseStoreOptions = {}) {
    const { userId, agentName, storeDir } = options;
    this.userId = userId ?? agentName ?? 'default';
    this.scope = options.scope ?? 'private';
    const shared = this.scope === 'shared' || this.scope === 'global';
    this._owners = (shared ? [agentName ?? userId] : [userId, agentName]).filter((id) => id != null).map(String);
    this._ownerNames = this._owners.map((id, index) =>
      userId == null ? `@${digestName(id)}` : index > 0 ? digestName(id) : nameOfId(id));
    this._storeDir = storeDir || undefined;
    this._backend = options.backend ?? null;
    // Retention policy: 0 disables (stores.py:82-84)
    this.maxEntries = options.maxEntries || 0;
    this.retentionDays = options.retentionDays || 0;
    const owned = !options.storePath && !shared && this._owners.length > 0;
    this.storePath = options.storePath || (!owned && this._commonPlace().file) || this._defaultPath();
    // Without an owner the key is the file stem (storage/base.py:155).
    const key = owned ? [this.scope, ...this._ownerNames, this._commonPlace().key].join('/') : path.parse(this.storePath).name;
    const old = owned && userId == null ? this._commonPlace() : undefined;

    // The folder of an owner in a `storeDir` is made by the first save: one that is only read may be read-only.
    if (!this._backend) fs.mkdirSync((owned && this._storeDir) || path.dirname(this.storePath), { recursive: true });

    // stores.py:89-103: fall back to FILE if the backend cannot be used.
    try {
      const afterFile = (this._backend as { afterFile?: boolean } | null)?.afterFile;
      this._store = new JSONStore(this.storePath, this._backend, key, old, afterFile ? new JSONStore(this.storePath, null, key, old) : undefined);
      // Probe the backend once so a broken connection surfaces here, like
      // BaseJSONStore.__init__ (storage/base.py:156) does with `backend.load`.
      if (this._backend) this._backend.load(key);
    } catch (err) {
      void Logger.warn(`Failed to connect to backend: ${(err as Error)?.message ?? err}. Falling back to FILE.`);
      this._backend = null;
      this._store = new JSONStore(this.storePath, null, key, old);
    }
    try {
      this._load();
    } catch (err) {
      // As in Python: it starts empty, and a change is refused as long as the file cannot be read.
      void Logger.warnAlways(`What was learned could not be read from ${this.storePath}: ${(err as Error)?.message ?? err}`);
    }
    if (owned && userId != null && this._entries.size === 0) this._sayUnowned();
    if (this._entries.size > 0 && this._store.readsOld()) {
      sayOnce(`Agent ${agentName} gets its own place for what it learns, with its first change. ` +
        "Set `scope: 'shared'` in `learn` to go on sharing it with the other agents.");
    }
  }

  /** Where entries are that have no owner, or that all share: right in the `storeDir`, or under the name of the store. */
  private _commonPlace(): { file?: string; key: string } {
    return { file: this._storeDir && `${this._storeDir}/${this.storeName}.json`, key: this.storeName };
  }

  /** A user starts empty. Say once where the entries without a user are. */
  private _sayUnowned(): void {
    const backend = this._backend as (LearnStorageBackend & { dbPath?: string }) | null;
    const [, agent] = this._owners;
    try {
      let { file = '', key } = this._commonPlace();
      if (!file && agent !== undefined) file = path.join(folderOfId(path.join(getLearnDir(), this.scope), agent), `${key}.json`);
      if (!(backend ? backend.exists(key) : fs.existsSync(file))) return;
      const place = backend ? `the key ${key}${backend.dbPath ? ` of ${backend.dbPath}` : ''}` : file;
      sayOnce(`What was learned in ${place} was saved without a user, so it is not used for one.` +
        (backend || this._storeDir ? " Set `scope: 'shared'` in `learn` to use it for everyone." : ''));
    } catch {
      /* it is only a hint */
    }
  }

  /** Name of the store, used for file naming (stores.py:106-110). */
  abstract get storeName(): string;

  /** Whether this store has been modified since the last reset (stores.py:112-115). */
  get wasUpdated(): boolean {
    return this._wasUpdated;
  }

  /** stores.py:117-119 */
  resetUpdated(): void {
    this._wasUpdated = false;
  }

  /** Number of active entries (Python reads `store._entries` directly, manager.py:324-329). */
  get entryCount(): number {
    return this._entries.size;
  }

  /** stores.py:121-126 - `<learn dir>/<scope>/<owner>/<storeName>.json`. */
  protected _defaultPath(): string {
    const scope = resolveInside(this._storeDir ?? getLearnDir(), this.scope);
    const [first, agent] = this._ownerNames;
    let base: string;
    if (this._storeDir) base = path.join(scope, ...this._ownerNames);
    // Not the folder with the digest of the user alone: `folderOfId` would then no longer use the folder `Ann`.
    else if (agent) base = path.join(scope, first === this._owners[0] ? first : digestName(`${this._owners[0]}\0agents`), agent);
    else base = folderOfId(scope, this._owners[0] ?? 'default');
    return path.join(base, `${this.storeName}.json`);
  }

  /** stores.py:128-133 */
  protected _load(): void {
    const data = this._store.load();
    if (!data) return; // damaged: what is known here is all there is
    this._entries = new Map(Object.entries(data).map(([k, v]) => [k, LearnEntry.fromDict(v as Record<string, any>)]));
    this._see(data);
  }

  private _see(data: Record<string, any>): void {
    this._seen = new Map(Object.entries(data).map(([k, v]) => [k, JSON.stringify(v)]));
  }

  /** Take over what other programs changed, then `change` and save, while none of them does. */
  private _edit<R>(change: () => R): R {
    return this._store.exclusive(() => {
      const data = this._store.load();
      if (!data) return change(); // damaged: what is known here is all there is
      for (const id of this._seen.keys()) if (!(id in data)) this._entries.delete(id);
      for (const [id, saved] of Object.entries(data)) {
        if (JSON.stringify(saved) === this._seen.get(id)) continue;
        const entry = LearnEntry.fromDict(saved);
        const known = this._entries.get(id);
        if (known) Object.assign(known, entry);
        else this._entries.set(id, entry);
      }
      this._see(data);
      return change();
    });
  }

  /** stores.py:135-137 */
  protected _save(): void {
    const data: Record<string, LearnEntryData> = {};
    for (const [k, v] of this._entries) data[k] = v.toDict();
    if (this._store.save(data)) this._see(data);
  }

  /**
   * Add a new entry with deduplication (stores.py:139-175). An exact
   * (trimmed, case-insensitive) content match returns the existing entry
   * instead of creating a duplicate; supplied metadata is merged into it.
   */
  add(content: string, metadata?: Record<string, any> | null): LearnEntry {
    return this._store.exclusive(() => this._add(content, metadata));
  }

  private _add(content: string, metadata?: Record<string, any> | null): LearnEntry {
    // Re-read on-disk state first so a concurrent writer is not clobbered (stores.py:145-148).
    this._load();
    const normalized = content.trim().toLowerCase();
    for (const existing of this._entries.values()) {
      if (existing.content.trim().toLowerCase() === normalized) {
        if (metadata && Object.keys(metadata).length > 0) {
          Object.assign(existing.metadata, metadata);
          existing.updatedAt = utcNow();
          this._save();
          this._wasUpdated = true;
        }
        return existing;
      }
    }

    // stores.py:162 - `{store_name}_{len}_{timestamp}`; guard against a same-ms collision.
    let entryId = `${this.storeName}_${this._entries.size}_${Date.now() / 1000}`;
    while (this._entries.has(entryId)) entryId = `${entryId}_${Math.random().toString(36).slice(2, 6)}`;
    const entry = new LearnEntry({ id: entryId, content, metadata: metadata ?? {} });
    this._entries.set(entryId, entry);
    // Bounded retention on write; protect the entry just added (stores.py:169-172).
    this.prune(false, entryId);
    this._save();
    this._wasUpdated = true;
    return entry;
  }

  /** Record usage telemetry for retrieved entries (stores.py:177-190). */
  protected _touch(entries: LearnEntry[]): void {
    if (entries.length === 0) return;
    const now = utcNow();
    try {
      this._edit(() => {
        for (const entry of entries) {
          entry.useCount += 1;
          entry.lastUsed = now;
        }
        this._save();
      });
      this._wasUpdated = true;
    } catch (err) {
      // What is known can still be used (Python: "using read-only cached entries").
      void Logger.warn(`Learning store ${this.storePath}: the use of entries was not saved. ${(err as Error)?.message ?? err}`);
    }
  }

  /** stores.py:192-194 */
  get(entryId: string): LearnEntry | null {
    return this._entries.get(entryId) ?? null;
  }

  /** Simple substring search, case-insensitive (stores.py:196-205). */
  search(query: string, limit: number = 10): LearnEntry[] {
    const q = query.toLowerCase();
    const results: LearnEntry[] = [];
    for (const entry of this._entries.values()) {
      if (entry.content.toLowerCase().includes(q)) results.push(entry);
    }
    const sliced = results.slice(0, limit);
    this._touch(sliced);
    return sliced;
  }

  /** All entries, most recently updated first (stores.py:207-213). */
  listAll(limit: number = 100): LearnEntry[] {
    const entries = Array.from(this._entries.values());
    entries.sort((a, b) => (a.updatedAt < b.updatedAt ? 1 : a.updatedAt > b.updatedAt ? -1 : 0));
    const sliced = entries.slice(0, limit);
    this._touch(sliced);
    return sliced;
  }

  /** stores.py:215-226 */
  update(entryId: string, content: string, metadata?: Record<string, any> | null): LearnEntry | null {
    return this._edit(() => {
      const entry = this._entries.get(entryId);
      if (!entry) return null;
      entry.content = content;
      if (metadata && Object.keys(metadata).length > 0) Object.assign(entry.metadata, metadata);
      entry.updatedAt = utcNow();
      this._save();
      this._wasUpdated = true;
      return entry;
    });
  }

  /** stores.py:228-235 */
  delete(entryId: string): boolean {
    return this._edit(() => {
      if (!this._entries.delete(entryId)) return false;
      this._save();
      this._wasUpdated = true;
      return true;
    });
  }

  /** stores.py:237-243 */
  clear(): number {
    return this._edit(() => {
      const count = this._entries.size;
      this._entries = new Map();
      this._save();
      this._wasUpdated = true;
      return count;
    });
  }

  /** Recoverable archive sidecar, `<store>.archive.json` (stores.py:245-247). */
  protected _archivePath(): string {
    const parsed = path.parse(this.storePath);
    return path.join(parsed.dir, `${parsed.name}.archive.json`);
  }

  /**
   * Append evicted entries to the archive; returns `true` only when durably
   * written (stores.py:249-275).
   */
  protected _archive(entries: LearnEntry[]): boolean {
    if (entries.length === 0) return true;
    try {
      const archivePath = this._archivePath();
      let existing: LearnEntryData[] = [];
      if (fs.existsSync(archivePath)) {
        const parsed = JSON.parse(fs.readFileSync(archivePath, 'utf-8'));
        existing = Array.isArray(parsed) ? parsed : [];
      }
      existing.push(...entries.map((e) => e.toDict()));
      fs.mkdirSync(path.dirname(archivePath), { recursive: true });
      fs.writeFileSync(archivePath, JSON.stringify(existing, null, 2), 'utf-8');
      return true;
    } catch (err) {
      void Logger.warn(`Failed to archive pruned entries: ${(err as Error)?.message ?? err}`);
      return false;
    }
  }

  /** Whether an entry exceeds the retention window (stores.py:277-287). */
  protected _isStale(entry: LearnEntry, now: Date): boolean {
    if (this.retentionDays <= 0) return false;
    const reference = entry.lastUsed || entry.updatedAt || entry.createdAt;
    const ref = Date.parse(reference);
    if (Number.isNaN(ref)) return false;
    const ageDays = (now.getTime() - ref) / 86_400_000;
    return ageDays > this.retentionDays;
  }

  /**
   * Archive stale and least-used/oldest excess entries (stores.py:289-343).
   * Returns the number archived; 0 (no-op) when neither limit is configured.
   *
   * @param save      Persist the active store after pruning.
   * @param protectId Entry id that must never be evicted.
   */
  prune(save: boolean = true, protectId: string | null = null): number {
    if (this.maxEntries <= 0 && this.retentionDays <= 0) return 0;
    if (save) {
      return this._edit(() => {
        const count = this.prune(false, protectId);
        if (count > 0) this._save();
        return count;
      });
    }

    const now = new Date();
    const evicted: LearnEntry[] = [];

    // 1. Staleness (stores.py:312-318)
    if (this.retentionDays > 0) {
      for (const [id, entry] of Array.from(this._entries.entries())) {
        if (id === protectId) continue;
        if (this._isStale(entry, now)) {
          this._entries.delete(id);
          evicted.push(entry);
        }
      }
    }

    // 2. Cap: least-used, then oldest (stores.py:320-331)
    if (this.maxEntries > 0 && this._entries.size > this.maxEntries) {
      const candidates = Array.from(this._entries.values()).filter((e) => e.id !== protectId);
      candidates.sort((a, b) => {
        if (a.useCount !== b.useCount) return a.useCount - b.useCount;
        const la = a.lastUsed || '';
        const lb = b.lastUsed || '';
        if (la !== lb) return la < lb ? -1 : 1;
        return a.createdAt < b.createdAt ? -1 : a.createdAt > b.createdAt ? 1 : 0;
      });
      const overflow = this._entries.size - this.maxEntries;
      for (const entry of candidates.slice(0, overflow)) {
        this._entries.delete(entry.id);
        evicted.push(entry);
      }
    }

    if (evicted.length > 0) {
      // Archival is mandatory: restore on failure rather than lose data (stores.py:333-339).
      if (!this._archive(evicted)) {
        for (const entry of evicted) this._entries.set(entry.id, entry);
        return 0;
      }
      this._wasUpdated = true;
    }
    return evicted.length;
  }
}

// ============================================================================
// Concrete stores
// ============================================================================

/** User preferences and profile (stores.py:346-359). */
export class PersonaStore extends BaseStore {
  get storeName(): string {
    return 'persona';
  }

  /** stores.py:353-355 */
  addPreference(preference: string, category: string = 'general'): LearnEntry {
    return this.add(preference, { category, type: 'preference' });
  }

  /** stores.py:357-359 */
  addProfile(profileData: string, aspect: string = 'general'): LearnEntry {
    return this.add(profileData, { aspect, type: 'profile' });
  }
}

/** Observations and learnings (stores.py:362-375). */
export class InsightStore extends BaseStore {
  get storeName(): string {
    return 'insights';
  }

  /** stores.py:369-371 */
  addInsight(insight: string, source: string = 'interaction'): LearnEntry {
    return this.add(insight, { source, type: 'insight' });
  }

  /** stores.py:373-375 */
  addObservation(observation: string, context: string = ''): LearnEntry {
    return this.add(observation, { context, type: 'observation' });
  }
}

/** Session/conversation context (stores.py:378-391). */
export class ThreadStore extends BaseStore {
  get storeName(): string {
    return 'threads';
  }

  /** stores.py:385-387 */
  addThreadSummary(summary: string, threadId: string): LearnEntry {
    return this.add(summary, { thread_id: threadId, type: 'summary' });
  }

  /** stores.py:389-391 */
  addContext(context: string, threadId: string): LearnEntry {
    return this.add(context, { thread_id: threadId, type: 'context' });
  }
}

/** Reusable knowledge patterns (stores.py:394-403). */
export class PatternStore extends BaseStore {
  get storeName(): string {
    return 'patterns';
  }

  /** stores.py:401-403 */
  addPattern(pattern: string, patternType: string = 'general'): LearnEntry {
    return this.add(pattern, { pattern_type: patternType, type: 'pattern' });
  }
}

/** Decision logging (stores.py:406-424). */
export class DecisionStore extends BaseStore {
  get storeName(): string {
    return 'decisions';
  }

  /** stores.py:413-424 */
  addDecision(decision: string, reasoning: string = '', outcome: string = ''): LearnEntry {
    return this.add(decision, { reasoning, outcome, type: 'decision' });
  }
}

/** Outcome signals and feedback (stores.py:427-444). */
export class FeedbackStore extends BaseStore {
  get storeName(): string {
    return 'feedback';
  }

  /** stores.py:434-444 */
  addFeedback(feedback: string, rating: number | null = null, source: string = 'user'): LearnEntry {
    const metadata: Record<string, any> = { source, type: 'feedback' };
    if (rating !== null && rating !== undefined) metadata.rating = rating;
    return this.add(feedback, metadata);
  }
}

/** Self-improvement proposals (stores.py:447-465). */
export class ImprovementStore extends BaseStore {
  get storeName(): string {
    return 'improvements';
  }

  /** stores.py:454-465 */
  addImprovement(proposal: string, area: string = 'general', priority: string = 'medium'): LearnEntry {
    return this.add(proposal, { area, priority, type: 'improvement' });
  }
}
