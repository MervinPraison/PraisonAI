/**
 * Session Store - Persistent storage for sessions
 * 
 * Provides in-memory and file-based session storage.
 */

import { randomUUID } from '../utils/uuid';
import { flushBeforeExit, type ExitFlush } from '../utils/exit-flush';
import { getLogger, Logger } from '../utils/logger';
import { timerDelay } from '../utils/timers';

const logger = getLogger('session.store');

/**
 * Session data for storage
 */
export interface StoredSession {
    id: string;
    name?: string;
    data: Record<string, any>;
    metadata: Record<string, any>;
    createdAt: number;
    updatedAt: number;
    expiresAt?: number;
}

/**
 * Store configuration
 */
export interface SessionStoreConfig {
    /** Storage type */
    type?: 'memory' | 'file';
    /** File path for file storage */
    filePath?: string;
    /** Default TTL in ms */
    defaultTTL?: number;
    /** Auto-save interval for file storage */
    autoSaveInterval?: number;
}

/**
 * Session store interface
 */
export interface ISessionStore {
    get(id: string): Promise<StoredSession | null>;
    set(session: StoredSession): Promise<void>;
    delete(id: string): Promise<boolean>;
    list(): Promise<StoredSession[]>;
    clear(): Promise<void>;
}

/**
 * MemorySessionStore - In-memory session storage
 */
export class MemorySessionStore implements ISessionStore {
    protected sessions: Map<string, StoredSession>;
    protected defaultTTL?: number;

    constructor(defaultTTL?: number) {
        this.sessions = new Map();
        this.defaultTTL = defaultTTL;
    }

    /** Called after every change. */
    protected changed(): void {}

    async get(id: string): Promise<StoredSession | null> {
        const session = this.sessions.get(id);
        if (!session) return null;

        // Check expiration
        if (session.expiresAt && Date.now() > session.expiresAt) {
            this.sessions.delete(id);
            this.changed();
            return null;
        }

        return session;
    }

    async set(session: StoredSession): Promise<void> {
        if (!session.expiresAt && this.defaultTTL) {
            session.expiresAt = Date.now() + this.defaultTTL;
        }
        session.updatedAt = Date.now();
        this.sessions.set(session.id, session);
        this.changed();
    }

    async delete(id: string): Promise<boolean> {
        const result = this.sessions.delete(id);
        if (result) this.changed();
        return result;
    }

    async list(): Promise<StoredSession[]> {
        const now = Date.now();
        const sessions: StoredSession[] = [];

        for (const [id, session] of this.sessions) {
            if (session.expiresAt && now > session.expiresAt) {
                this.sessions.delete(id);
                this.changed();
            } else {
                sessions.push(session);
            }
        }

        return sessions;
    }

    async clear(): Promise<void> {
        this.sessions.clear();
        this.changed();
    }
}

/** Expired sessions are left out, and go from the file with the next save. */
const isExpired = ({ expiresAt }: StoredSession) => Boolean(expiresAt && Date.now() > expiresAt);

/**
 * FileSessionStore - File-based session storage
 *
 * The file is read when the store first needs it, so `load()` is optional. A
 * save adds this store's changes to what is in the file by then, so stores in
 * several programs can share one: of two changes to the same session, the last
 * one saved counts.
 */
export class FileSessionStore extends MemorySessionStore {
    private filePath: string;
    private autoSaveInterval?: number;
    private saveTimer?: NodeJS.Timeout;
    private exitSave?: ExitFlush;
    private dirty: boolean = false;
    private saveQueue: Promise<void> = Promise.resolve();
    private pendingSaves: number = 0;
    private loaded: boolean = false;
    /** After clear(), nothing that is in the file is to stay. */
    private wiped: boolean = false;
    /** Each session of the file as it was last read or written, to tell our changes from those of others. */
    private seen: Map<string, string> = new Map();

    constructor(filePath: string, config?: { defaultTTL?: number; autoSaveInterval?: number }) {
        super(config?.defaultTTL);
        this.filePath = filePath;
        this.autoSaveInterval = config?.autoSaveInterval;

        if (this.autoSaveInterval) {
            this.saveTimer = setInterval(() => {
                if (this.dirty && this.pendingSaves === 0) {
                    // Only the background caller handles the rejection here.
                    // save() keeps the snapshot dirty and still rejects to explicit callers.
                    void this.save()
                        .catch(error => logger.warn('Session autosave failed', { error }))
                        .catch(() => { /* A custom log sink must not stop future autosaves. */ });
                }
            }, timerDelay(this.autoSaveInterval));
            // A forgotten close() must neither hang the program nor lose its last changes.
            this.saveTimer.unref?.();
            this.exitSave = flushBeforeExit(() => (this.dirty ? this.save() : undefined));
        }
    }

    protected override changed(): void {
        this.dirty = true;
        this.exitSave?.arm();
    }

    override async get(id: string): Promise<StoredSession | null> {
        await this.loadOnce();
        return super.get(id);
    }

    override async delete(id: string): Promise<boolean> {
        await this.loadOnce();
        return super.delete(id);
    }

    override async list(): Promise<StoredSession[]> {
        await this.loadOnce();
        return super.list();
    }

    override async clear(): Promise<void> {
        this.loaded = true;
        this.wiped = true;
        return super.clear();
    }

    /** Read the file again. Changes that were not saved are dropped. */
    async load(): Promise<void> {
        await this.inTurn(async () => {
            const { sessions, damaged } = await this.read();
            this.sessions.clear();
            this.seen.clear();
            this.wiped = false;
            this.takeOver(sessions);
            if (damaged) await this.sayDamaged();
        });
    }

    private async loadOnce(): Promise<void> {
        if (this.loaded) return;
        await this.inTurn(async () => {
            if (this.loaded) return;
            const { sessions, damaged } = await this.read();
            if (this.loaded) return; // cleared meanwhile
            this.takeOver(sessions);
            if (damaged) await this.sayDamaged();
        });
    }

    private async sayDamaged(): Promise<void> {
        await Logger.warnAlways(`The session file ${this.filePath} is damaged, so its sessions are missing. The next save keeps it under another name.`);
    }

    /** One after the other: reading and saving share what they know of the file. */
    private inTurn(work: () => Promise<void>): Promise<void> {
        const done = this.saveQueue.then(work);
        // Keep the queue usable after a failure, while this caller still sees it.
        this.saveQueue = done.catch(() => {});
        return done;
    }

    /** What the file holds. An error other than a missing file is thrown: what cannot be read must not be replaced. */
    private async read(): Promise<{ sessions?: StoredSession[]; damaged?: boolean }> {
        const fs = await import('fs').then(m => m.promises);
        let text: string;
        try {
            text = await fs.readFile(this.filePath, 'utf-8');
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
            return {};
        }
        if (!text.trim()) return {};
        try {
            const sessions = JSON.parse(text);
            if (Array.isArray(sessions) && sessions.every(one => one?.id !== undefined)) return { sessions };
        } catch { /* reported by the caller */ }
        return { damaged: true };
    }

    /** Take over what others changed in the file. What this store changed itself stays, and all of it when there is no file. */
    private takeOver(inFile?: StoredSession[]): void {
        this.loaded = true;
        const before = this.seen;
        this.seen = new Map();
        if (!inFile) return;
        const known = new Map(this.sessions);
        const isOurs = (id: string) => {
            const session = known.get(id);
            return session ? JSON.stringify(session) !== before.get(id) : before.has(id);
        };
        this.sessions.clear();
        for (const session of inFile) {
            const text = JSON.stringify(session);
            this.seen.set(session.id, text);
            const now = text === before.get(session.id) || isOurs(session.id) ? known.get(session.id) : session;
            if (now && (now !== session || !isExpired(session))) this.sessions.set(session.id, now);
        }
        for (const [id, session] of known) {
            if (!this.seen.has(id) && isOurs(id)) this.sessions.set(id, session);
        }
    }

    private async snapshotTarget(
        fs: typeof import('fs/promises'),
        path: typeof import('path'),
    ): Promise<string> {
        let candidate = this.filePath;
        for (let links = 0; links <= 40; links++) {
            // Resolve the directory first so the filesystem handles symlinks and '..' in order.
            const parent = await fs.realpath(path.dirname(candidate));
            const trailingSeparator = candidate.endsWith('/') || candidate.endsWith(path.sep);
            const target = path.join(parent, path.basename(candidate)) + (trailingSeparator ? path.sep : '');
            const entry = await fs.lstat(target).catch((error: NodeJS.ErrnoException) => {
                if (error.code !== 'ENOENT') throw error;
                return undefined;
            });
            if (!entry?.isSymbolicLink()) return target;

            const link = await fs.readlink(target);
            // A relative link is relative to its own parent, and must retain any '..'.
            candidate = path.isAbsolute(link) ? link : `${parent}${path.sep}${link}`;
        }
        throw Object.assign(new Error(`Too many symbolic links for session file: ${this.filePath}`), { code: 'ELOOP' });
    }

    async save(): Promise<void> {
        this.pendingSaves++;
        try {
            await this.inTurn(async () => {
                const fs = await import('fs').then(m => m.promises);
                const path = await import('path');
                const { keepDamaged, withLock } = await import('../cli/runtime/json-file');
                const targetPath = await this.snapshotTarget(fs, path);
                const kept = await withLock(targetPath, async () => {
                    const { sessions, damaged } = await this.read();
                    const { wiped } = this;
                    this.takeOver(wiped ? undefined : sessions);
                    this.wiped = false;
                    const saved = Array.from(this.sessions.values());
                    const data = JSON.stringify(saved, null, 2);
                    const seen = new Map(saved.map(session => [session.id, JSON.stringify(session)]));
                    // Only this snapshot is clean; mutations during the write stay dirty.
                    this.dirty = false;
                    const tempPath = path.join(path.dirname(targetPath), `.praison-session-${randomUUID()}.tmp`);
                    let written = false;
                    try {
                        await fs.writeFile(tempPath, data, { flag: 'wx', mode: 0o600 });
                        written = true;
                        const damagedCopy = damaged ? keepDamaged(targetPath) : undefined;
                        await fs.rename(tempPath, targetPath);
                        this.seen = seen;
                        return damagedCopy;
                    } catch (error) {
                        this.wiped ||= wiped;
                        // A failed exclusive open may have found a file owned by another save.
                        if (written || (error as NodeJS.ErrnoException).code !== 'EEXIST') {
                            await fs.rm(tempPath, { force: true }).catch(() => {});
                        }
                        throw error;
                    }
                });
                if (kept) await Logger.warnAlways(`The damaged session file ${this.filePath} is now ${kept}, and a new one was started.`);
            });
        } catch (error) {
            this.dirty = true;
            throw error;
        } finally {
            this.pendingSaves--;
        }
    }

    async close(): Promise<void> {
        if (this.saveTimer) {
            clearInterval(this.saveTimer);
            this.exitSave?.cancel();
        }
        await this.saveQueue;
        if (this.dirty) {
            await this.save();
        }
    }
}

/**
 * Create session store
 */
export function createSessionStore(config?: SessionStoreConfig): ISessionStore {
    if (config?.type === 'file' && config.filePath) {
        return new FileSessionStore(config.filePath, config);
    }
    return new MemorySessionStore(config?.defaultTTL);
}

/**
 * Create new stored session
 */
export function createStoredSession(data?: Record<string, any>, metadata?: Record<string, any>): StoredSession {
    return {
        id: randomUUID(),
        data: data ?? {},
        metadata: metadata ?? {},
        createdAt: Date.now(),
        updatedAt: Date.now(),
    };
}

// Default export
export default { MemorySessionStore, FileSessionStore, createSessionStore };
