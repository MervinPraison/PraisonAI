/**
 * Session Store - Persistent storage for sessions
 * 
 * Provides in-memory and file-based session storage.
 */

import { randomUUID } from '../utils/uuid';
import { flushBeforeExit, type ExitFlush } from '../utils/exit-flush';
import { getLogger } from '../utils/logger';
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
    private sessions: Map<string, StoredSession>;
    private defaultTTL?: number;

    constructor(defaultTTL?: number) {
        this.sessions = new Map();
        this.defaultTTL = defaultTTL;
    }

    async get(id: string): Promise<StoredSession | null> {
        const session = this.sessions.get(id);
        if (!session) return null;

        // Check expiration
        if (session.expiresAt && Date.now() > session.expiresAt) {
            this.sessions.delete(id);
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
    }

    async delete(id: string): Promise<boolean> {
        return this.sessions.delete(id);
    }

    async list(): Promise<StoredSession[]> {
        const now = Date.now();
        const sessions: StoredSession[] = [];

        for (const [id, session] of this.sessions) {
            if (session.expiresAt && now > session.expiresAt) {
                this.sessions.delete(id);
            } else {
                sessions.push(session);
            }
        }

        return sessions;
    }

    async clear(): Promise<void> {
        this.sessions.clear();
    }
}

/**
 * FileSessionStore - File-based session storage
 */
export class FileSessionStore implements ISessionStore {
    private filePath: string;
    private sessions: Map<string, StoredSession>;
    private defaultTTL?: number;
    private autoSaveInterval?: number;
    private saveTimer?: NodeJS.Timeout;
    private exitSave?: ExitFlush;
    private dirty: boolean = false;
    private saveQueue: Promise<void> = Promise.resolve();
    private pendingSaves: number = 0;

    constructor(filePath: string, config?: { defaultTTL?: number; autoSaveInterval?: number }) {
        this.filePath = filePath;
        this.sessions = new Map();
        this.defaultTTL = config?.defaultTTL;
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

    private changed(): void {
        this.dirty = true;
        this.exitSave?.arm();
    }

    async load(): Promise<void> {
        try {
            const fs = await import('fs').then(m => m.promises);
            const data = await fs.readFile(this.filePath, 'utf-8');
            const sessions = JSON.parse(data) as StoredSession[];

            this.sessions.clear();
            const now = Date.now();

            for (const session of sessions) {
                if (!session.expiresAt || now <= session.expiresAt) {
                    this.sessions.set(session.id, session);
                }
            }
        } catch {
            // File doesn't exist or invalid, start fresh
            this.sessions.clear();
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
        const saving = this.saveQueue.then(async () => {
            const fs = await import('fs').then(m => m.promises);
            const path = await import('path');
            const data = JSON.stringify(Array.from(this.sessions.values()), null, 2);
            // Only this snapshot is clean; mutations during the write stay dirty.
            this.dirty = false;
            let tempPath: string | undefined;
            let written = false;
            try {
                const targetPath = await this.snapshotTarget(fs, path);
                tempPath = path.join(path.dirname(targetPath), `.praison-session-${randomUUID()}.tmp`);
                await fs.writeFile(tempPath, data, { flag: 'wx', mode: 0o600 });
                written = true;
                await fs.rename(tempPath, targetPath);
            } catch (error) {
                this.dirty = true;
                // A failed exclusive open may have found a file owned by another save.
                if (tempPath && (written || (error as NodeJS.ErrnoException).code !== 'EEXIST')) {
                    await fs.rm(tempPath, { force: true }).catch(() => {});
                }
                throw error;
            }
        });
        // Keep the queue usable after a failure, while this caller still sees it.
        this.saveQueue = saving.catch(() => {});
        try {
            await saving;
        } finally {
            this.pendingSaves--;
        }
    }

    async get(id: string): Promise<StoredSession | null> {
        const session = this.sessions.get(id);
        if (!session) return null;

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
