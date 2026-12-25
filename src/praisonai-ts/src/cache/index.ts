/**
 * Cache System - In-memory and persistent caching for agents
 * Inspired by mastra's cache module
 */

export interface CacheConfig {
  name?: string;
  ttl?: number; // Time to live in milliseconds
  maxSize?: number; // Maximum number of entries
}

export interface CacheEntry<T = any> {
  value: T;
  createdAt: number;
  expiresAt?: number;
  /** The exact key, when it was saved to a file. */
  key?: string;
}

/**
 * Abstract base class for cache implementations
 */
export abstract class BaseCache {
  readonly name: string;
  
  constructor(config: CacheConfig = {}) {
    this.name = config.name || 'cache';
  }

  abstract get<T = any>(key: string): Promise<T | undefined>;
  abstract set<T = any>(key: string, value: T, ttl?: number): Promise<void>;
  abstract delete(key: string): Promise<boolean>;
  abstract clear(): Promise<void>;
  abstract has(key: string): Promise<boolean>;
  abstract keys(): Promise<string[]>;
  abstract size(): Promise<number>;
  
  // List operations
  abstract listPush<T = any>(key: string, value: T): Promise<void>;
  abstract listLength(key: string): Promise<number>;
  abstract listRange<T = any>(key: string, start: number, end?: number): Promise<T[]>;
}

/**
 * In-memory cache implementation
 */
export class MemoryCache extends BaseCache {
  private cache: Map<string, CacheEntry> = new Map();
  private lists: Map<string, any[]> = new Map();
  private ttl?: number;
  private maxSize?: number;
  private nextExpiry = Infinity;

  constructor(config: CacheConfig = {}) {
    super(config);
    this.ttl = config.ttl;
    this.maxSize = config.maxSize;
  }

  async get<T = any>(key: string): Promise<T | undefined> {
    const entry = this.cache.get(key);
    if (!entry) return undefined;
    
    // Check expiration
    if (entry.expiresAt !== undefined && Date.now() > entry.expiresAt) {
      this.cache.delete(key);
      return undefined;
    }
    
    return entry.value as T;
  }

  private purgeExpired(now: number): void {
    if (now <= this.nextExpiry) return;
    this.nextExpiry = Infinity;
    for (const [key, entry] of this.cache) {
      if (entry.expiresAt === undefined) continue;
      if (now > entry.expiresAt) this.cache.delete(key);
      else this.nextExpiry = Math.min(this.nextExpiry, entry.expiresAt);
    }
  }

  async set<T = any>(key: string, value: T, ttl?: number): Promise<void> {
    const now = Date.now();
    if (this.maxSize && this.cache.size >= this.maxSize) this.purgeExpired(now);
    // Enforce max size
    if (this.maxSize && this.cache.size >= this.maxSize && !this.cache.has(key)) {
      // Remove oldest entry
      const firstKey = this.cache.keys().next().value;
      if (firstKey !== undefined) this.cache.delete(firstKey);
    }

    const effectiveTtl = ttl ?? this.ttl;
    const entry: CacheEntry<T> = {
      value,
      createdAt: now,
      expiresAt: effectiveTtl ? now + effectiveTtl : undefined
    };

    this.cache.set(key, entry);
    if (entry.expiresAt !== undefined) this.nextExpiry = Math.min(this.nextExpiry, entry.expiresAt);
  }

  async delete(key: string): Promise<boolean> {
    const deletedValue = this.cache.delete(key);
    const deletedList = this.lists.delete(key);
    return deletedValue || deletedList;
  }

  async clear(): Promise<void> {
    this.cache.clear();
    this.lists.clear();
    this.nextExpiry = Infinity;
  }

  async has(key: string): Promise<boolean> {
    const entry = this.cache.get(key);
    if (!entry) return false;
    if (entry.expiresAt !== undefined && Date.now() > entry.expiresAt) {
      this.cache.delete(key);
      return false;
    }
    return true;
  }

  async keys(): Promise<string[]> {
    this.purgeExpired(Date.now());
    return Array.from(this.cache.keys());
  }

  async size(): Promise<number> {
    this.purgeExpired(Date.now());
    return this.cache.size;
  }

  async listPush<T = any>(key: string, value: T): Promise<void> {
    if (!this.lists.has(key)) {
      this.lists.set(key, []);
    }
    this.lists.get(key)!.push(value);
  }

  async listLength(key: string): Promise<number> {
    return this.lists.get(key)?.length ?? 0;
  }

  async listRange<T = any>(key: string, start: number, end?: number): Promise<T[]> {
    const list = this.lists.get(key) ?? [];
    return list.slice(start, end) as T[];
  }
}

/**
 * File-based cache implementation
 */
export class FileCache extends BaseCache {
  private cacheDir: string;
  private ttl?: number;
  private fs: any;
  private path: any;
  private names!: typeof import('./file-key');
  private listQueues: Map<string, Promise<void>> = new Map();

  constructor(config: CacheConfig & { cacheDir?: string } = {}) {
    super(config);
    this.cacheDir = config.cacheDir || '.cache';
    this.ttl = config.ttl;
  }

  private async ensureDir(): Promise<void> {
    if (!this.fs) {
      this.names = await import('./file-key');
      this.path = await import('path');
      this.fs = await import('fs/promises');
    }
    try {
      await this.fs.mkdir(this.cacheDir, { recursive: true });
    } catch {}
  }

  private getFilePath(key: string): string {
    return this.path.join(this.cacheDir, this.names.cacheFileName(key));
  }

  async get<T = any>(key: string): Promise<T | undefined> {
    try {
      return await this.read<T>(key);
    } catch {
      return undefined;
    }
  }

  /** The value, or `undefined` where there is none or a damaged one. Throws when it cannot be read. */
  private async read<T>(key: string): Promise<T | undefined> {
    await this.ensureDir();
    try {
      const data = await this.fs.readFile(this.getFilePath(key), 'utf-8');
      const entry: CacheEntry<T> = JSON.parse(data);
      // Some disks ignore case: "Key" and "key" are then one file
      if (entry.key !== undefined && entry.key !== key) return undefined;
      if (entry.expiresAt && Date.now() > entry.expiresAt) {
        await this.delete(key);
        return undefined;
      }
      return entry.value;
    } catch (error) {
      if (error instanceof SyntaxError || (error as NodeJS.ErrnoException).code === 'ENOENT') return undefined;
      throw error;
    }
  }

  async set<T = any>(key: string, value: T, ttl?: number): Promise<void> {
    await this.ensureDir();
    const effectiveTtl = ttl ?? this.ttl;
    const entry: CacheEntry<T> = {
      key,
      value,
      createdAt: Date.now(),
      expiresAt: effectiveTtl ? Date.now() + effectiveTtl : undefined
    };
    await this.fs.writeFile(this.getFilePath(key), JSON.stringify(entry));
  }

  async delete(key: string): Promise<boolean> {
    await this.ensureDir();
    try {
      await this.fs.unlink(this.getFilePath(key));
      return true;
    } catch {
      return false;
    }
  }

  async clear(): Promise<void> {
    await this.ensureDir();
    try {
      const files = await this.fs.readdir(this.cacheDir);
      await Promise.all(
        files.filter((f: string) => f.endsWith('.json'))
          .map((f: string) => this.fs.unlink(this.path.join(this.cacheDir, f)))
      );
    } catch {}
  }

  async has(key: string): Promise<boolean> {
    return (await this.get(key)) !== undefined;
  }

  async keys(): Promise<string[]> {
    await this.ensureDir();
    try {
      const files: string[] = await this.fs.readdir(this.cacheDir);
      const keys = await Promise.all(files.filter(f => f.endsWith('.json')).map(async f =>
        this.names.plainCacheKey(f) ?? await this.readKey(f)));
      return keys.filter((key): key is string => key !== undefined);
    } catch {
      return [];
    }
  }

  private async readKey(file: string): Promise<string | undefined> {
    try {
      return JSON.parse(await this.fs.readFile(this.path.join(this.cacheDir, file), 'utf-8')).key;
    } catch {
      return undefined; // Removed or half-written since the directory was read
    }
  }

  async size(): Promise<number> {
    await this.ensureDir();
    try {
      return (await this.fs.readdir(this.cacheDir)).filter((f: string) => f.endsWith('.json')).length;
    } catch {
      return 0;
    }
  }

  async listPush<T = any>(key: string, value: T): Promise<void> {
    // Serialize the full read/modify/write operation for this instance and key.
    // A failed append must not block subsequent appends.
    const previous = this.listQueues.get(key) ?? Promise.resolve();
    const next = previous.catch(() => {}).then(async () => {
      const list = (await this.read<T[]>(`list_${key}`)) || [];
      list.push(value);
      await this.set(`list_${key}`, list);
    });
    this.listQueues.set(key, next);
    try {
      await next;
    } finally {
      if (this.listQueues.get(key) === next) this.listQueues.delete(key);
    }
  }

  async listLength(key: string): Promise<number> {
    const list = (await this.get<any[]>(`list_${key}`)) || [];
    return list.length;
  }

  async listRange<T = any>(key: string, start: number, end?: number): Promise<T[]> {
    const list = (await this.get<T[]>(`list_${key}`)) || [];
    return list.slice(start, end);
  }
}

// Factory functions
export function createMemoryCache(config?: CacheConfig): MemoryCache {
  return new MemoryCache(config);
}

export function createFileCache(config?: CacheConfig & { cacheDir?: string }): FileCache {
  return new FileCache(config);
}
