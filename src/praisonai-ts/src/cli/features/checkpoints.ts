/**
 * Checkpoints - Snapshot session/run state for recovery
 */

import { timerDelay } from '../../utils/timers';

export interface CheckpointData {
  id: string;
  name: string;
  timestamp: Date;
  sessionId?: string;
  runId?: string;
  agentId?: string;
  state: Record<string, any>;
  messages?: any[];
  metadata?: Record<string, any>;
}

export interface CheckpointConfig {
  storage?: CheckpointStorage;
  autoSave?: boolean;
  autoSaveInterval?: number;
  maxCheckpoints?: number;
}

export interface CheckpointStorage {
  save(checkpoint: CheckpointData): Promise<void>;
  load(id: string): Promise<CheckpointData | null>;
  list(): Promise<CheckpointData[]>;
  delete(id: string): Promise<void>;
  clear(): Promise<void>;
}

/**
 * In-memory checkpoint storage
 */
export class MemoryCheckpointStorage implements CheckpointStorage {
  private checkpoints: Map<string, CheckpointData> = new Map();

  async save(checkpoint: CheckpointData): Promise<void> {
    this.checkpoints.set(checkpoint.id, { ...checkpoint });
  }

  async load(id: string): Promise<CheckpointData | null> {
    return this.checkpoints.get(id) || null;
  }

  async list(): Promise<CheckpointData[]> {
    return Array.from(this.checkpoints.values())
      .sort((a, b) => b.timestamp.getTime() - a.timestamp.getTime());
  }

  async delete(id: string): Promise<void> {
    this.checkpoints.delete(id);
  }

  async clear(): Promise<void> {
    this.checkpoints.clear();
  }
}

/**
 * File-based checkpoint storage
 */
export class FileCheckpointStorage implements CheckpointStorage {
  private dirPath: string;

  constructor(dirPath: string) {
    this.dirPath = dirPath;
  }

  private async getFilePath(id: string): Promise<string> {
    const { resolveInside } = await import('../../utils/safe-path');
    return resolveInside(this.dirPath, `${id}.json`);
  }

  async save(checkpoint: CheckpointData): Promise<void> {
    const { writeJson } = await import('../runtime/json-file');
    writeJson(await this.getFilePath(checkpoint.id), checkpoint);
  }

  async load(id: string): Promise<CheckpointData | null> {
    const file = await this.getFilePath(id);
    const { readJson } = await import('../runtime/json-file');
    const data = readJson<CheckpointData | null>(file, null);
    return data && { ...data, timestamp: new Date(data.timestamp) };
  }

  async list(): Promise<CheckpointData[]> {
    try {
      const fs = await import('fs/promises');
      const files = await fs.readdir(this.dirPath);
      const checkpoints: CheckpointData[] = [];

      for (const file of files) {
        if (file.endsWith('.json')) {
          const id = file.replace('.json', '');
          // One damaged file must not hide the others.
          const checkpoint = await this.load(id).catch(() => null);
          if (checkpoint) {
            checkpoints.push(checkpoint);
          }
        }
      }

      return checkpoints.sort((a, b) => b.timestamp.getTime() - a.timestamp.getTime());
    } catch {
      return [];
    }
  }

  async delete(id: string): Promise<void> {
    const fs = await import('fs/promises');
    await fs.rm(await this.getFilePath(id), { force: true });
  }

  async clear(): Promise<void> {
    const checkpoints = await this.list();
    for (const checkpoint of checkpoints) {
      await this.delete(checkpoint.id);
    }
  }
}

/**
 * Checkpoint Manager class
 */
export class CheckpointManager {
  private config: CheckpointConfig;
  private storage: CheckpointStorage;
  private autoSaveTimer?: NodeJS.Timeout;
  private currentState: Record<string, any> = {};

  constructor(config: CheckpointConfig = {}) {
    this.config = {
      autoSave: false,
      autoSaveInterval: 60000, // 1 minute
      maxCheckpoints: 10,
      ...config
    };
    this.storage = config.storage || new MemoryCheckpointStorage();
  }

  /**
   * Create a checkpoint
   */
  async create(name: string, options: Partial<CheckpointData> = {}): Promise<CheckpointData> {
    const checkpoint: CheckpointData = {
      id: `cp_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`,
      name,
      timestamp: new Date(),
      state: { ...this.currentState },
      ...options
    };

    await this.storage.save(checkpoint);
    await this.enforceMaxCheckpoints();

    return checkpoint;
  }

  /**
   * Restore from a checkpoint
   */
  async restore(id: string): Promise<CheckpointData | null> {
    const checkpoint = await this.storage.load(id);
    if (checkpoint) {
      this.currentState = { ...checkpoint.state };
    }
    return checkpoint;
  }

  /**
   * Restore the latest checkpoint
   */
  async restoreLatest(): Promise<CheckpointData | null> {
    const checkpoints = await this.storage.list();
    if (checkpoints.length === 0) return null;
    return this.restore(checkpoints[0].id);
  }

  /**
   * Get a checkpoint by ID
   */
  async get(id: string): Promise<CheckpointData | null> {
    return this.storage.load(id);
  }

  /**
   * List all checkpoints
   */
  async list(): Promise<CheckpointData[]> {
    return this.storage.list();
  }

  /**
   * Delete a checkpoint
   */
  async delete(id: string): Promise<void> {
    await this.storage.delete(id);
  }

  /**
   * Clear all checkpoints
   */
  async clear(): Promise<void> {
    await this.storage.clear();
  }

  /**
   * Update current state
   */
  setState(state: Record<string, any>): void {
    this.currentState = { ...this.currentState, ...state };
  }

  /**
   * Get current state
   */
  getState(): Record<string, any> {
    return { ...this.currentState };
  }

  /**
   * Start auto-save
   */
  startAutoSave(): void {
    if (this.autoSaveTimer) return;
    if (!this.config.autoSave) return;

    this.autoSaveTimer = setInterval(() => {
      this.create('auto-save', { metadata: { auto: true } }).catch((error) => {
        console.error(`The automatic checkpoint could not be saved: ${(error as Error)?.message ?? error}`);
      });
    }, timerDelay(this.config.autoSaveInterval!));
  }

  /**
   * Stop auto-save
   */
  stopAutoSave(): void {
    if (this.autoSaveTimer) {
      clearInterval(this.autoSaveTimer);
      this.autoSaveTimer = undefined;
    }
  }

  /**
   * Enforce maximum checkpoints limit
   */
  private async enforceMaxCheckpoints(): Promise<void> {
    if (!this.config.maxCheckpoints) return;

    const checkpoints = await this.storage.list();
    if (checkpoints.length > this.config.maxCheckpoints) {
      // Delete oldest checkpoints (but keep auto-saves separate)
      const toDelete = checkpoints.slice(this.config.maxCheckpoints);
      for (const checkpoint of toDelete) {
        await this.storage.delete(checkpoint.id);
      }
    }
  }

  /**
   * Export checkpoint to JSON string
   */
  async export(id: string): Promise<string | null> {
    const checkpoint = await this.storage.load(id);
    if (!checkpoint) return null;
    return JSON.stringify(checkpoint, null, 2);
  }

  /**
   * Import checkpoint from JSON string
   */
  async import(json: string): Promise<CheckpointData> {
    const data = JSON.parse(json);
    if (typeof data !== 'object' || data === null || Array.isArray(data)) {
      throw new Error('A checkpoint must be a JSON object, such as {"name": "...", "state": {}}');
    }
    data.name ??= 'imported';
    data.state ??= {};
    data.timestamp = new Date(data.timestamp ?? Date.now());
    if (Number.isNaN(data.timestamp.getTime())) throw new Error('The timestamp of the checkpoint is not a date');
    data.id = `cp_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`; // New ID
    await this.storage.save(data);
    return data;
  }
}

/**
 * Create a checkpoint manager
 */
export function createCheckpointManager(config?: CheckpointConfig): CheckpointManager {
  return new CheckpointManager(config);
}

/**
 * Create file-based checkpoint storage
 */
export function createFileCheckpointStorage(dirPath: string): FileCheckpointStorage {
  return new FileCheckpointStorage(dirPath);
}
