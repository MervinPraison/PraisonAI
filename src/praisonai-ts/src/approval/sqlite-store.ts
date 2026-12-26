/**
 * Open approvals and the record of all decisions, in a SQLite file.
 *
 * ```ts
 * import { ApprovalStore } from 'praisonai/approval/sqlite-store';   // needs better-sqlite3, or Node >= 22.13
 * new WebSocketGateway({ agents, approvalStore: new ApprovalStore() });
 * ```
 *
 * Python parity: praisonai_bot/bots/_approval_store.py. Both languages can use
 * the same file, also at the same time. As there, each call opens the file and
 * closes it again, so there is nothing to close.
 *
 * What is kept: the tool, its arguments and the context as they are, and the
 * decision with who gave it, for `ttlSeconds` after the decision. A file made
 * here can be read by its owner only; the rights of an existing file stay.
 */
import * as fs from 'fs/promises';
import { homedir } from 'os';
import { dirname, join, resolve } from 'path';
import { openWithAnyDriver, type SqliteConnection } from '../db/sqlite-driver';
import { Logger } from '../utils/logger';
import type { ApprovalBackendDecision, ApprovalBackendRequest } from './backends';
import type { ApprovalStoreProtocol, StoredApproval } from './store';
import { decisionFromJson, decisionToJson, requestFromJson, requestToJson } from './store-json';

export interface ApprovalStoreOptions {
  /** Seconds a decided question is kept. Default: 7 days. */
  ttlSeconds?: number;
}

const TABLE = `CREATE TABLE IF NOT EXISTS pending_approvals (
  approval_id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  expires_at REAL NOT NULL,
  request TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  decision TEXT,
  approver TEXT,
  resolved_at REAL
);
CREATE INDEX IF NOT EXISTS idx_appr_status ON pending_approvals(status);
CREATE INDEX IF NOT EXISTS idx_appr_expires ON pending_approvals(expires_at);`;

/** How long a call waits while another process writes. */
const BUSY_MS = 4000;
/** An answer given in the last moment may be written a little later, so other processes close a question only after this. */
const GRACE_SECONDS = 10;

const now = (): number => Date.now() / 1000;
const isBusy = (error: any): boolean => /^SQLITE_(BUSY|LOCKED)/.test(String(error?.code)) || /database( table)? is locked/i.test(String(error?.message));
const changes = (result: unknown): number => Number((result as { changes?: number | bigint }).changes ?? 0);

export class ApprovalStore implements ApprovalStoreProtocol {
  readonly path: string;
  readonly ttlSeconds: number;
  /** Rows that were already reported as unreadable. */
  private readonly unreadable = new Set<string>();

  /** @param path Default: `~/.praisonai/state/approvals.sqlite`, the file of the Python gateway. */
  constructor(path?: string, { ttlSeconds = 7 * 86400 }: ApprovalStoreOptions = {}) {
    if (path !== undefined && (typeof path !== 'string' || !path.trim() || path === ':memory:')) throw new Error('ApprovalStore needs the path of a file.');
    if (!(ttlSeconds >= 0)) throw new Error('ttlSeconds must be a number of seconds, 0 or more.');
    this.path = resolve(path?.replace(/^~(?=$|[\\/])/, homedir())
      ?? join(process.env.PRAISONAI_HOME || join(homedir(), '.praisonai'), 'state', 'approvals.sqlite'));
    this.ttlSeconds = ttlSeconds;
  }

  async persist(approvalId: string, request: ApprovalBackendRequest, { expiresAt }: { expiresAt: number }): Promise<void> {
    const text = requestToJson(request);
    const known = await this.use((db) => {
      db.exec('BEGIN IMMEDIATE');
      const time = now();
      this.expire(db, time, time - GRACE_SECONDS);
      db.prepare("DELETE FROM pending_approvals WHERE status != 'pending' AND resolved_at IS NOT NULL AND resolved_at <= ?").run(time - this.ttlSeconds);
      const row = db.prepare('SELECT status, request FROM pending_approvals WHERE approval_id = ?').get(approvalId);
      if (!row) {
        db.prepare("INSERT INTO pending_approvals (approval_id, ts, expires_at, request, status) VALUES (?, ?, ?, ?, 'pending')")
          .run(approvalId, time, expiresAt, text);
      }
      db.exec('COMMIT');
      return row;
    });
    if (known && !(known.status === 'pending' && known.request === text)) {
      void Logger.warnAlways(`ApprovalStore: there is another request with the id ${approvalId} (${known.status}). It is kept, and the new one is not saved.`);
    }
  }

  async listPending(): Promise<Array<[string, ApprovalBackendRequest]>> {
    const rows = await this.use((db) => db.prepare(
      "SELECT approval_id, request FROM pending_approvals WHERE status = 'pending' AND expires_at > ? ORDER BY ts",
    ).all(now()));
    return rows.flatMap(({ approval_id: id, request }): Array<[string, ApprovalBackendRequest]> => {
      try {
        return [[id, requestFromJson(request)]];
      } catch (error) {
        if (!this.unreadable.has(id)) void Logger.warnAlways(`ApprovalStore: the request ${id} is left out, because it cannot be read: ${(error as Error).message}`);
        this.unreadable.add(id);
        return [];
      }
    });
  }

  async resolve(approvalId: string, decision: ApprovalBackendDecision): Promise<boolean> {
    const terminal = String(decision.metadata?.terminal);
    const status = ['approved', 'denied', 'expired'].includes(terminal) ? terminal : decision.approved === true ? 'approved' : 'denied';
    // One statement, so that of two decisions only the first finds the row open, also from two processes.
    return await this.use((db) => changes(db.prepare(
      "UPDATE pending_approvals SET status = ?, decision = ?, approver = ?, resolved_at = ? WHERE approval_id = ? AND status = 'pending'",
    ).run(status, decisionToJson(decision), decision.approver ?? null, now(), approvalId))) > 0;
  }

  async get(approvalId: string): Promise<StoredApproval | null> {
    const row = await this.use((db) => db.prepare('SELECT * FROM pending_approvals WHERE approval_id = ?').get(approvalId));
    return row ? {
      approvalId, ts: row.ts, expiresAt: row.expires_at, request: requestFromJson(row.request), status: row.status,
      decision: row.decision ? decisionFromJson(row.decision) : null, approver: row.approver, resolvedAt: row.resolved_at,
    } : null;
  }

  /** Mark the open questions whose time is over as `'expired'`. Gives how many there were. */
  expireOverdue(): Promise<number> {
    return this.use((db) => this.expire(db, now(), now()));
  }

  /** Questions that can still be answered. */
  pendingCount(): Promise<number> {
    return this.count("status = 'pending' AND expires_at > ?", now());
  }

  /** Questions whose time is over and that nobody closed. */
  staleCount(): Promise<number> {
    return this.count("status = 'pending' AND expires_at <= ?", now());
  }

  /** All that is kept, open and decided. */
  size(): Promise<number> {
    return this.count();
  }

  /** Delete everything. Gives how much it was. */
  purge(): Promise<number> {
    return this.use((db) => changes(db.prepare('DELETE FROM pending_approvals').run()));
  }

  private count(where = 'TRUE', ...values: number[]): Promise<number> {
    return this.use((db) => Number(db.prepare(`SELECT COUNT(*) AS n FROM pending_approvals WHERE ${where}`).get(...values).n));
  }

  private expire(db: SqliteConnection, time: number, before: number): number {
    return changes(db.prepare("UPDATE pending_approvals SET status = 'expired', resolved_at = ? WHERE status = 'pending' AND expires_at <= ?").run(time, before));
  }

  /** Work that a locked file stopped is done again, so it has to be one statement or a transaction. */
  private async use<T>(work: (db: SqliteConnection) => T): Promise<T> {
    await this.makeFile();
    for (const end = performance.now() + BUSY_MS; ;) {
      const { connection } = await openWithAnyDriver(this.path);
      try {
        // The drivers wait for a lock without letting anything else run, so the waiting is done here.
        connection.exec('PRAGMA busy_timeout = 0');
        connection.exec('PRAGMA journal_mode = WAL');
        connection.exec('PRAGMA synchronous = NORMAL');
        connection.exec(TABLE);
        return work(connection);
      } catch (error) {
        if (!isBusy(error) || performance.now() > end) throw error;
      } finally {
        connection.close();
      }
      await new Promise((again) => setTimeout(again, 10 + Math.random() * 40));
    }
  }

  /** For its owner only, because arguments may be private. SQLite gives its two other files the same rights. */
  private async makeFile(): Promise<void> {
    await fs.mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    try {
      // Only when it is not there: to open and close it beside SQLite would end SQLite's locks.
      await (await fs.open(this.path, 'wx', 0o600)).close();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    }
  }
}
