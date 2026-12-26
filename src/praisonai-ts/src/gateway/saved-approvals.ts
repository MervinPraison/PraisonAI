/**
 * The open questions of a gateway in an `ApprovalStoreProtocol`: written before
 * they are asked, closed with the decision, and found again after a restart.
 *
 * A store that fails or does not answer never stops an approval: it is logged
 * once, and the question is asked as without a store.
 */
import { randomUUID } from 'crypto';
import { readFileSync } from 'fs';
import { hostname } from 'os';
import { approvalDecision, type ApprovalBackendDecision, type ApprovalBackendRequest } from '../approval/backends';
import type { ApprovalStoreProtocol, StoredApproval } from '../approval/store';
import { redactError } from '../observability/redact';
import { Logger } from '../utils/logger';

/** How long an approval waits for the store. */
const LIMIT_MS = 5000;
/** The field of `request.context` that says which gateway asked. */
const OWNER = 'praisonai_gateway';

interface Owner { id: string; pid: number; host: string; started: string | null; agent_id: string | null }

/** A question that another gateway asked, or this one before it was restarted. */
export interface SavedQuestion {
  id: string;
  request: ApprovalBackendRequest;
  /** Milliseconds since 1970, as `expiresAt`. */
  createdAt: number;
  expiresAt?: number;
  agentId?: string;
  /** What an operator is told. */
  note: string;
}

/**
 * The durable run a question belongs to, when the request says so in
 * `context.durable_run_id`. Such a run can go on in another process, so its
 * questions stay open when the gateway stops. All others are closed.
 */
export function durableRunOf(request: ApprovalBackendRequest): string | undefined {
  const id = request.context?.durable_run_id;
  return typeof id === 'string' && id ? id : undefined;
}

/** The gateways of this process that run. */
const running = new Set<string>();

/** When the process `pid` started, where the system tells: a number may be given to another process later. Null for one that has ended. */
function startOf(pid: number): string | null {
  try {
    const stat = readFileSync(`/proc/${pid}/stat`, 'utf8');
    const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
    return fields[0] === 'Z' ? null : fields[19] ?? null;
  } catch {
    return null;
  }
}

/** Whether the gateway that asked still runs; undefined when that cannot be known from here. */
function isRunning(owner: Partial<Owner> | undefined): boolean | undefined {
  if (!owner || owner.host !== hostname() || !Number.isInteger(owner.pid) || owner.pid! <= 0) return undefined;
  if (owner.pid === process.pid) return running.has(String(owner.id));
  try {
    process.kill(owner.pid!, 0);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EPERM') return false;
  }
  return typeof owner.started !== 'string' || owner.started === startOf(owner.pid!);
}

function ownerOf(request: ApprovalBackendRequest): Partial<Owner> | undefined {
  const owner = request.context?.[OWNER];
  return owner !== null && typeof owner === 'object' ? owner as Partial<Owner> : undefined;
}

export class SavedApprovals {
  private readonly me = { id: randomUUID(), pid: process.pid, host: hostname(), started: startOf(process.pid) };
  /** The questions that were written; `late` is there while a store still writes one after the time limit. */
  private readonly written = new Map<string, { isDurable: boolean; late?: Promise<unknown> }>();
  private readonly working = new Set<Promise<unknown>>();
  /** Calls the store has not answered in time. Until it does, nothing waits for it. */
  private stuck = 0;
  private answered: Promise<unknown> = Promise.resolve();
  private reported = false;
  private stopped = false;

  constructor(private readonly store: ApprovalStoreProtocol) {
    running.add(this.me.id);
  }

  /**
   * Write a question before it is asked. Never rejects. `isWanted` is asked afterwards: when the
   * turn is over by then, the question is closed again.
   */
  persist(id: string, request: ApprovalBackendRequest, turn: { sessionId: string; agentId: string } | undefined, expiresAt: number, isWanted: () => boolean): Promise<void> {
    return this.track(async () => {
      if (this.stuck) return;
      const owner: Owner = { ...this.me, agent_id: turn?.agentId ?? null };
      const row = { ...request, approvalId: id, sessionId: turn?.sessionId ?? request.sessionId, context: { ...request.context, [OWNER]: owner } };
      let writing: Promise<unknown> | undefined;
      const done = await this.ask(() => (writing = this.store.persist(id, row, { expiresAt: expiresAt / 1000 })));
      const isDurable = durableRunOf(request) !== undefined;
      if (done) this.written.set(id, { isDurable });
      else if (this.stuck) this.written.set(id, { isDurable, late: writing });
      if (!isWanted()) await this.close(id, approvalDecision({ approved: false, reason: 'The turn is over.', approver: 'gateway' }));
    });
  }

  /**
   * Record how a question of this gateway was decided, and give the decision that counts: another
   * gateway on the same store may have been first. With `isFinal` nothing but this one can count.
   */
  record(id: string, decision: ApprovalBackendDecision, isFinal: boolean): Promise<ApprovalBackendDecision> {
    return this.track(async () => {
      if (await this.close(id, decision) !== false || isFinal) return decision;
      // What a person here refused does not run, whatever was recorded first.
      if (!decision.approved && decision.approver !== 'gateway') return decision;
      const { get } = this.store;
      const found = get && await this.ask(() => get.call(this.store, id));
      // Somebody deleted the row, so nobody else has decided.
      if (found?.value === null) return decision;
      // Who approved it was told that it starts nothing. So it does not, and a yes here is still needed.
      if (found?.value.decision?.approved && found.value.decision.metadata.orphaned) return decision;
      return theirs(found?.value) ?? (decision.approved ? approvalDecision({ approved: false, reason: 'The request was closed elsewhere before this answer.', approver: 'gateway' }) : decision);
    });
  }

  /** Whether the row was open and is closed now. Undefined when the store cannot say. */
  private async close(id: string, decision: ApprovalBackendDecision): Promise<boolean | undefined> {
    const row = this.written.get(id);
    if (!row) return undefined;
    this.written.delete(id);
    if (this.stopped && row.isDurable) return undefined;
    if (row.late || this.stuck) {
      // Closed whenever the store gets to it. The approval does not wait.
      void Promise.allSettled([row.late, this.answered]).then(() => this.store.resolve(id, withEnd(decision))).catch(() => undefined);
      return undefined;
    }
    return (await this.ask(() => this.store.resolve(id, withEnd(decision))))?.value;
  }

  /** The open questions that no running gateway asks. Undefined when the store cannot say. Never rejects. */
  async orphans(isKnown: (id: string) => boolean): Promise<{ open: Set<string>; found: SavedQuestion[] } | undefined> {
    const pending = await this.ask(() => this.store.listPending());
    if (!pending) return undefined;
    const open = new Set<string>();
    const found: SavedQuestion[] = [];
    for (const [id, request] of pending.value) {
      const owner = ownerOf(request);
      open.add(id);
      if (owner?.id === this.me.id || isKnown(id)) continue;
      const alive = isRunning(owner);
      // Its own operators are asked there, and the answer starts something there only.
      if (alive) continue;
      const row = this.store.get && (await this.ask(() => this.store.get!(id)))?.value;
      found.push({
        id, request,
        createdAt: row ? row.ts * 1000 : Date.now(),
        expiresAt: row ? row.expiresAt * 1000 : undefined,
        agentId: typeof owner?.agent_id === 'string' ? owner.agent_id : undefined,
        note: alive === false ? 'The run that asked has ended. The decision is recorded.' : 'The decision is recorded. It starts nothing here.',
      });
    }
    return { open, found };
  }

  /**
   * Record the answer to a question that `orphans()` gave. False: it was decided or expired before.
   * Undefined: the store failed, so nothing is recorded. `goesOn`: the answer starts the run again (suspended-runs.ts).
   */
  decide(id: string, decision: ApprovalBackendDecision, goesOn = false): Promise<boolean | undefined> {
    return this.track(async () => {
      this.written.delete(id);
      if (decision.approver !== 'gateway') {
        // A store closes a row also after its time, so that is looked at here.
        const pending = await this.ask(() => this.store.listPending());
        if (!pending) return undefined;
        if (!pending.value.some(([one]) => one === id)) return false;
        // The gateway that asked may run on another machine, and must know what was approved here.
        if (!goesOn) decision = { ...decision, metadata: { ...decision.metadata, orphaned: true } };
      }
      const done = await this.ask(() => this.store.resolve(id, withEnd(decision)));
      return done && done.value !== false;
    });
  }

  /**
   * The request of one of these questions of a run, when all that were asked are answered, and the gateway that
   * asked is gone. Undefined also when the store cannot say.
   */
  async requestOf(questions: ReadonlyArray<{ id: string; isOpen: boolean }>): Promise<ApprovalBackendRequest | undefined> {
    let request: ApprovalBackendRequest | undefined;
    for (const { id, isOpen } of questions) {
      const row = this.store.get && await this.ask(() => this.store.get!(id));
      if (!row) return undefined;
      // The gateway ended before it could ask. The run asks again.
      if (row.value === null) continue;
      if (isOpen || !['approved', 'denied'].includes(row.value.status) || isRunning(ownerOf(row.value.request))) return undefined;
      request = row.value.request;
    }
    return request;
  }

  /** The gateway stops: from now on questions of durable runs are left open. */
  stop(): void {
    this.stopped = true;
    running.delete(this.me.id);
  }

  /** Wait until what was decided is written, or the store has used up its time. */
  async flush(): Promise<void> {
    while (this.working.size) await Promise.all(this.working);
  }

  private track<T>(work: () => Promise<T>): Promise<T> {
    const done = work();
    this.working.add(done);
    return done.finally(() => this.working.delete(done));
  }

  /** The answer of the store, or undefined when it failed or took too long. Never rejects. */
  private async ask<T>(call: () => Promise<T>): Promise<{ value: T } | undefined> {
    if (this.stuck) return undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const answer = (async () => ({ value: await call() }))();
    try {
      const first = await Promise.race([answer, new Promise<undefined>((resolve) => { timer = setTimeout(() => resolve(undefined), LIMIT_MS); })]);
      if (first) {
        this.reported = false;
        return first;
      }
      this.stuck++;
      const free = () => { this.stuck--; };
      this.answered = answer.then(free, free);
      this.report(new Error(`no answer within ${LIMIT_MS / 1000} seconds`));
    } catch (error) {
      this.report(error);
    } finally {
      clearTimeout(timer);
    }
    return undefined;
  }

  private report(error: unknown): void {
    if (this.reported) return;
    this.reported = true;
    void Logger.warnAlways(`Gateway: the approval store does not work, so approvals are asked for without being recorded: ${String(redactError(error))}`);
  }
}

/** Python parity: what the gateway refuses by itself is no decision of an operator, so it is recorded as `'expired'`. */
function withEnd(decision: ApprovalBackendDecision): ApprovalBackendDecision {
  return decision.approver === 'gateway' ? { ...decision, metadata: { ...decision.metadata, terminal: 'expired' } } : decision;
}

/** What somebody else decided, if it can be followed here. */
function theirs(row: StoredApproval | undefined): ApprovalBackendDecision | undefined {
  const { decision, status } = row ?? {};
  if (!decision || (status !== 'approved' && status !== 'denied')) return undefined;
  if (status === 'denied') return { ...decision, approved: false };
  // Python adds changed arguments to the others, JavaScript replaces them all, so it is not clear what was approved.
  if (!decision.approved || Object.keys(decision.modifiedArgs).length || decision.metadata.removed_args) return undefined;
  return { ...decision, scope: 'once', scopePattern: null };
}
