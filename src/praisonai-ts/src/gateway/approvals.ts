/**
 * Tools that need approval ask the operators of the gateway.
 *
 * ```ts
 * import { setApprovalBackend } from 'praisonai';
 * setApprovalBackend(gateway.approvals);
 * ```
 *
 * The first answer counts. No answer in time, a cancelled turn and a gateway
 * that does not run all refuse the call.
 *
 * With an `approvalStore` each question is written down before it is asked, and
 * so is the decision. After a restart the operators still see what was open.
 *
 * Python parity: praisonai_bot/gateway/{gateway_approval,exec_approval}.py and
 * the `server_request` / `server_reply` messages of server.py.
 */
import { AsyncLocalStorage } from 'async_hooks';
import { createAsyncStore } from '../agent/run-scope';
import { approvalDecision, type ApprovalBackend, type ApprovalBackendDecision, type ApprovalBackendRequest } from '../approval/backends';
import type { ApprovalStoreProtocol } from '../approval/store';
import { printable } from '../ai/tool-approval';
import { timerDelay } from '../utils/timers';
import { randomUUID } from '../utils/uuid';
import type { Operator } from './access';
import type { SavedApprovals, SavedQuestion } from './saved-approvals';

/** The turn a tool call belongs to. */
interface ApprovalTurn { sessionId: string; agentId: string; signal: AbortSignal }

interface Question {
  id: string;
  request: ApprovalBackendRequest;
  createdAt: number;
  turn?: { sessionId?: string; agentId?: string };
  /** The gateway that asked is gone: an answer is only recorded. Says what its operator is told. */
  orphaned?: string;
}

interface Orphan extends Question {
  orphaned: string;
  expiresAt: number;
  timer?: ReturnType<typeof setTimeout>;
}

interface Pending extends Question {
  /** Decide it. Gives whether this decision counts. `isFinal`: no answer from elsewhere may change it. */
  settle: (decision: ApprovalBackendDecision, isFinal?: boolean) => boolean | Promise<boolean>;
}

/**
 * How an operator answers. `always` stops asking about this tool of this agent, until the program
 * ends; for the tools that change files or run commands, about this file or command only.
 */
export interface ApprovalAnswer { approved: boolean; reason?: string; always?: boolean }

/** What came of an answer. False: the request is not open any more, or not for this operator. */
export type ApprovalAnswered = boolean | { orphaned: true; allow_always: false; message: string };

type Frame = Record<string, unknown>;
type Tell = (frame: Frame, to: (operator: Operator) => boolean) => void;

const refused = (reason: string, feedback: string | null = null) => approvalDecision({ approved: false, reason, feedback, approver: 'gateway' });

export class GatewayApprovals implements ApprovalBackend {
  private readonly pending = new Map<string, Pending>();
  private readonly turns = createAsyncStore<ApprovalTurn>(AsyncLocalStorage);
  private tell: Tell | undefined;
  /** The questions in the store, once the file for it is loaded. */
  private saved: Promise<SavedApprovals> | undefined;
  private loaded: SavedApprovals | undefined;
  private refreshing: Promise<void> | undefined;
  /** Questions from before a restart. */
  private readonly orphans = new Map<string, Orphan>();
  /** Those that were closed here, which a list read a moment earlier still has. */
  private readonly closed = new Set<string>();

  /** @param timeout Seconds until a request without an answer is refused. */
  constructor(private readonly timeout: number, private readonly store?: ApprovalStoreProtocol) {
    if (!(timeout > 0)) throw new Error('approvalTimeout must be more than 0 seconds.');
    if (store && [store.persist, store.listPending, store.resolve].some((one) => typeof one !== 'function')) {
      throw new Error('approvalStore must have persist(), listPending() and resolve(), such as new ApprovalStore(path).');
    }
  }

  /** @internal The gateway runs, and passes messages to its operators with `tell`. */
  open(tell: Tell): void {
    this.tell = tell;
    if (!this.store) return;
    const { store } = this;
    this.saved = import('./saved-approvals').then(({ SavedApprovals }) => (this.loaded = new SavedApprovals(store)));
    void this.refresh();
  }

  /** @internal The gateway stops: whatever is still open is refused. Resolves when that is recorded. */
  async close(): Promise<void> {
    const { saved } = this;
    this.tell = undefined;
    this.saved = undefined;
    this.refreshing = undefined;
    for (const { timer } of this.orphans.values()) clearTimeout(timer);
    this.orphans.clear();
    this.closed.clear();
    this.loaded?.stop();
    for (const { settle } of [...this.pending.values()]) void settle(refused('The gateway stopped.'), true);
    const kept = await saved;
    kept?.stop();
    await kept?.flush();
  }

  /** @internal Look in the store for questions of a gateway that is gone. Without a store there is nothing to do. */
  async refresh(): Promise<void> {
    if (!this.saved) return;
    // One at a time, so that an older list never takes the place of a newer one.
    const looking = this.refreshing ??= this.look(this.saved, this.tell);
    try {
      await looking;
    } finally {
      if (this.refreshing === looking) this.refreshing = undefined;
    }
  }

  private async look(saved: Promise<SavedApprovals>, tell: Tell | undefined): Promise<void> {
    const listed = await (await saved).orphans((id) => this.orphans.has(id) || this.closed.has(id));
    if (!listed || !tell || this.tell !== tell) return;
    for (const one of this.orphans.values()) if (!listed.open.has(one.id)) this.drop(one);
    for (const one of listed.found) if (!this.orphans.has(one.id) && !this.closed.has(one.id)) this.adopt(one);
  }

  private adopt({ id, request, createdAt, expiresAt = Date.now() + this.timeout * 1000, agentId, note }: SavedQuestion): void {
    const one: Orphan = { id, request, createdAt, expiresAt, turn: { sessionId: request.sessionId ?? undefined, agentId }, orphaned: note };
    this.keep(one);
    this.tell?.(serverRequest(one), (operator) => this.mayAnswer(operator, one));
  }

  /** Until it is answered, or its time is over. */
  private keep(one: Orphan): void {
    this.orphans.set(one.id, one);
    one.timer = setTimeout(() => {
      // A timer cannot wait longer than 24 days.
      if (Date.now() < one.expiresAt) return this.keep(one);
      this.drop(one);
      void this.loaded?.decide(one.id, refused('Nobody answered in time.'));
    }, timerDelay(one.expiresAt - Date.now()));
  }

  /** Nobody need answer it any more. */
  private drop(one: Orphan, ack: Frame = { status: 'unknown_request' }): void {
    clearTimeout(one.timer);
    this.orphans.delete(one.id);
    this.closed.add(one.id);
    this.tell?.({ type: 'server_reply_ack', request_id: one.id, ...ack }, (operator) => this.mayAnswer(operator, one));
  }

  /** @internal Run a turn, so that its tool calls are known to belong to it. */
  async during<T>(turn: ApprovalTurn, run: () => Promise<T>): Promise<T> {
    try {
      return await this.turns.run(turn, run);
    } catch (error) {
      // After a turn that ran out of time, a yes would start nothing.
      for (const one of [...this.pending.values()]) if (one.turn === turn) void one.settle(refused('The turn is over.'), true);
      throw error;
    }
  }

  async requestApproval(request: ApprovalBackendRequest): Promise<ApprovalBackendDecision> {
    const turn = this.turns.getStore();
    const { tell } = this;
    if (!tell) return refused('The gateway is not running.');
    if (turn?.signal.aborted) return refused('The turn was cancelled.');
    try {
      JSON.stringify(request.arguments);
    } catch {
      // Such as a BigInt, which is shown as a text. An operator can only be asked about what can be shown in full.
      let isComplete = true;
      const { plain } = await import('../approval/store-json');
      const shown = plain(request.arguments, [], () => { isComplete = false; }) as Record<string, unknown>;
      if (!isComplete) return refused('Its arguments cannot be shown to an operator.', 'The arguments of this call cannot be written as JSON, so nobody can be asked about them.');
      request = { ...request, arguments: shown };
    }
    const id = `apr-${randomUUID()}`;
    const saved = this.saved && await this.saved;
    if (saved) {
      await saved.persist(id, request, turn, Date.now() + timerDelay(this.timeout * 1000), () => this.tell === tell && !turn?.signal.aborted);
      const over = this.tell !== tell ? refused('The gateway stopped.') : turn?.signal.aborted ? refused('The turn was cancelled.') : undefined;
      if (over) return saved.record(id, over, true);
    }
    return new Promise((resolve) => {
      const cancel = () => void settle(refused('The turn was cancelled.'), true);
      const timer = setTimeout(
        () => void settle(refused('Nobody answered in time.', 'Nobody answered the request for approval in time.')), timerDelay(this.timeout * 1000),
      );
      const settle = (decision: ApprovalBackendDecision, isFinal = false) => {
        if (!this.pending.delete(id)) return false;
        clearTimeout(timer);
        turn?.signal.removeEventListener('abort', cancel);
        const finish = (counts: ApprovalBackendDecision) => {
          // The others need not ask any more.
          const status = counts.approver === 'gateway' ? 'unknown_request' : 'resolved';
          this.tell?.({ type: 'server_reply_ack', request_id: id, status }, (operator) => this.mayAnswer(operator, asked));
          resolve(counts);
          return counts === decision;
        };
        // The turn may end while the decision is written, and a yes starts nothing then.
        return saved ? saved.record(id, decision, isFinal).then((counts) => finish(
          counts.approved && (turn?.signal.aborted || (request.liveness && !request.liveness())) ? refused('The turn is over.') : counts,
        )) : finish(decision);
      };
      const asked: Pending = { id, request, createdAt: Date.now(), turn, settle };
      const question = serverRequest(asked);
      this.pending.set(id, asked);
      turn?.signal.addEventListener('abort', cancel, { once: true });
      this.tell?.(question, (operator) => this.mayAnswer(operator, asked));
    });
  }

  requestApprovalSync(): ApprovalBackendDecision {
    return refused('The gateway cannot be asked synchronously; use requestApproval().');
  }

  private mayAnswer(operator: Operator, { request, turn }: Question): boolean {
    const reviewers = request.authorizedReviewers;
    return operator.may('approvals') && operator.reaches(turn?.agentId)
      && (!reviewers?.length || (operator.principal !== undefined && reviewers.includes(operator.principal)));
  }

  /** The open requests this operator may answer, as messages for a client that just connected. */
  openRequests(operator: Operator): Frame[] {
    return this.visibleTo(operator).map(serverRequest);
  }

  /** The same as Python's `GET /api/approval/pending` lists them. */
  list(operator: Operator): Frame[] {
    return this.visibleTo(operator).map((one) => ({
      ...describe(one), created_at: one.createdAt / 1000, age_seconds: Math.round((Date.now() - one.createdAt) / 100) / 10,
    }));
  }

  private visibleTo(operator: Operator): Question[] {
    return [...this.orphans.values(), ...this.pending.values()].filter((one) => this.mayAnswer(operator, one));
  }

  /** Answer a request. With an `approvalStore` the promise resolves once the answer is recorded. */
  answer(operator: Operator, id: string, { approved, reason = '', always = false }: ApprovalAnswer): ApprovalAnswered | Promise<ApprovalAnswered> {
    const one = this.pending.get(id);
    const orphan = this.orphans.get(id);
    const question = one ?? orphan;
    if (!question || !this.mayAnswer(operator, question)) return false;
    if (one?.request.liveness && !one.request.liveness()) {
      void one.settle(refused('The turn is over.'), true);
      return false;
    }
    const decision = approvalDecision({
      approved: approved === true, reason, feedback: approved === true ? null : reason || null,
      approver: operator.principal ?? 'gateway:human', scope: one && always && approved === true ? 'always' : 'once',
    });
    return one ? one.settle(decision) : this.answerOrphan(orphan!, decision, operator);
  }

  private async answerOrphan(one: Orphan, decision: ApprovalBackendDecision, operator: Operator): Promise<ApprovalAnswered> {
    const { tell } = this;
    // Taken away first: of two answers only one is written.
    clearTimeout(one.timer);
    this.orphans.delete(one.id);
    this.closed.add(one.id);
    const recorded = await this.loaded?.decide(one.id, decision);
    if (this.tell !== tell) return recorded === true;
    if (recorded === undefined) {
      // The store failed, so the question is as open as before.
      this.closed.delete(one.id);
      this.keep(one);
      tell?.({ type: 'server_reply_ack', request_id: one.id, status: 'unknown_request' }, (other) => other === operator);
      return false;
    }
    this.drop(one, recorded ? { status: 'resolved', orphaned: true, message: one.orphaned } : undefined);
    return recorded && { orphaned: true, allow_always: false, message: one.orphaned };
  }
}

function describe({ id, request, turn, orphaned }: Question): Frame {
  return {
    request_id: id, tool_name: request.toolName, arguments: request.arguments, agent_name: request.agentName ?? '',
    risk_level: request.riskLevel, ...(turn?.sessionId ? { session_id: turn.sessionId } : {}), ...(orphaned ? { orphaned: true } : {}),
  };
}

function serverRequest(one: Question): Frame {
  const { toolName, agentName } = one.request;
  // A client may show nothing but the prompt, so it holds all that is approved.
  const prompt = printable(`Allow ${agentName || 'the agent'} to run ${toolName} with ${JSON.stringify(one.request.arguments)}?${one.orphaned ? ' The answer is only recorded: it starts nothing here.' : ''}`);
  return { type: 'server_request', request: { kind: 'approval', prompt, ...describe(one) } };
}
