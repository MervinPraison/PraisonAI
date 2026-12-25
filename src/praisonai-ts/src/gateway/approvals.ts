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
 * Python parity: praisonai_bot/gateway/{gateway_approval,exec_approval}.py and
 * the `server_request` / `server_reply` messages of server.py.
 */
import { AsyncLocalStorage } from 'async_hooks';
import { createAsyncStore } from '../agent/run-scope';
import { approvalDecision, type ApprovalBackend, type ApprovalBackendDecision, type ApprovalBackendRequest } from '../approval/backends';
import { printable } from '../ai/tool-approval';
import { timerDelay } from '../utils/timers';
import { randomUUID } from '../utils/uuid';
import type { Operator } from './access';

/** The turn a tool call belongs to. */
interface ApprovalTurn { sessionId: string; agentId: string; signal: AbortSignal }

interface Pending {
  id: string;
  request: ApprovalBackendRequest;
  createdAt: number;
  turn?: ApprovalTurn;
  settle: (decision: ApprovalBackendDecision) => void;
}

/**
 * How an operator answers. `always` stops asking about this tool of this agent, until the program
 * ends; for the tools that change files or run commands, about this file or command only.
 */
export interface ApprovalAnswer { approved: boolean; reason?: string; always?: boolean }

type Frame = Record<string, unknown>;
type Tell = (frame: Frame, to: (operator: Operator) => boolean) => void;

const refused = (reason: string, feedback: string | null = null) => approvalDecision({ approved: false, reason, feedback, approver: 'gateway' });

export class GatewayApprovals implements ApprovalBackend {
  private readonly pending = new Map<string, Pending>();
  private readonly turns = createAsyncStore<ApprovalTurn>(AsyncLocalStorage);
  private tell: Tell | undefined;

  /** @param timeout Seconds until a request without an answer is refused. */
  constructor(private readonly timeout: number) {
    if (!(timeout > 0)) throw new Error('approvalTimeout must be more than 0 seconds.');
  }

  /** @internal The gateway runs, and passes messages to its operators with `tell`. */
  open(tell: Tell): void {
    this.tell = tell;
  }

  /** @internal The gateway stops: whatever is still open is refused. */
  close(): void {
    this.tell = undefined;
    for (const { settle } of [...this.pending.values()]) settle(refused('The gateway stopped.'));
  }

  /** @internal Run a turn, so that its tool calls are known to belong to it. */
  async during<T>(turn: ApprovalTurn, run: () => Promise<T>): Promise<T> {
    try {
      return await this.turns.run(turn, run);
    } catch (error) {
      // After a turn that ran out of time, a yes would start nothing.
      for (const one of [...this.pending.values()]) if (one.turn === turn) one.settle(refused('The turn is over.'));
      throw error;
    }
  }

  async requestApproval(request: ApprovalBackendRequest): Promise<ApprovalBackendDecision> {
    const turn = this.turns.getStore();
    if (!this.tell) return refused('The gateway is not running.');
    if (turn?.signal.aborted) return refused('The turn was cancelled.');
    const id = `apr-${randomUUID()}`;
    return new Promise((resolve) => {
      const cancel = () => settle(refused('The turn was cancelled.'));
      const timer = setTimeout(
        () => settle(refused('Nobody answered in time.', 'Nobody answered the request for approval in time.')), timerDelay(this.timeout * 1000),
      );
      const settle = (decision: ApprovalBackendDecision) => {
        if (!this.pending.delete(id)) return;
        clearTimeout(timer);
        turn?.signal.removeEventListener('abort', cancel);
        // The others need not ask any more.
        const status = decision.approver === 'gateway' ? 'unknown_request' : 'resolved';
        this.tell?.({ type: 'server_reply_ack', request_id: id, status }, (operator) => this.mayAnswer(operator, asked));
        resolve(decision);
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

  private mayAnswer(operator: Operator, { request, turn }: Pending): boolean {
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

  private visibleTo(operator: Operator): Pending[] {
    return [...this.pending.values()].filter((one) => this.mayAnswer(operator, one));
  }

  /** Answer a request. False when it is not open any more, or not for this operator to answer. */
  answer(operator: Operator, id: string, { approved, reason = '', always = false }: ApprovalAnswer): boolean {
    const one = this.pending.get(id);
    if (!one || !this.mayAnswer(operator, one)) return false;
    if (one.request.liveness && !one.request.liveness()) {
      one.settle(refused('The turn is over.'));
      return false;
    }
    one.settle(approvalDecision({
      approved: approved === true, reason, feedback: approved === true ? null : reason || null,
      approver: operator.principal ?? 'gateway:human', scope: always && approved === true ? 'always' : 'once',
    }));
    return true;
  }
}

function describe({ id, request, turn }: Pending): Frame {
  return {
    request_id: id, tool_name: request.toolName, arguments: request.arguments, agent_name: request.agentName ?? '',
    risk_level: request.riskLevel, ...(turn ? { session_id: turn.sessionId } : {}),
  };
}

function serverRequest(one: Pending): Frame {
  const { toolName, agentName } = one.request;
  // A client may show nothing but the prompt, so it holds all that is approved.
  const prompt = printable(`Allow ${agentName || 'the agent'} to run ${toolName} with ${JSON.stringify(one.request.arguments)}?`);
  return { type: 'server_request', request: { kind: 'approval', prompt, ...describe(one) } };
}
