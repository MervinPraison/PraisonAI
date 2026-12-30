/**
 * Turns of the gateway that ended at an approval, of an agent with `durable` and `onApproval: 'suspend'`. The
 * operators see the question like any other, for as long as nobody answers it. The answer goes to the journal of the
 * run, which decides whether it counts, and then the run goes on as a turn of its session.
 *
 * Turns of a webhook or of a chat bot are not kept here: nothing says yet where their answer has to go. Their run
 * waits in the journal, for `agent.resolveApproval()` and `resumeRunId`.
 */
import { approvalRequest, defaultRiskLevel, type ApprovalBackendDecision, type ApprovalBackendRequest } from '../approval/backends';
import type { Agent } from '../agent';
import type { RunSuspendedError } from '../agent/run-suspended';

/** All that is needed to go on with a turn, also after a restart. */
export interface SuspendedTurn {
  runId: string;
  /** What the client asked. */
  task: string;
  sessionId: string;
  agentId: string;
  /** The token whose session it is, when there are several. */
  owner?: string;
  requestId?: string;
  /** Who asked, in a session that several write in. */
  sender?: string;
  person?: string;
}

/** The field of `request.context` with the turn, beside `durable_run_id`. */
const TURN = 'praisonai_turn';

/** The questions of a run, as an approval store keeps them. */
export function questionsOf({ pendingApprovals }: RunSuspendedError, turn: SuspendedTurn): Array<[id: string, request: ApprovalBackendRequest]> {
  return pendingApprovals.map(({ id, toolName, arguments: args, agentName }) => [id, approvalRequest({
    toolName, arguments: args, riskLevel: defaultRiskLevel(toolName), agentName, sessionId: turn.sessionId, approvalId: id,
    context: { durable_run_id: turn.runId, [TURN]: turn },
  })]);
}

/** The turn that goes on after the answer, if the request is the question of one. */
export function turnOf({ context }: ApprovalBackendRequest): SuspendedTurn | undefined {
  const turn = context?.[TURN] as SuspendedTurn | undefined;
  return turn && [turn.runId, turn.task, turn.sessionId, turn.agentId].every((one) => typeof one === 'string') ? turn : undefined;
}

/**
 * Write the answer to the journal. Gives what is written there when another answer was first, `'ended'` when the run
 * waits no more, and throws when it could not be written.
 */
export async function answerRun(agent: Agent, turn: SuspendedTurn, id: string, { approved, reason }: ApprovalBackendDecision): Promise<'written' | 'approved' | 'denied' | 'ended'> {
  try {
    await agent.resolveApproval(turn.runId, id, { approved: approved === true, reason });
    return 'written';
  } catch (error) {
    const { code, answered } = error as { code?: unknown; answered?: 'approved' | 'denied' };
    if (code === 'APPROVAL_NOT_OPEN') return answered ?? 'ended';
    throw error;
  }
}
