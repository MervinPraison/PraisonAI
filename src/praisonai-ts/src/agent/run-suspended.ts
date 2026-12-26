/** How a `durable` run with `onApproval: 'suspend'` says that it waits for a person, and what the person answers. */

/** A tool call that waits for {@link Agent.resolveApproval}. */
export interface PendingApproval {
  /** What `resolveApproval()` takes. No other question has it, also not one of another run. */
  id: string;
  /** The `callId` of the events and steps of the run. Some servers give it to more than one call. */
  callId: string;
  toolName: string;
  /** What the tool runs with after a yes. */
  arguments: Record<string, unknown>;
  /** Whose call it is: the agent that was started, or one that it handed work to. */
  agentName: string;
}

/** The answer to a {@link PendingApproval}. */
export interface ApprovalResolution {
  /** Only `true` lets the tool run. */
  approved: boolean;
  /** For the model, when the answer is no. */
  reason?: string;
  /** Run the tool with these arguments instead: all of them, not only the changed ones. Empty: with those that were shown. */
  modifiedArgs?: Record<string, unknown>;
}

/**
 * A run ended because a person has to answer first. Nothing of it is lost: after `agent.resolveApproval()`,
 * `agent.start(task, { resumeRunId: error.runId })` goes on, in any process with the same `journalPath`.
 */
export class RunSuspendedError extends Error {
  readonly code = 'RUN_SUSPENDED';
  readonly runId: string;
  readonly agentName: string;
  /** The file that the run is in. */
  readonly journalPath: string;
  readonly pendingApprovals: readonly PendingApproval[];

  constructor({ runId, agentName, journalPath, pendingApprovals }: Pick<RunSuspendedError, 'runId' | 'agentName' | 'journalPath' | 'pendingApprovals'>) {
    const tools = [...new Set(pendingApprovals.map(({ toolName }) => `"${toolName}"`))].join(', ');
    super(`Agent ${agentName} waits for an approval of ${tools}. Its run '${runId}' goes on with resumeRunId after agent.resolveApproval().`);
    this.name = 'RunSuspendedError';
    this.runId = runId;
    this.agentName = agentName;
    this.journalPath = journalPath;
    this.pendingApprovals = pendingApprovals;
  }
}

/** Aborts a run that somebody else goes on with, so that it is not noted as cancelled. */
export const goesOnLater = () => Object.assign(new Error('The program ends. The run goes on later.'), { name: 'AbortError', code: 'RUN_GOES_ON_LATER' });

/** By its code: `instanceof` fails across two copies of the package. */
export const isSuspended = (error: unknown): error is RunSuspendedError => (error as { code?: unknown } | null | undefined)?.code === 'RUN_SUSPENDED';
