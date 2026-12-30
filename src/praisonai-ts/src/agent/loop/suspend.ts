/**
 * `onApproval: 'suspend'`: a question for a person is written to the journal, and the run ends there. The answer
 * is written to the same row, by any process, and the run that goes on reads it.
 *
 * One `approval` row belongs to one call of the model. It holds the arguments that were shown, and the tool runs
 * with those, or with the ones of the answer; a yes for one call says nothing about another.
 *
 * Something else that brings an answer (a button in a chat that is pressed after a restart) needs
 * {@link resolveApproval}, with the run and the id of the question, and then a resume of the run. The operators of a
 * gateway do that in gateway/suspended-runs.ts.
 */
import { isDeepStrictEqual } from 'util';
import { getApprovalManager } from '../../ai/tool-approval';
import { RunJournal } from '../../runtime/journal';
import { randomUUID } from '../../utils/uuid';
import { refusalOf } from '../features/approval-gate';
import type { ApprovalResolution, PendingApproval } from '../run-suspended';
import { approveCall, type ToolHost, type ToolTurn } from './tool-calls';
import { toolObjects } from './tool-objects';

type Args = Record<string, unknown>;

/** The payload of an `approval` event. */
export interface ApprovalRow extends Record<string, unknown> {
  tool_call_id: string;
  name: string;
  args: Args;
  /** Set once a person was asked about the call itself. */
  id?: string;
  agent?: string;
  status?: 'pending' | 'approved' | 'denied';
  reason?: string;
  modified_args?: Args;
  /** The call handed work to another agent, which may wait itself: the run of that one. */
  run?: { id: string; journal: string };
}

export interface Question {
  host: ToolHost;
  call: { id: string; name: string; args: Args };
  /** The function of the tool. */
  run: Function | undefined;
  /** What was asked about this call before, when the run goes on. */
  before?: ApprovalRow;
  turn?: ToolTurn;
  signal?: AbortSignal;
  /** Changes the row of the call. */
  change(next: (row: ApprovalRow | undefined) => ApprovalRow): Promise<ApprovalRow>;
}

export type Decision = { args: Args } | { refusal: string } | { waits: PendingApproval };

/** Whether the call may run and with what, or the question that stays open. Rules come first, and what they refuse nobody can allow. */
export async function decideOrAsk(question: Question): Promise<Decision> {
  const { call, run, before, turn, signal, change } = question;
  const { id, name } = call;
  const host = { ...question.host, approval: question.host.approval ?? getApprovalManager() };
  if (!before?.status) {
    if (!question.host.approval && !await needsApproval(run, call)) return { args: call.args };
    let undecided = false;
    const decision = await approveCall(host, call, signal, turn, { onUndecided: () => { undecided = true; } });
    if (!undecided) return decision;
  }
  const row = await change((kept) => (kept?.status ? kept : {
    ...kept, tool_call_id: id, name, args: call.args, id: randomUUID().replace(/-/g, ''), agent: host.agent.name, status: 'pending',
  }));
  if (row.status === 'pending') return { waits: { id: row.id!, callId: id, toolName: name, arguments: row.args, agentName: host.agent.name } };
  if (row.status !== 'approved') return { refusal: refusalOf(name, row.reason) };
  return approveCall(host, { id, name, args: row.modified_args ?? row.args }, signal, turn, { approved: true });
}

/** Whether the tool itself asks for approval: a tool of this SDK, or one of the AI SDK, which may decide by the arguments. */
async function needsApproval(run: Function | undefined, { id, args }: Question['call']): Promise<boolean> {
  const tool = run && toolObjects.get(run);
  const needs = tool?.needsApproval;
  return Boolean(typeof needs === 'function' ? await needs.call(tool, args, { toolCallId: id, messages: [] }) : needs);
}

// ------------------------------------------------------------------ the answer

const notOpen = (id: string, why: string, answered?: unknown) =>
  Object.assign(new Error(`The approval '${id}' cannot be answered: ${why}.`), { code: 'APPROVAL_NOT_OPEN', answered });

/** Write down the answer to a question of the run, or of a run that it waits for. The first answer counts, and another one throws. */
export async function resolveApproval(journalPath: string | undefined, runId: string, id: string, answer: ApprovalResolution): Promise<void> {
  const { approved, reason, modifiedArgs } = answer ?? {};
  if (typeof approved !== 'boolean') throw new TypeError('resolveApproval() needs approved: true or approved: false.');
  // The tool gets them back from JSON, and must get what the approver meant.
  if (modifiedArgs !== undefined && modifiedArgs !== null
    && (typeof modifiedArgs !== 'object' || Array.isArray(modifiedArgs) || !isDeepStrictEqual(asJson(modifiedArgs), modifiedArgs))) {
    throw new TypeError('modifiedArgs must be an object that JSON can hold, with all arguments of the tool.');
  }
  const found = await within(journalPath, async (journal) => {
    const status = (await journal.runMeta(runId))?.status;
    if (!status) throw Object.assign(notOpen(id, `there is no durable run '${runId}' in ${journal.path}`), { code: 'RUN_NOT_FOUND' });
    if (status !== 'running') throw notOpen(id, `the run '${runId}' has ended (${status})`);
    return find(journal, runId, id);
  });
  if (!found) throw notOpen(id, `the run '${runId}' has no such question`);
  await within(found.journal, (journal) => journal.change(found.runId, found.seq, 'approval', (row, status) => {
    if (row?.status !== 'pending') throw notOpen(id, `it was already ${row?.status ?? 'removed'}`, row?.status);
    if (status !== 'running') throw notOpen(id, `the run '${found.runId}' has ended (${status ?? 'removed'})`);
    if (found.over) throw notOpen(id, 'the run went on without the tool');
    return {
      ...row, status: approved ? 'approved' : 'denied', ...(reason && { reason: String(reason) }),
      ...(approved && Object.keys(modifiedArgs ?? {}).length > 0 && { modified_args: modifiedArgs }),
    };
  }));
}

/** Where the question is: in this run, or in one that it handed work to. */
async function find(journal: RunJournal, runId: string, id: string): Promise<{ journal: string; runId: string; seq: number; over: boolean } | undefined> {
  const events = await journal.events(runId);
  for (const { kind, seq, payload } of events) {
    if (kind !== 'approval') continue;
    if (payload.id === id) return { journal: journal.path, runId, seq, over: events.some((one) => one.kind === 'tool_result' && one.seq === seq) };
    const { run } = payload as ApprovalRow;
    const below = run && await within(run.journal, (its) => find(its, run.id, id));
    if (below) return below;
  }
  return undefined;
}

async function within<T>(path: string | undefined, work: (journal: RunJournal) => Promise<T>): Promise<T> {
  const journal = new RunJournal(path);
  try {
    return await work(journal);
  } finally {
    await journal.close();
  }
}

function asJson(value: unknown): unknown {
  try {
    return JSON.parse(JSON.stringify(value));
  } catch {
    return undefined;
  }
}
