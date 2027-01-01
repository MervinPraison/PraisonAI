/**
 * One turn of an agent in its database: its messages, and its run where the
 * `db` keeps runs. Loaded by the first turn that is saved.
 */
import type { DbAdapter, DbMessage } from '../../db/types';
import type { RecordedRun } from '../../db/run-recorder';
import { Logger } from '../../utils/logger';
import { randomUUID } from '../../utils/uuid';
import type { AgentEvent } from '../simple';
import { BRANCH_ROW } from '../features/conversation-window';
export { readOwnChat, restoredMessages } from '../features/conversation-window';

export async function openSavedTurn(db: DbAdapter, run: RecordedRun) {
  const recorder = typeof db.createRun === 'function'
    ? (await import('../../db/run-recorder')).RunRecorder.start(db, run)
    : undefined;

  const save = async (id: string, createdAt: number, { role, content, tool_calls, tool_call_id, name }: any, branch: boolean) => {
    const message: DbMessage = {
      id, sessionId: run.sessionId, runId: run.id, role, content, createdAt, toolCalls: tool_calls, toolCallId: tool_call_id, name,
      ...(branch && { metadata: BRANCH_ROW }),
    };
    try {
      await db.saveMessage(message);
    } catch (error) {
      await Logger.warnAlways(`Agent ${run.agentName}: a message of chat ${run.sessionId} could not be saved:`, error);
    }
  };

  return {
    /** The event sink to use in place of `onEvent`. */
    watch: (onEvent?: (event: AgentEvent) => void) => (recorder ? recorder.watch(onEvent) : onEvent),
    failed: async (error: unknown) => recorder?.end({ error }),
    /**
     * The turn has its answer. Saved together only now: a question saved on its
     * own would come back with the next restore as if it still had to be answered.
     *
     * @param ids - gets the id of each row, when the messages are in memory too
     * @param idOf - gives the id of a row that a resumed run writes again
     */
    keep: async (messages: readonly object[], askedAt: number, answeredAt: number, ids?: Set<string>, idOf?: (at: number) => string, branch = false) => {
      for (const [i, message] of messages.entries()) {
        const id = idOf?.(i) ?? randomUUID();
        ids?.add(id);
        await save(id, i === messages.length - 1 ? answeredAt : askedAt + i, message, branch);
      }
      await recorder?.end();
    },
  };
}
export type SavedTurn = Awaited<ReturnType<typeof openSavedTurn>>;
