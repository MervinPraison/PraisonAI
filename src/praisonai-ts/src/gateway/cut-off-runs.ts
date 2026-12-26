/**
 * Turns that went on after an approval (suspended-runs.ts) when their gateway ended. Everybody has answered, so
 * nobody is asked again: the next gateway goes on with them. Loaded by a gateway with an `approvalStore` and an
 * agent with `onApproval: 'suspend'`.
 */
import type { Agent } from '../agent';
import { RunJournal } from '../runtime/journal';
import type { SavedApprovals } from './saved-approvals';
import { turnOf, type SuspendedTurn } from './suspended-runs';

export async function cutOffTurns(agents: readonly Agent[], saved: SavedApprovals): Promise<SuspendedTurn[]> {
  const turns: SuspendedTurn[] = [];
  for (const path of new Set(agents.map((agent) => new RunJournal(agent.journalPath).path))) {
    await within(path, async (journal) => {
      for (const runId of await journal.interruptedRuns()) {
        const asked = await questions(journal, runId);
        const request = asked.length > 0 && await saved.requestOf(asked);
        const turn = request && turnOf(request);
        if (turn && turn.runId === runId) turns.push(turn);
      }
    });
  }
  return turns;
}

/** The client was told that the turn is over, so its run must not go on later. */
export async function endRun({ journalPath }: Agent, runId: string, outcome: 'cancelled' | 'failed'): Promise<void> {
  await within(journalPath, async (journal) => {
    if ((await journal.runMeta(runId))?.status === 'running') await journal.closeRun(runId, outcome);
  });
}

/** What was asked in a run, and in those that it handed work to. */
async function questions(journal: RunJournal, runId: string): Promise<Array<{ id: string; isOpen: boolean }>> {
  const found: Array<{ id: string; isOpen: boolean }> = [];
  for (const { kind, payload } of await journal.events(runId)) {
    if (kind !== 'approval') continue;
    if (typeof payload.id === 'string') found.push({ id: payload.id, isOpen: payload.status === 'pending' });
    const below = payload.run as { id: string; journal: string } | undefined;
    if (below) found.push(...await within(below.journal, (its) => questions(its, below.id)));
  }
  return found;
}

async function within<T>(path: string | undefined, work: (journal: RunJournal) => Promise<T>): Promise<T> {
  const journal = new RunJournal(path);
  try {
    return await work(journal);
  } finally {
    await journal.close();
  }
}
