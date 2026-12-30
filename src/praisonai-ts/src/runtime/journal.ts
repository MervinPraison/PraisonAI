/**
 * The record of a durable run: what it decided and did, written down as it happens,
 * so that a new process can read how far it came.
 *
 * Python parity: `praisonaiagents/runtime/journal.py`. Both languages write the same
 * file with the same tables, so a run of one can be read by the other.
 */
import { join, resolve } from 'path';
import type { SqliteParam } from '../db/sqlite-driver';
import { getDataDir } from '../utils/data-dir';
import type { OpenJournal } from './journal-file';

const KINDS = ['model_decision', 'tool_call', 'tool_result', 'approval', 'iteration', 'verification'] as const;
export type JournalKind = typeof KINDS[number];

/** One step of a run. A number `seq` has at most one event of each `kind`. */
export interface JournalEvent {
  runId: string;
  seq: number;
  kind: JournalKind;
  /** Anything that fits in JSON: the decision, the arguments, the result. */
  payload: Record<string, unknown>;
  /** Seconds since 1970. Default: now. */
  createdAt?: number;
}

export interface RunMeta {
  runId: string;
  agent: string;
  /** The prompt that the run was started with. */
  task: string;
  status: 'running' | 'done' | 'succeeded' | 'failed' | 'cancelled';
  outcome?: string;
  checkpointId?: string;
  /** Seconds since 1970, as `updatedAt`. */
  createdAt: number;
  updatedAt: number;
  /** How often an Agent of this SDK has worked on the run: 1, and one more for each `resumeRunId`. */
  attempts: number;
  /** The error that ended the latest attempt. None when the program was killed. */
  lastError?: string;
  /** How many pictures the prompt had. They are not kept: a resume has to give them again, as `attachments`. */
  attachments?: number;
  /**
   * What the Agent answered, once the run has `succeeded`: the text or, when the call had a schema as `output`, the
   * JSON that the model gave, for the schema to read (`Person.parse(answer)`). Python does not write it.
   */
  answer?: unknown;
  /** Everything else that was noted, and the four above as they are in the file. */
  metadata: Record<string, unknown>;
}

const file = () => import('./journal-file');

/** Python keeps what it does not know in there, and hands it on. */
function addMetadata(journal: OpenJournal, runId: string, metadata: Record<string, unknown>): void {
  if (!Object.keys(metadata).length) return;
  const [row] = journal.all('SELECT metadata FROM runs WHERE run_id = ?', runId);
  if (row) journal.run('UPDATE runs SET metadata = ? WHERE run_id = ?', journal.toJson({ ...journal.fromJson(row.metadata), ...metadata }), runId);
}

const seconds = () => Date.now() / 1000;

const INSERT = 'INSERT INTO journal (run_id, seq, kind, payload, created_at) VALUES (?, ?, ?, ?, ?)';
const REPLACE = `${INSERT} ON CONFLICT(run_id, seq, kind) DO UPDATE SET payload = excluded.payload, created_at = excluded.created_at`;

/**
 * The journal of durable runs, in a SQLite file.
 *
 * The file holds the prompts, the tool arguments and the tool results as they are,
 * because a run that goes on needs them. It and its folder are made for the current user
 * only (modes 600 and 700). It grows with each run: `deleteRun()` removes what is stored
 * about one, `deleteEndedRuns()` about all that have ended.
 *
 * An Agent or an AgentTeam writes it with `durable: true`.
 *
 * @example What was a program doing when it was killed?
 * const journal = new RunJournal();
 * for (const id of await journal.interruptedRuns()) {
 *   console.log((await journal.runMeta(id))?.task, await journal.events(id));
 * }
 * await journal.close();
 *
 * @example Go on with the runs of `agent`, at the start of the program
 * for (const id of await journal.interruptedRuns()) {
 *   const run = await journal.runMeta(id);
 *   // Another program may have gone on with it while this one was busy.
 *   if (run?.agent !== agent.name || !(await journal.interruptedRuns()).includes(id)) continue;
 *   if (run.attempts >= 3) {
 *     // An error that stays would cost money at every start.
 *     console.error(`Gave up on ${id}: ${run.lastError}`);
 *     await journal.closeRun(id, 'failed');
 *     continue;
 *   }
 *   try {
 *     console.log(await agent.start(run.task, { resumeRunId: id }));
 *   } catch (error) {
 *     console.error(id, error); // it stays in the list, unless it failed for good. The next one has its turn
 *   }
 * }
 */
export class RunJournal {
  /** The file, as a full path, or `':memory:'`. */
  readonly path: string;
  private opened?: Promise<OpenJournal>;

  /** Default: `~/.praisonai/runs/journal.db`, the file of Python. `':memory:'` keeps nothing. */
  constructor(dbPath?: string) {
    this.path = dbPath === ':memory:' ? dbPath : resolve(dbPath || join(getDataDir(), 'runs', 'journal.db'));
  }

  /**
   * Note a run as `running`. One that is known already keeps its events, the time it
   * began and, when none is given, its checkpoint.
   */
  async openRun(
    runId: string, about: { agent?: string; task?: string; checkpointId?: string; metadata?: Record<string, unknown> } = {},
  ): Promise<void> {
    const { agent = '', task = '', checkpointId = null, metadata = {} } = about;
    const now = seconds();
    const journal = await this.open();
    journal.run(
      `INSERT INTO runs (run_id, agent, task, status, outcome, checkpoint_id, created_at, updated_at, metadata)
       VALUES (?, ?, ?, 'running', NULL, ?, ?, ?, ?)
       ON CONFLICT(run_id) DO UPDATE SET status = 'running',
         checkpoint_id = COALESCE(excluded.checkpoint_id, checkpoint_id), updated_at = excluded.updated_at`,
      runId, agent, task, checkpointId, now, now, journal.toJson(metadata),
    );
  }

  /**
   * The run is over, and nothing is left to go on with. Any other text than these four is kept as `outcome`, with the status `done`.
   *
   * @param metadata - added to that of the run in the same step
   */
  async closeRun(
    runId: string, outcome: 'done' | 'succeeded' | 'failed' | 'cancelled' | (string & {}) = 'done', metadata: Record<string, unknown> = {},
  ): Promise<void> {
    const status = ['done', 'succeeded', 'failed', 'cancelled'].includes(outcome) ? outcome : 'done';
    const journal = await this.open();
    journal.together(() => {
      addMetadata(journal, runId, metadata);
      journal.run('UPDATE runs SET status = ?, outcome = ?, updated_at = ? WHERE run_id = ?', status, outcome, seconds(), runId);
    });
  }

  /** Add to the metadata of a run. A name with the value `undefined` is removed. */
  async note(runId: string, metadata: Record<string, unknown>): Promise<void> {
    const journal = await this.open();
    journal.together(() => addMetadata(journal, runId, metadata));
  }

  /** Note the latest checkpoint of the files that belong to the run. */
  async setCheckpoint(runId: string, checkpointId: string): Promise<void> {
    (await this.open()).run('UPDATE runs SET checkpoint_id = ?, updated_at = ? WHERE run_id = ?', checkpointId, seconds(), runId);
  }

  /** Remove the run and all its events. Not for one that is still at work: what it does after that is written again. */
  async deleteRun(runId: string): Promise<void> {
    await this.remove(() => [runId]);
  }

  /**
   * Remove the runs that have ended, with all their events; those that did not end stay. Nothing
   * else removes a run, so call it from time to time.
   *
   * @param before - only those that ended before this time. Default: all
   * @returns how many
   */
  async deleteEndedRuns(before = new Date()): Promise<number> {
    return this.remove(({ all }) =>
      all("SELECT run_id FROM runs WHERE status <> 'running' AND updated_at <= ?", before.getTime() / 1000).map((row) => row.run_id));
  }

  /** @param choose - asked in the same step, so that a run that is opened again just now is not removed */
  private async remove(choose: (journal: OpenJournal) => string[]): Promise<number> {
    const journal = await this.open();
    let runIds: string[] = [];
    journal.together(() => {
      runIds = choose(journal);
      for (const id of runIds) {
        journal.run('DELETE FROM journal WHERE run_id = ?', id);
        journal.run('DELETE FROM runs WHERE run_id = ?', id);
      }
    });
    const { forgetClaim } = await file();
    if (journal.file) for (const id of runIds) forgetClaim(journal.file, id);
    return runIds.length;
  }

  async runMeta(runId: string): Promise<RunMeta | undefined> {
    const journal = await this.open();
    const [row] = journal.all('SELECT * FROM runs WHERE run_id = ?', runId);
    if (!row) return undefined;
    const metadata = journal.fromJson(row.metadata);
    return {
      runId: row.run_id,
      agent: row.agent,
      task: row.task,
      status: row.status,
      outcome: row.outcome ?? undefined,
      checkpointId: row.checkpoint_id ?? undefined,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      attempts: Number(metadata.attempts ?? 1),
      lastError: metadata.last_error as string | undefined,
      attachments: metadata.attachments as number | undefined,
      answer: metadata.answer,
      metadata,
    };
  }

  /**
   * Ids of the runs that have ended, the first to end first. One of this SDK that `succeeded` has its `answer`: a program
   * that takes it from here and then calls `deleteRun()` misses none, also when it is killed as a run ends.
   */
  async endedRuns(): Promise<string[]> {
    return (await this.open()).all("SELECT run_id FROM runs WHERE status <> 'running' ORDER BY updated_at ASC, rowid ASC").map((row) => row.run_id);
  }

  /**
   * Ids of the runs that did not end, oldest first. A run that an Agent or a team of this SDK is
   * working on now, in any process, is not one of them, nor is one that another run waits for.
   */
  async interruptedRuns(): Promise<string[]> {
    const { file: path, all, fromJson } = await this.open();
    const running = () => {
      const rows = all("SELECT run_id, metadata FROM runs WHERE status = 'running' ORDER BY created_at ASC, rowid ASC");
      const open = new Set<unknown>(rows.map((row) => row.run_id));
      return rows.filter((row) => !open.has(fromJson(row.metadata).part_of)).map((row) => row.run_id as string);
    };
    const ids = running();
    if (!path) return ids;
    const { isClaimed } = await file();
    const left: string[] = [];
    for (const id of ids) if (!(await isClaimed(path, id))) left.push(id);
    // One may have ended before its lock was looked at.
    const still = new Set(left.length ? running() : []);
    return left.filter((id) => still.has(id));
  }

  /**
   * Add an event, or replace the payload of the one with the same `runId`, `seq` and `kind`.
   * It is on the disk when the promise resolves. Of a list, all are written or none.
   *
   * @param added - fail when an event is there already, instead of replacing it
   */
  async append(event: JournalEvent | readonly JournalEvent[], added = false): Promise<void> {
    const events = [event].flat() as JournalEvent[];
    const journal = await this.open();
    const rows = events.map(({ runId, seq, kind, payload, createdAt = seconds() }): SqliteParam[] => {
      if (!KINDS.includes(kind)) throw new Error(`Unknown kind of journal event '${kind}'. Kinds: ${KINDS.join(', ')}.`);
      return [runId, Math.trunc(seq), kind, journal.toJson(payload), createdAt];
    });
    const write = () => { for (const row of rows) journal.run(added ? INSERT : REPLACE, ...row); };
    if (rows.length > 1) journal.together(write);
    else write();
  }

  /**
   * Keep what `next` makes of the payload of an event, with no other writer in between. When `next` throws,
   * nothing is written.
   *
   * @returns the payload as it is on the disk
   * @internal
   */
  async change(
    runId: string, seq: number, kind: JournalKind, next: (payload: Record<string, unknown> | undefined, status: RunMeta['status'] | undefined) => Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    const journal = await this.open();
    let kept = '';
    journal.together(() => {
      const [run] = journal.all('SELECT status FROM runs WHERE run_id = ?', runId);
      const [row] = journal.all('SELECT payload FROM journal WHERE run_id = ? AND seq = ? AND kind = ?', runId, seq, kind);
      kept = journal.toJson(next(row && journal.fromJson(row.payload), run?.status));
      journal.run(REPLACE, runId, seq, kind, kept, seconds());
    });
    return journal.fromJson(kept);
  }

  /** The events of a run, by `seq` and then in the order they were written. */
  async events(runId: string): Promise<JournalEvent[]> {
    const journal = await this.open();
    const rows = journal.all('SELECT * FROM journal WHERE run_id = ? ORDER BY seq ASC, rowid ASC', runId);
    return rows.map((row) => ({ runId: row.run_id, seq: row.seq, kind: row.kind, payload: journal.fromJson(row.payload), createdAt: row.created_at }));
  }

  /** The highest `index` of the `iteration` events: how many rounds are done, counted from 0. */
  async lastIteration(runId: string): Promise<number | undefined> {
    const indexes = (await this.events(runId)).filter(({ kind }) => kind === 'iteration').map(({ payload }) => Number(payload.index));
    return indexes.reduce<number | undefined>((last, index) => (index > (last ?? -1) ? index : last), undefined);
  }

  /**
   * Keep the run for this process until the function that it resolves to is called, or the
   * process ends in any way. `undefined`: another one has it.
   *
   * @internal
   */
  async claim(runId: string): Promise<((over: boolean) => void) | undefined> {
    const { file: path } = await this.open();
    return path ? (await file()).claimRun(path, runId) : () => undefined;
  }

  /** Close the file. A later call opens it again. */
  async close(): Promise<void> {
    const { opened } = this;
    this.opened = undefined;
    // One that could not be opened has said so to who asked.
    (await opened?.catch(() => undefined))?.close();
  }

  private open(): Promise<OpenJournal> {
    return (this.opened ??= file().then(({ openJournal }) => openJournal(this.path)).catch((error) => {
      this.opened = undefined;
      throw error;
    }));
  }
}
