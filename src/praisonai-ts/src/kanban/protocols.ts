/**
 * What a task board holds and what a store for it does.
 *
 * Python: praisonaiagents/kanban/protocols.py. The fields keep Python's names,
 * because both languages work on the same rows. Times are ISO texts in UTC.
 */

/** The columns of a board, plus `archived`. */
export const VALID_KANBAN_STATUSES = ['triage', 'todo', 'ready', 'running', 'blocked', 'review', 'done', 'archived'] as const;

/** `scheduled` is a state that only Python's store knows. It is read and kept like the others. */
export type KanbanStatus = typeof VALID_KANBAN_STATUSES[number] | 'scheduled';

export interface KanbanTask {
  id: string;
  title: string;
  body: string;
  status: KanbanStatus;
  assignee: string;
  /** A higher number comes first. */
  priority: number;
  tenant: string;
  board: string;
  workspace_kind: string;
  branch: string | null;
  worktree_path: string | null;
  /** The worker that has the task. */
  claim_lock: string | null;
  claim_expires: string | null;
  worker_pid: number | null;
  last_heartbeat_at: string | null;
  metadata: Record<string, unknown>;
  /** Failures in a row after which the task is blocked. Null: 3. */
  max_retries: number | null;
  consecutive_failures: number;
  /** The attempt that is under way, a row of `getRuns()`. */
  current_run_id: number | null;
  created_at: string;
  updated_at: string;
}

export interface NewKanbanTask {
  title: string;
  body?: string;
  /** Default `todo`. Workers take what is `ready`. */
  status?: KanbanStatus;
  assignee?: string;
  priority?: number;
  metadata?: object;
  max_retries?: number;
  /** Default: the board of the store. */
  board?: string;
  tenant?: string;
}

/** Chat origin metadata stored in `task_origins` (kept out of `tasks`). */
export interface KanbanTaskOrigin {
  channel: string;
  channel_id: string;
  thread_id?: string | null;
  account?: string | null;
  user_id?: string | null;
  user_name?: string | null;
}

/** Options for `createTask()`. */
export interface CreateKanbanTaskOptions {
  idempotencyKey?: string;
  /** Mark the task as created for a remote caller (bot, gateway, or server). */
  served?: boolean;
  /** Chat origin metadata recorded in `task_origins` (kept out of `tasks`). */
  origin?: KanbanTaskOrigin;
}

/** What `updateTask()` changes. */
export type KanbanTaskChanges = Partial<Pick<KanbanTask,
  'title' | 'body' | 'status' | 'assignee' | 'priority' | 'claim_lock' | 'branch' | 'worktree_path' | 'workspace_kind'>>
  & { metadata?: object | null };

export interface KanbanTaskFilter {
  status?: KanbanStatus | KanbanStatus[];
  assignee?: string;
  /** Default: tasks of every board in the store. */
  board?: string;
  tenant?: string;
  /** Only `ready` tasks that nobody has. Another worker may be faster: take one with `claimTask()`. */
  claimable?: boolean;
}

export interface KanbanBoard {
  board: string;
  /** Every status with its tasks, the most important first. */
  columns: Record<KanbanStatus, KanbanTask[]>;
  task_count: number;
}

export interface KanbanEvent {
  id: string;
  task_id: string;
  event_type: string;
  data: Record<string, unknown>;
  created_at: string;
}

export interface KanbanStoreProtocol {
  /** The board that tasks go to when none is named. */
  readonly board?: string;
  getBoard(options?: { board?: string; tenant?: string; includeArchived?: boolean }): Promise<KanbanBoard>;
  getTask(id: string): Promise<KanbanTask | undefined>;
  listTasks(filter?: KanbanTaskFilter): Promise<KanbanTask[]>;
  /** With an `idempotencyKey` that the board knows, the task that was made with it, unchanged. */
  createTask(task: NewKanbanTask, options?: CreateKanbanTaskOptions): Promise<KanbanTask>;
  updateTask(id: string, changes: KanbanTaskChanges): Promise<KanbanTask>;
  /** With `workerId` only while that worker has the task; else it throws. */
  moveTask(id: string, status: KanbanStatus, options?: { workerId?: string }): Promise<KanbanTask>;
  /** False when there is no such task. */
  deleteTask(id: string): Promise<boolean>;
  /** The newest 100, newest first. `since` is in seconds since 1970. */
  listEvents(options?: { since?: number; board?: string }): Promise<KanbanEvent[]>;
}

// --- claims

/** A store whose tasks are worked on by several processes. */
export interface KanbanReclaimProtocol {
  /**
   * Take a `ready` task for `ttlSeconds`. True for one worker only.
   * `workerPid`: the process that does the work, by default this one. `null`
   * when there is none to look at: then the task goes back as soon as its time is over.
   */
  claimTask(id: string, workerId: string, options?: { ttlSeconds?: number; workerPid?: number | null }): Promise<boolean>;
  /** Say that the worker is alive, and with `ttlSeconds` keep the task longer. False when the task is no longer its own. */
  heartbeat(id: string, workerId: string, options?: { ttlSeconds?: number }): Promise<boolean>;
  /** Give the task back: one that is still `running` becomes `ready`. False when it is no longer its own. */
  releaseClaim(id: string, workerId: string): Promise<boolean>;
  /** Give back the tasks of workers that are gone, and name them. */
  reclaimStaleClaims(options?: { staleTimeoutSeconds?: number }): Promise<string[]>;
}

// --- links, runs and comments

export interface KanbanComment {
  id: string;
  task_id: string;
  author: string;
  text: string;
  created_at: string;
}

export interface KanbanLink {
  /** Has to be finished before the child. */
  parent_id: string;
  child_id: string;
  created_at: string;
}

export const KANBAN_RUN_OUTCOMES = ['completed', 'blocked', 'crashed', 'failed', 'gave_up'] as const;
export type KanbanRunOutcome = typeof KANBAN_RUN_OUTCOMES[number];

/** One attempt at a task. */
export interface KanbanRun {
  id: number;
  task_id: string;
  /** Who made the attempt. */
  profile: string;
  /** Null while it is under way. */
  outcome: KanbanRunOutcome | null;
  summary: string;
  metadata: Record<string, unknown>;
  error: string;
  started_at: string;
  ended_at: string | null;
}

export interface KanbanRunResult {
  summary?: string;
  metadata?: object;
  error?: string;
}

export interface KanbanCommentingProtocol {
  addComment(id: string, text: string, author?: string): Promise<KanbanComment>;
  /** Oldest first. */
  getComments(id: string): Promise<KanbanComment[]>;
}

export interface KanbanLinkingProtocol {
  /** The child waits for the parent. A link that would close a circle is refused. */
  linkTasks(parentId: string, childId: string): Promise<KanbanLink>;
  /** False when there was no such link. */
  unlinkTasks(parentId: string, childId: string): Promise<boolean>;
}

export interface KanbanPromotionProtocol {
  /** Make every linked task `ready` that waits, and whose parents are all `done` or `archived`. Names them. */
  recomputeReady(): Promise<string[]>;
}

export interface KanbanRunsProtocol {
  /** Open an attempt. Gives its id. */
  startRun(id: string, profile?: string): Promise<number>;
  /** Close an attempt. One that is closed already stays as it is. */
  closeRun(runId: number, outcome: KanbanRunOutcome, result?: KanbanRunResult): Promise<KanbanRun | undefined>;
  /** Write down an attempt that is over. */
  recordRun(id: string, outcome: KanbanRunOutcome, result?: KanbanRunResult & { profile?: string }): Promise<KanbanRun>;
  /** Oldest first. */
  getRuns(id: string): Promise<KanbanRun[]>;
  /** Count a failed attempt. True when the task is blocked by it. */
  recordFailure(id: string, options?: { error?: string }): Promise<boolean>;
}
