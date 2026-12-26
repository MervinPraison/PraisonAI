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
  createTask(task: NewKanbanTask, options?: { idempotencyKey?: string }): Promise<KanbanTask>;
  updateTask(id: string, changes: KanbanTaskChanges): Promise<KanbanTask>;
  moveTask(id: string, status: KanbanStatus): Promise<KanbanTask>;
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
