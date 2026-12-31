/**
 * Tools with which agents plan and do the work of a shared task board.
 *
 * Python: praisonai/tools/kanban_tools.py. The names, arguments, results and the
 * texts that the model reads are the same.
 */
import { FunctionTool, type ToolConfig, type ToolContext } from '../tools/decorator';
import type {
  CreateKanbanTaskOptions,
  KanbanCommentingProtocol,
  KanbanLinkingProtocol,
  KanbanReclaimProtocol,
  KanbanRun,
  KanbanRunsProtocol,
  KanbanStatus,
  KanbanStoreProtocol,
  KanbanTask,
  KanbanTaskOrigin,
} from './protocols';
import { SQLiteKanbanStore } from './sqlite-store';

/** What the tools need of a store. `SQLiteKanbanStore` has all of it. */
export type KanbanToolStore = KanbanStoreProtocol & KanbanCommentingProtocol & KanbanLinkingProtocol & KanbanRunsProtocol
  & Partial<KanbanReclaimProtocol>;

export interface KanbanToolsOptions {
  /** Default: the file that Python's kanban tools and `praisonai-ts kanban` use. */
  store?: KanbanToolStore;
  /**
   * The name that tasks get, and which are listed, when the model names no board. Default: that of the store.
   * This is a group of tasks in the file of the store. For a board with a file of its own pass
   * `store: new SQLiteKanbanStore({ board })`.
   */
  board?: string;
  /** Mark tasks created through these tools as served for remote callers. */
  served?: boolean;
  /** Chat origin metadata recorded in `task_origins` for tasks created through these tools. */
  origin?: KanbanTaskOrigin;
}

type Args = Record<string, any>;

/** A task as Python gives it: with the metadata as JSON text. */
export function taskRecord({ metadata, ...task }: KanbanTask) {
  return { ...task, metadata: Object.keys(metadata).length > 0 ? JSON.stringify(metadata) : null };
}

/**
 * Give a task that a worker has another status. The process of a worker says in PRAISONAI_KANBAN_WORKER who
 * it is: when its task went to another worker in the meantime, that one's work is left alone.
 */
function moveOwn(store: KanbanToolStore, { id, claim_lock }: KanbanTask, status: KanbanStatus): Promise<KanbanTask> {
  const workerId = process.env.PRAISONAI_KANBAN_WORKER;
  return store.moveTask(id, status, workerId && claim_lock ? { workerId } : {});
}

/** Finish a task and write down what was done using the store's available operations. */
export async function completeTask(
  store: KanbanToolStore,
  id: string,
  { summary = '', metadata = {}, comment, author }: { summary?: string; metadata?: object; comment?: string; author: string },
): Promise<{ task: KanbanTask; run: KanbanRun | undefined }> {
  if (store instanceof SQLiteKanbanStore) {
    return store.completeTask(id, { summary, metadata, comment, author, workerId: process.env.PRAISONAI_KANBAN_WORKER });
  }
  const before = await store.getTask(id);
  if (!before) throw new Error(`Task ${id} not found; create it before completing it`);
  const task = await moveOwn(store, before, 'done');
  const run = before.current_run_id
    ? await store.closeRun(before.current_run_id, 'completed', { summary, metadata })
    : await store.recordRun(id, 'completed', { summary, metadata });
  if (comment || summary) await store.addComment(id, `Completed: ${comment || summary}`, author);
  return { task, run };
}

const text = (description: string) => ({ type: 'string', description });
const whole = (description: string) => ({ type: 'integer', description });

/**
 * `kanban_create`, `kanban_list`, `kanban_show`, `kanban_complete`, `kanban_runs`,
 * `kanban_block`, `kanban_comment`, `kanban_link` and `kanban_heartbeat`, on one store.
 *
 * As in Python, `kanban_create` and `kanban_link` ask for approval: a task that is
 * ready may start another agent. A call that fails gives `{ error }` to the model.
 *
 * @example
 * ```typescript
 * import { Agent } from 'praisonai';
 * import { getKanbanTools } from 'praisonai/kanban';
 *
 * const planner = new Agent({ instructions: 'Split the goal into tasks on the board.', tools: getKanbanTools() });
 * await planner.start('Release version 2');
 * ```
 */
export function getKanbanTools(options: KanbanToolsOptions = {}): FunctionTool[] {
  let opened: KanbanToolStore | undefined;
  const store = () => (opened ??= options.store ?? new SQLiteKanbanStore(
    options.served === undefined ? {} : { served: options.served },
  ));
  const boardOf = (named?: string) => named || options.board || store().board || 'default';

  const kanbanTool = (
    name: string,
    description: string,
    properties: Record<string, object>,
    required: string[],
    execute: (args: Args, context?: ToolContext) => Promise<object>,
    more: Partial<ToolConfig> = {},
  ) => new FunctionTool({
    name,
    description,
    parameters: { type: 'object', properties, required },
    execute: async (args: Args, context?: ToolContext) => {
      try {
        return await execute(args, context);
      } catch (error) {
        return { error: (error as Error).message };
      }
    },
    ...more,
  });

  return [
    kanbanTool('kanban_create', 'Create a kanban task for multi-agent coordination.', {
      title: text('Task title (required)'),
      body: text('Task description/details'),
      assignee: text('Username or agent name to assign to'),
      status: text('Task status (todo, ready, running, blocked, done)'),
      priority: whole('Task priority (higher number = higher priority)'),
      board: text('Board name to create task on'),
      max_retries: whole('Per-task circuit-breaker limit; after this many consecutive failed attempts the task is auto-blocked. '
        + 'Defaults to the board default when omitted.'),
      idempotency_key: text('Optional dedup key. Repeating a create with the same key on the same board returns the existing task '
        + 'instead of a duplicate (safe for retrying automation/webhooks).'),
    }, ['title'], async ({ title, body, assignee, status, priority, board, max_retries, idempotency_key }, context) => {
      // Durable runs give each call a key, the same when the call is repeated after a crash.
      const idempotencyKey = idempotency_key || (context as { idempotencyKey?: string } | undefined)?.idempotencyKey;
      if (context?.resumed && !idempotencyKey) throw new Error('This call was cut off, and the task may exist: look with kanban_list');
      const task = { title, body, assignee, status: status || undefined, priority, board: boardOf(board), max_retries };
      const createOptions: CreateKanbanTaskOptions = { idempotencyKey };
      if (options.served !== undefined) createOptions.served = options.served;
      if (options.origin !== undefined) createOptions.origin = options.origin;
      return taskRecord(await store().createTask(task, createOptions));
    }, { approval: 'medium', restartSafe: true }),

    kanbanTool('kanban_list', 'List kanban tasks with optional filtering.', {
      status: text('Filter by status (todo, ready, running, blocked, done)'),
      assignee: text('Filter by assignee username'),
      board: text('Board name to list from'),
      limit: whole('Maximum number of tasks to return'),
    }, [], async ({ status, assignee, board, limit }) => {
      const filters = { board: boardOf(board), ...(status ? { status } : {}), ...(assignee ? { assignee } : {}) };
      const found = await store().listTasks(filters);
      const tasks = found.slice(0, Math.max(0, limit ?? 50)).map(taskRecord);
      return { tasks, count: tasks.length, filters, limited: found.length > tasks.length };
    }, { restartSafe: true }),

    kanbanTool('kanban_show', 'Show detailed information about a specific task.', {
      task_id: text('The task ID to retrieve'),
    }, ['task_id'], async ({ task_id }) => {
      const task = await store().getTask(task_id);
      if (!task) throw new Error(`Task ${task_id} not found`);
      const comments = await store().getComments(task_id);
      return { task: taskRecord(task), comments, comment_count: comments.length };
    }, { restartSafe: true }),

    kanbanTool('kanban_complete', 'Mark a task as completed with a structured handoff.', {
      task_id: text('The task ID to complete'),
      summary: text('Structured summary of what was done (surfaced to linked children and retrying workers instead of free-text prose)'),
      metadata: { type: 'object', additionalProperties: true, description: 'Structured handoff fields, e.g. {"changed_files": [...], "tests_run": 14, "residual_risk": "..."}' },
      comment: text('Optional free-text completion comment (kept for back-compat)'),
    }, ['task_id'], async ({ task_id, summary, metadata, comment }) => {
      const { task, run } = await completeTask(store(), task_id, { summary, metadata, comment, author: 'agent' });
      return { task: taskRecord(task), status: 'done', completed: true, run: run ?? null };
    }, { restartSafe: false }),

    kanbanTool('kanban_runs', 'Get the attempt (run) history for a task.', {
      task_id: text('The task ID to read run history for'),
    }, ['task_id'], async ({ task_id }) => {
      const runs = await store().getRuns(task_id);
      return { task_id, runs, count: runs.length };
    }, { restartSafe: true }),

    kanbanTool('kanban_block', 'Mark a task as blocked with a reason.', {
      task_id: text('The task ID to block'),
      reason: text('Reason why the task is blocked'),
    }, ['task_id', 'reason'], async ({ task_id, reason }) => {
      const before = await store().getTask(task_id);
      if (!before) throw new Error(`Task ${task_id} not found`);
      const task = await moveOwn(store(), before, 'blocked');
      await store().addComment(task_id, `Blocked: ${reason}`);
      return { task: taskRecord(task), status: 'blocked', reason };
    }, { restartSafe: false }),

    kanbanTool('kanban_comment', 'Add a comment to a kanban task.', {
      task_id: text('The task ID to comment on'),
      text: text('Comment text'),
      author: text("Comment author (defaults to 'agent')"),
    }, ['task_id', 'text'], async ({ task_id, text: said, author }) => (
      { comment: await store().addComment(task_id, said, author || 'agent'), task_id }
    ), { restartSafe: false }),

    kanbanTool('kanban_link', 'Create a dependency link between two tasks.', {
      parent_id: text('The parent task ID (must be completed before child)'),
      child_id: text('The child task ID (depends on parent)'),
    }, ['parent_id', 'child_id'], async ({ parent_id, child_id }) => (
      { link: await store().linkTasks(parent_id, child_id), parent_id, child_id }
    ), { approval: 'medium', restartSafe: true }),

    kanbanTool('kanban_heartbeat', 'Send a heartbeat signal while working on a task.', {
      task_id: text('The task ID being worked on'),
      status: text('Status message (e.g., "working", "testing", "debugging")'),
    }, ['task_id'], async ({ task_id, status: given }) => {
      const status = given || 'working';
      const task = await store().getTask(task_id);
      if (!task) throw new Error(`Task ${task_id} not found`);
      const worker = process.env.PRAISONAI_KANBAN_WORKER || task.claim_lock;
      const recorded = worker ? await store().heartbeat?.(task_id, worker) ?? false : false;
      const { created_at } = await store().addComment(task_id, `Heartbeat: ${status} at ${new Date().toISOString().slice(11, 19)}`);
      return { heartbeat: true, recorded, task_id, status, timestamp: created_at };
    }, { restartSafe: true }),
  ];
}
