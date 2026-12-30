/**
 * CLI command: kanban
 * The shared task board, in the file that Python's `praisonai kanban` uses
 */

import { SQLiteKanbanStore, type KanbanStatus, type KanbanTask } from '../../kanban';
import { completeTask, taskRecord } from '../../kanban/tools';
import { fail } from '../output/errors';

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const isJson = Boolean(options.output === 'json' || options.json);
  const [subcommand = 'help', ...rest] = args;
  if (subcommand === 'help') return (await import('./help')).execute(['kanban'], options);
  const store = new SQLiteKanbanStore();
  try {
    await run(store, subcommand, rest, options, isJson);
  } catch (error) {
    fail((error as Error).message, isJson);
  } finally {
    await store.close();
  }
}

async function run(store: SQLiteKanbanStore, subcommand: string, args: string[], options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const word = (name: string) => (options[name] === undefined ? undefined : String(options[name]));
  const whole = (name: string, otherwise: number, least = 0) => {
    const value = Number(options[name] ?? otherwise);
    if (!Number.isInteger(value) || value < least) throw new Error(`--${name} needs a whole number`);
    return value;
  };
  const board = word('board');
  const print = (data: object, lines: string[]) => console.log(isJson ? JSON.stringify({ success: true, ...data }, null, 2) : lines.join('\n'));
  /** The task that the command names. With `--board` it has to be on that board. */
  const find = async (): Promise<KanbanTask> => {
    if (!args[0]) throw new Error(`Task ID is required: kanban ${subcommand} <id>`);
    const task = await store.getTask(args[0]);
    if (!task || (board !== undefined && task.board !== board)) throw new Error(`Task ${args[0]} not found${board === undefined ? '' : ` on board ${board}`}`);
    return task;
  };

  switch (subcommand) {
    case 'list': {
      const filters = { board: board ?? store.board, status: word('status') as KanbanStatus | undefined, assignee: word('assignee') };
      const found = await store.listTasks(filters);
      const tasks = found.slice(0, whole('limit', 50));
      const limited = found.length > tasks.length;
      print({ tasks: tasks.map(taskRecord), count: tasks.length, filters, limited }, found.length === 0 ? ['No tasks found'] : [
        ...tasks.map(({ id, status, priority, title, assignee }) => `${id}  ${status.padEnd(9)} ${String(priority).padStart(3)}  ${title}${assignee ? `  (${assignee})` : ''}`),
        ...(limited ? [`${found.length - tasks.length} more: use --limit`] : []),
      ]);
      break;
    }
    case 'show': {
      const task = await find();
      const comments = await store.getComments(task.id);
      const runs = await store.getRuns(task.id);
      print({ task: taskRecord(task), comments, comment_count: comments.length, runs }, [
        `${task.title} (${task.id})`,
        ...(['status', 'board', 'priority', 'assignee', 'claim_lock', 'created_at', 'updated_at'] as const).filter((name) => task[name]).map((name) => `  ${name}: ${task[name]}`),
        ...(task.body ? ['', task.body] : []),
        ...(comments.length > 0 ? ['', 'Comments:', ...comments.map(({ created_at, author, text }) => `  [${created_at.slice(0, 16)}] ${author}: ${text}`)] : []),
        ...(runs.length > 0 ? ['', 'Attempts:', ...runs.map(({ outcome, profile, summary, error }) => `  ${outcome ?? 'open'}${profile ? ` (${profile})` : ''} ${summary || error}`.trimEnd())] : []),
      ]);
      break;
    }
    case 'create': {
      const task = await store.createTask({
        title: args.join(' '), body: word('body'), assignee: word('assignee'), status: word('status') as KanbanStatus | undefined,
        priority: whole('priority', 0, -Infinity), board,
      });
      print(taskRecord(task), [`✓ Created task ${task.id} (${task.status})`]);
      break;
    }
    case 'move': {
      const { id } = await find();
      if (!args[1]) throw new Error('A status is required: kanban move <id> <status>');
      print(taskRecord(await store.moveTask(id, args[1] as KanbanStatus)), [`✓ Moved task ${id} to ${args[1]}`]);
      break;
    }
    case 'complete': {
      const { id } = await find();
      const { task, run } = await completeTask(store, id, { summary: word('summary'), comment: word('comment'), author: 'cli' });
      print({ ...taskRecord(task), run }, [`✓ Completed task ${id}`]);
    }
  }
}
