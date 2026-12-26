/**
 * The shared task board: `praisonai/kanban`.
 *
 * Agents in several processes, in Python and JavaScript, take tasks from one
 * SQLite file. Python: praisonai_bot/kanban, praisonaiagents/kanban.
 *
 * @example
 * ```typescript
 * import { SQLiteKanbanStore } from 'praisonai/kanban';
 *
 * const board = new SQLiteKanbanStore();
 * await board.createTask({ title: 'Write the release notes', status: 'ready' });
 *
 * for (const { id, title } of await board.listTasks({ claimable: true })) {
 *   if (!(await board.claimTask(id, 'writer-1'))) continue; // another worker was faster
 *   await doTheWork(title);
 *   await board.moveTask(id, 'done', { workerId: 'writer-1' });
 * }
 * ```
 */
export * from './protocols';
export { SQLiteKanbanStore, getKanbanDbPath, type SQLiteKanbanStoreOptions } from './sqlite-store';
export { getKanbanTools, type KanbanToolsOptions, type KanbanToolStore } from './tools';
