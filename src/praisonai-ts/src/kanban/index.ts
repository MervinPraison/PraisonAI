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
 * const { id } = await board.createTask({ title: 'Write the release notes', status: 'ready' });
 * await board.moveTask(id, 'done');
 * ```
 */
export * from './protocols';
export { SQLiteKanbanStore, getKanbanDbPath, type SQLiteKanbanStoreOptions } from './sqlite-store';
