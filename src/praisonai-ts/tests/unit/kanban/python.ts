/** Python's store, for tests of a board that both languages use. Only in the monorepo, where Python is there. */
import { execFileSync, spawnSync } from 'child_process';
import { existsSync } from 'fs';
import { resolve } from 'path';

const PYTHONPATH = resolve(__dirname, '../../../../praisonai-bot');
export const pythonEnv = { ...process.env, PYTHONPATH, PYTHONDONTWRITEBYTECODE: '1' };
export const hasPython = existsSync(resolve(PYTHONPATH, 'praisonai_bot/kanban'))
  && spawnSync('python3', ['-c', 'import praisonai_bot.kanban, praisonai_bot.gateway.port_utils'], { env: pythonEnv }).status === 0;

/** Run lines of Python with `board`, a store on the file. Gives what they leave in `result`. */
export function inPython(file: string, code: string): any {
  const script = `import json\nfrom praisonai_bot.kanban import SQLiteKanbanStore\nboard = SQLiteKanbanStore()\n${code}\nprint(json.dumps(result))`;
  return JSON.parse(execFileSync('python3', ['-c', script], { encoding: 'utf8', env: { ...pythonEnv, PRAISONAI_KANBAN_DB: file } }));
}
