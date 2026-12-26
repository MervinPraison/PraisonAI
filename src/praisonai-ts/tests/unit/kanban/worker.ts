/** Works on a board until every task is done. `claims.test.ts` runs several at once. */
import { appendFileSync } from 'fs';
import { SQLiteKanbanStore } from '../../../src/kanban';

const [file, name, doneBeforeHolding] = process.argv.slice(2);

async function main() {
  const board = new SQLiteKanbanStore({ path: file });
  console.log('up');
  await new Promise((resolve) => process.stdin.once('data', resolve));
  for (let done = 0; (await board.listTasks()).some(({ status }) => status !== 'done');) {
    await board.reclaimStaleClaims();
    for (const { id } of await board.listTasks({ claimable: true })) {
      if (!(await board.claimTask(id, name, { ttlSeconds: 0.01 }))) continue;
      if (done === Number(doneBeforeHolding)) {
        console.log(`holding ${id}`);
        setInterval(() => undefined, 1000);
        return;
      }
      appendFileSync(`${file}.log`, `${id}\n`);
      await board.moveTask(id, 'done', { workerId: name });
      done++;
    }
  }
  process.exit(0);
}
void main();
