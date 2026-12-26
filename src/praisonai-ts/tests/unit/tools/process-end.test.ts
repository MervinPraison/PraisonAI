/** What a program started is ended with it: at the time limit, and when this process ends. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createSubprocessRunner, resolveSandbox } from '../../../src/agent/features/sandbox';
import { declaredChecks } from '../../../src/agent/features/verification';
import { readHooksConfig } from '../../../src/hooks/script-hooks';
import { runProcess } from '../../../src/tools/local/run-process';

let dir: string;
let script: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ends-'));
  script = path.join(dir, 's.sh');
  fs.writeFileSync(script, `trap '' TERM\n(sleep 2; echo late > '${dir}/late.txt') &\nsleep 6\n`);
});
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

/** Runs `work`, which has a limit of 0.3 seconds, and looks for the file that the script writes after 2. */
async function endsInTime<T>(work: () => Promise<T>): Promise<T> {
  const started = Date.now();
  const result = await work();
  expect(Date.now() - started).toBeLessThan(1800);
  await new Promise((done) => setTimeout(done, 2300));
  expect(fs.existsSync(path.join(dir, 'late.txt'))).toBe(false);
  return result;
}

it('the subprocess sandbox', async () => {
  const config = resolveSandbox({ timeout: 0.3 })!;
  const result = await endsInTime(() => createSubprocessRunner(config).execute(fs.readFileSync(script, 'utf8'), { language: 'bash', config }));
  expect(result).toMatchObject({ success: false, exitCode: 1, stderr: 'Stopped after 0.3 seconds' });
}, 15_000);

it('a command that checks an autonomous run', async () => {
  const [check] = declaredChecks([{ command: ['sh', script], timeout: 0.3 }]);
  const result = await endsInTime(async () => check.run({} as any));
  expect(result).toMatchObject({ success: false, error: 'timeout', output: 'Command timed out after 0.3s' });
}, 15_000);

it('a hook script', async () => {
  const file = path.join(dir, 'hooks.json');
  fs.writeFileSync(file, JSON.stringify({ hooks: { pre_tool_call: { command: 'sh s.sh', timeout: 0.3 } } }));
  const { hooks } = (await readHooksConfig(dir, file))!;
  await endsInTime(() => expect((hooks[0].handler as any)({})).rejects.toThrow('sh was stopped after 300 ms'));
}, 15_000);

it('a running program, when this process is interrupted', async () => {
  const other = jest.fn();
  process.on('SIGINT', other);
  try {
    const before = process.listenerCount('SIGINT');
    const running = runProcess(process.execPath, ['-e', 'setTimeout(() => {}, 30000)'], { timeoutMs: 20_000 });
    while (process.listenerCount('SIGINT') === before) await new Promise((done) => setTimeout(done, 5));
    process.emit('SIGINT', 'SIGINT');
    // Windows knows no signals: the program is ended with a code.
    expect(await running).toMatchObject({ exitCode: process.platform === 'win32' ? 1 : null });
    expect(other).toHaveBeenCalledTimes(1);
    expect(process.listenerCount('SIGINT')).toBe(before);
  } finally {
    process.off('SIGINT', other);
  }
});
