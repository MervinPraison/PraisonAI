/** What a program started is ended with it: at the time limit, and when this process ends. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { sleep, until } from '../../helpers/wait';
import { createSubprocessRunner, resolveSandbox } from '../../../src/agent/features/sandbox';
import { declaredChecks } from '../../../src/agent/features/verification';
import { readHooksConfig } from '../../../src/hooks/script-hooks';
import { runProcess } from '../../../src/tools/local/run-process';

let dir: string;
let script: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ends-'));
  script = path.join(dir, 's.sh');
  // It does not end when asked to. What it starts writes a file once it may, and gives up by itself after a minute.
  fs.writeFileSync(script, `trap '' TERM\n(i=0; while [ $i -lt 1200 ]; do [ -e '${dir}/go' ] && echo late > '${dir}/late.txt' && exit; i=$((i+1)); sleep 0.05; done) &\nsleep 60\n`);
});
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

/** Runs `work`, which has a limit of 0.3 seconds where the script takes a minute, and looks for the file of a survivor. */
async function endsInTime<T>(work: () => Promise<T>): Promise<T> {
  const started = Date.now();
  const result = await work();
  expect(Date.now() - started).toBeLessThan(20_000);
  fs.writeFileSync(path.join(dir, 'go'), '');
  await sleep(500); // ten looks of a survivor
  expect(fs.existsSync(path.join(dir, 'late.txt'))).toBe(false);
  return result;
}

it('the subprocess sandbox', async () => {
  const config = resolveSandbox({ timeout: 0.3 })!;
  const result = await endsInTime(() => createSubprocessRunner(config).execute(fs.readFileSync(script, 'utf8'), { language: 'bash', config }));
  expect(result).toMatchObject({ success: false, exitCode: 1, stderr: 'Stopped after 0.3 seconds' });
});

it('a command that checks an autonomous run', async () => {
  const [check] = declaredChecks([{ command: ['sh', script], timeout: 0.3 }]);
  const result = await endsInTime(async () => check.run({} as any));
  expect(result).toMatchObject({ success: false, error: 'timeout', output: 'Command timed out after 0.3s' });
});

it('a hook script', async () => {
  const file = path.join(dir, 'hooks.json');
  fs.writeFileSync(file, JSON.stringify({ hooks: { pre_tool_call: { command: 'sh s.sh', timeout: 0.3 } } }));
  const { hooks } = (await readHooksConfig(dir, file))!;
  await endsInTime(() => expect((hooks[0].handler as any)({})).rejects.toThrow('sh was stopped after 300 ms'));
});

it('a running program, when this process is interrupted', async () => {
  const other = jest.fn();
  process.on('SIGINT', other);
  try {
    const before = process.listenerCount('SIGINT');
    const running = runProcess(process.execPath, ['-e', 'setTimeout(() => {}, 120000)'], { timeoutMs: 60_000 });
    await until(() => process.listenerCount('SIGINT') > before);
    process.emit('SIGINT', 'SIGINT');
    // Windows knows no signals: the program is ended with a code.
    expect(await running).toMatchObject({ exitCode: process.platform === 'win32' ? 1 : null });
    expect(other).toHaveBeenCalledTimes(1);
    expect(process.listenerCount('SIGINT')).toBe(before);
  } finally {
    process.off('SIGINT', other);
  }
});
