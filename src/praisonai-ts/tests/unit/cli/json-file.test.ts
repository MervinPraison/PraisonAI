/** The lock of a file that several programs change at the same time. */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { updateJson, withLock } from '../../../src/cli/runtime/json-file';

let folder: string;
let file: string;
let lock: string;
beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-lock-'));
  file = path.join(folder, 'x.json');
  lock = `${file}.lock`;
});
afterEach(() => {
  jest.restoreAllMocks();
  fs.rmSync(folder, { recursive: true, force: true });
});

/** The lock of a program that was killed a minute ago. */
const leaveBehind = (name: string) => {
  fs.writeFileSync(name, '');
  const old = new Date(Date.now() - 60_000);
  fs.utimesSync(name, old, old);
};
/** Something that is done by hand. */
const event = () => {
  let happen!: () => void;
  const happened = new Promise<void>((resolve) => { happen = resolve; });
  return { happen, happened };
};

it('two that wait for a lock left behind do not both get it', async () => {
  leaveBehind(lock);
  const { statSync } = fs;
  // The other one is faster: it removes the old lock and takes its own, just after this one saw the old lock.
  jest.spyOn(fs, 'statSync').mockImplementationOnce(((name: string, options: any) => {
    const seen = statSync(name, options);
    fs.rmSync(lock);
    fs.writeFileSync(lock, '');
    return seen;
  }) as any);
  let inside = false;
  const work = withLock(file, async () => { inside = true; });
  expect(fs.existsSync(lock)).toBe(true);
  expect(inside).toBe(false);
  fs.rmSync(lock);
  await work;
  expect(fs.readdirSync(folder)).toEqual([]);
});

it('a lock left behind is removed, also when who removed it was killed too', async () => {
  leaveBehind(lock);
  leaveBehind(`${lock}.lock`);
  await updateJson<number[]>(file, [], (all) => { all.push(1); });
  expect(fs.readdirSync(folder)).toEqual(['x.json']);
});

it('who took too long does not remove the lock of the one after it', async () => {
  const [slow, second] = [event(), event()];
  const secondIsIn = event();
  const now = jest.spyOn(Date, 'now');
  const first = withLock(file, () => slow.happened);
  const start = Date.now();
  now.mockImplementation(() => start + 60_000);
  leaveBehind(lock);
  const next = withLock(file, async () => { secondIsIn.happen(); await second.happened; });
  await secondIsIn.happened;
  slow.happen();
  await first;
  expect(fs.existsSync(lock)).toBe(true);
  now.mockRestore();
  second.happen();
  await next;
});
