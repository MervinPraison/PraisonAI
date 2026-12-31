/** Knowing when a gateway.yaml was saved, however an editor does it. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { gatewayFromConfig, readGatewayConfig } from '../../../src/gateway/config';
import { watchGatewayConfig, type GatewayConfigWatch } from '../../../src/gateway/watch';

let folder: string;
let calls: string[];
let watch: GatewayConfigWatch | undefined;
const at = (name: string) => path.join(folder, name);
const write = (name: string, text: string) => (fs.writeFileSync(at(name), text), at(name));
const until = async (done: () => unknown, ms = 8000) => {
  for (const end = Date.now() + ms; !done();) {
    if (Date.now() > end) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
/** Longer than a change is waited for, so that a call that should not come would be here. */
const quiet = () => new Promise((resolve) => setTimeout(resolve, 900));
const start = (files: string[], since?: number) => {
  watch = watchGatewayConfig(files, () => calls.push(fs.existsSync(files[0]) ? fs.readFileSync(files[0], 'utf8') : 'gone'), since);
};

beforeEach(() => {
  // The temporary folder of macOS is a link.
  folder = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'gateway-watch-')));
  calls = [];
});
afterEach(() => {
  watch?.close();
  jest.restoreAllMocks();
  fs.rmSync(folder, { recursive: true, force: true });
});

it('tells of a file that is written in place, or replaced by another one', async () => {
  const file = write('gateway.yaml', 'a');
  start([file]);
  fs.writeFileSync(file, 'b');
  await until(() => calls.length === 1);
  for (const text of ['c', 'd']) {
    fs.renameSync(write('.gateway.yaml.tmp', text), file);
    await until(() => calls.at(-1) === text);
  }
  fs.rmSync(file); // Some editors delete first.
  await new Promise((resolve) => setTimeout(resolve, 30));
  fs.writeFileSync(file, 'e');
  await until(() => calls.at(-1) === 'e');
  expect(calls).toEqual(['b', 'c', 'd', 'e']);
});

it('makes one call of a file that is saved in parts, and none when its content is the same', async () => {
  const file = write('gateway.yaml', 'a');
  start([file]);
  for (let i = 0; i < 5; i++) {
    fs.appendFileSync(file, String(i));
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
  await until(() => calls.length);
  fs.writeFileSync(file, 'a01234');
  fs.utimesSync(file, new Date(), new Date());
  write('other.txt', 'not ours');
  await quiet();
  expect(calls).toEqual(['a01234']);
});

it('follows included files, one that appears later, and a link that points elsewhere', async () => {
  fs.mkdirSync(at('parts'));
  fs.mkdirSync(at('v1'));
  fs.mkdirSync(at('v2'));
  write('v1/gateway.yaml', '1');
  write('v2/gateway.yaml', '2');
  // As Kubernetes gives a file to a program.
  fs.symlinkSync('v1', at('data'));
  fs.symlinkSync('data/gateway.yaml', at('gateway.yaml'));
  start([at('gateway.yaml')]);
  watch!.watch([at('gateway.yaml'), at('parts/agents.yaml')]);
  write('parts/agents.yaml', 'new');
  await until(() => calls.length === 1);
  fs.symlinkSync('v2', at('data.tmp'));
  fs.renameSync(at('data.tmp'), at('data'));
  await until(() => calls.length === 2);
  expect(calls[1]).toBe('2');
  write('v2/gateway.yaml', '3');
  await until(() => calls.length === 3);
  watch!.close();
  write('v2/gateway.yaml', '4');
  await quiet();
  expect(calls).toEqual(['1', '2', '3']);
});

it('tells of a change between the reading and the watching', async () => {
  const file = write('gateway.yaml', 'a');
  fs.utimesSync(file, 1, 1);
  const readAt = Date.now();
  write('gateway.yaml', 'b');
  start([file], readAt);
  await until(() => calls.length === 1);
  expect(calls).toEqual(['b']);
});

it('looks by itself where the system does not tell of changes', async () => {
  jest.spyOn(jest.requireActual('fs'), 'watch').mockImplementation(() => { throw Object.assign(new Error('no more watches'), { code: 'ENOSPC' }); });
  const file = write('gateway.yaml', 'a');
  start([file]);
  expect(fs.watch).toHaveBeenCalled();
  fs.writeFileSync(file, 'b');
  await until(() => calls.length === 1);
  expect(calls).toEqual(['b']);
});

it('names the files of a configuration, also when one of them cannot be read', async () => {
  const main = write('gateway.yaml', '$include: agents.yaml\nchannels: {}\n');
  write('agents.yaml', 'agents: { helper: { instructions: hi } }\n');
  expect((await readGatewayConfig(main)).files).toEqual([main, at('agents.yaml')]);
  write('gateway.yaml', '$include: [agents.yaml, missing.yaml]\n');
  const seen: string[] = [];
  await expect(readGatewayConfig(main, { onFile: (file) => seen.push(file) })).rejects.toThrow('was not found');
  expect(seen).toEqual([main, at('agents.yaml'), at('missing.yaml')]);
});

it('gives a gateway a file that was broken in between', async () => {
  const text = (word: string) => `gateway: { port: 0 }\nagents:\n  helper:\n    instructions: ${word}\n`;
  const file = write('gateway.yaml', text('one'));
  const gateway = await gatewayFromConfig(file);
  await gateway.start();
  try {
    const results: string[] = [];
    watch = watchGatewayConfig([file], () => void gateway.reload(() => readGatewayConfig(file)).then(({ last_result }) => results.push(last_result)));
    fs.writeFileSync(file, 'agents:\n  helper:\n    instr');
    await until(() => results.length === 1);
    fs.writeFileSync(file, text('two'));
    await until(() => results.length === 2);
    expect(results).toEqual(['failed', 'ok']);
  } finally {
    await gateway.stop();
  }
});
