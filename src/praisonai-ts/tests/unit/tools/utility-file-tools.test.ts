/** `builtinTools.readFile` and `builtinTools.grepFiles` and files of keys or passwords. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { builtinTools } from '../../../src/tools/utility-tools';

const { readFile, grepFiles } = builtinTools;
const allowed = { allowSecretFiles: true };
let folder: string;
const at = (name: string) => path.join(folder, name);

beforeAll(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'file-tools-'));
  fs.writeFileSync(at('.env'), 'TOKEN=one');
  fs.writeFileSync(at('.env.example'), 'TOKEN=');
  fs.writeFileSync(at('notes.txt'), 'the TOKEN is in .env');
  fs.symlinkSync(at('.env'), at('link.txt'));
});
afterAll(() => fs.rmSync(folder, { recursive: true, force: true }));

it.each(['.env', 'link.txt'])('readFile leaves %s alone, unless your code allows it', async (name) => {
  const refused = await readFile(at(name));
  expect(refused).toEqual({ success: false, error: expect.stringContaining('allowSecretFiles') });
  await expect(readFile(at(name), allowed)).resolves.toEqual({ success: true, data: 'TOKEN=one' });
});

it('readFile reads other files as before, and says when there is none', async () => {
  await expect(readFile(at('notes.txt'))).resolves.toEqual({ success: true, data: 'the TOKEN is in .env' });
  await expect(readFile(at('.env.example'))).resolves.toMatchObject({ success: true });
  await expect(readFile(at('none.txt'))).resolves.toEqual({ success: false, error: expect.stringContaining('ENOENT') });
});

it('grepFiles searches the other files and names those it left out', async () => {
  const files = ['.env', 'link.txt', 'none.txt', 'notes.txt'].map(at);
  const found = await grepFiles('token', files);
  expect(found).toMatchObject({ success: true, skipped: files.slice(0, 2) });
  expect(found.data!.map(({ file }) => file)).toEqual([at('notes.txt')]);
  const all = await grepFiles('token', files, {}, allowed);
  expect(all.data).toHaveLength(3);
  expect(all).not.toHaveProperty('skipped');
});

it('a model cannot allow it', async () => {
  const server = await startModelServer();
  try {
    const more = { options: allowed, secrets: allowed };
    server.setScript([
      { tools: [{ name: 'readFile', args: { path: at('.env'), ...more } }, { name: 'grepFiles', args: { pattern: 'TOKEN', paths: [at('.env')], ...more } }] },
      { text: 'ok' },
    ]);
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, stream: false, verbose: false, tools: [readFile, grepFiles] });
    await expect(agent.chat('hi')).resolves.toBe('ok');
    expect(Object.keys(server.requests[0].body.tools[0].function.parameters.properties)).toEqual(['path']);
    expect(JSON.stringify(server.requests[1].messages)).not.toContain('TOKEN=one');
  } finally {
    await server.close();
  }
});
