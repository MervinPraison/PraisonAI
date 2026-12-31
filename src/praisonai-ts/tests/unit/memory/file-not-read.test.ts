/** Stores that keep a file must not replace what they have not read. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createFileCache } from '../../../src/cache';
import { createHistoryManager, InteractiveTUI } from '../../../src/cli/features/interactive-tui';
import { FileMemory } from '../../../src/memory/file-memory';
import { InsightStore } from '../../../src/memory/learn';
import { Logger } from '../../../src/utils/logger';

let dir: string;
let file: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'not-read-'));
  file = path.join(dir, 'data.json');
  jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
});
afterEach(() => {
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});
const text = (name = file) => fs.readFileSync(name, 'utf8');
const failure = Object.assign(new Error('too many open files'), { code: 'EMFILE' });
const others = () => fs.readdirSync(dir).filter((name) => name !== path.basename(file));

describe('learn', () => {
  const open = () => new InsightStore({ storePath: file });

  it('keeps a damaged file under another name', () => {
    fs.writeFileSync(file, '{"insights_0": {"id": "insi');
    const store = open();
    expect(text()).toBe('{"insights_0": {"id": "insi');
    store.add('new');
    expect(others()).toEqual([expect.stringMatching(/^data\.json\.corrupt-\d+$/)]);
    expect(text(path.join(dir, others()[0]))).toBe('{"insights_0": {"id": "insi');
    expect(open().listAll().map(({ content }) => content)).toEqual(['new']);
  });

  it('writes back what it knows when the file is damaged later', () => {
    const store = open();
    store.add('first');
    fs.writeFileSync(file, '{');
    store.add('second');
    expect(open().listAll().map(({ content }) => content).sort()).toEqual(['first', 'second']);
  });

  it('refuses to add while the file cannot be read, and still answers', () => {
    fs.mkdirSync(file); // reading a folder fails
    const store = open();
    expect(store.listAll()).toEqual([]);
    expect(() => store.add('new')).toThrow(/EISDIR/);
    fs.rmdirSync(file);
    store.add('new');
    fs.rmSync(file);
    fs.mkdirSync(file);
    expect(store.listAll().map(({ content }) => content)).toEqual(['new']);
  });
});

describe('FileMemory', () => {
  it('says that the file cannot be read, and keeps it', async () => {
    const first = await new FileMemory({ filePath: file }).add('kept', 'user');
    const memory = new FileMemory({ filePath: file });
    jest.spyOn(fs.promises, 'readFile').mockRejectedValueOnce(failure);
    await expect(memory.compact()).rejects.toBe(failure);
    expect(await memory.getAll()).toEqual([first]);
    await memory.compact();
    expect(await new FileMemory({ filePath: file }).getAll()).toEqual([first]);
  });

  it('compact() keeps what others added since, and lines it cannot read', async () => {
    const a = new FileMemory({ filePath: file });
    const b = new FileMemory({ filePath: file });
    const gone = await a.add('gone', 'user');
    await b.getAll();
    await a.delete(gone.id);
    fs.appendFileSync(file, '{"id": "half\n');
    const kept = await a.add('kept', 'user');
    await b.compact();
    expect(await new FileMemory({ filePath: file }).getAll()).toEqual([kept]);
    expect(text()).toBe(`{"id": "half\n${JSON.stringify(kept)}\n`);
  });

  it('keeps an entry that is added while it compacts', async () => {
    const memory = new FileMemory({ filePath: file });
    await memory.add('one', 'user');
    await Promise.all([memory.compact(), memory.add('two', 'user'), memory.compact(), memory.add('three', 'user')]);
    expect((await new FileMemory({ filePath: file }).getAll()).map(({ content }) => content).sort()).toEqual(['one', 'three', 'two']);
  });
});

it('FileCache does not start a list again because it could not be read', async () => {
  const cache = createFileCache({ cacheDir: dir });
  await cache.listPush('log', 'one');
  jest.spyOn(fs.promises, 'readFile').mockRejectedValueOnce(failure);
  await expect(cache.listPush('log', 'two')).rejects.toBe(failure);
  await cache.listPush('log', 'three');
  expect(await cache.listRange('log', 0)).toEqual(['one', 'three']);
  jest.spyOn(fs.promises, 'readFile').mockRejectedValueOnce(failure);
  expect(await cache.get('list_log')).toBeUndefined();
});

describe('prompt history', () => {
  it('a manager that did not load() adds to the file', async () => {
    fs.writeFileSync(file, 'one\ntwo');
    const manager = createHistoryManager(3, file);
    manager.add('three');
    manager.add('four');
    await manager.save();
    await manager.save();
    expect(text()).toBe('two\nthree\nfour');
    const loaded = createHistoryManager(3, file);
    await loaded.load();
    loaded.add('five');
    await loaded.save();
    expect(text()).toBe('three\nfour\nfive');
    const cleared = createHistoryManager(3, file);
    cleared.clear();
    await cleared.save();
    expect(text()).toBe('');
  });

  it('keeps what several chats add to one file', async () => {
    fs.writeFileSync(file, 'old');
    const chats = Array.from({ length: 6 }, () => new InteractiveTUI({ historyFile: file, maxHistorySize: 100 }) as any);
    const managers = Array.from({ length: 6 }, () => createHistoryManager(100, file));
    await Promise.all([...chats.map((chat) => chat.loadHistory()), ...managers.map((manager) => manager.load())]);
    chats.forEach((chat, i) => { chat.addToHistory(`chat ${i} a`); chat.addToHistory(`chat ${i} b`); });
    managers.forEach((manager, i) => manager.add(`manager ${i}`));
    await Promise.all([...chats.map((chat) => chat.saveHistory()), ...managers.map((manager) => manager.save())]);
    const lines = text().split('\n');
    expect(lines[0]).toBe('old');
    expect(lines.slice(1).sort()).toEqual([0, 1, 2, 3, 4, 5].flatMap((i) => [`chat ${i} a`, `chat ${i} b`, `manager ${i}`]).sort());
    // The lines of one chat stay together, and are not saved twice.
    expect(lines[lines.indexOf('chat 2 a') + 1]).toBe('chat 2 b');
    await chats[0].saveHistory();
    expect(text().split('\n')).toEqual(lines);
    expect(others()).toEqual([]);
  });

  it('is left alone when it could not be read', async () => {
    fs.writeFileSync(file, 'one');
    jest.spyOn(fs.promises, 'readFile').mockRejectedValue(failure);
    const manager = createHistoryManager(3, file);
    manager.add('two');
    await manager.save();
    const chat = new InteractiveTUI({ historyFile: file }) as any;
    await chat.loadHistory();
    await chat.saveHistory();
    expect(text()).toBe('one');
  });
});
