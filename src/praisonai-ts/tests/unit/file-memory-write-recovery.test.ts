import { promises as fs } from 'fs';
import * as os from 'os';
import * as path from 'path';
import { FileMemory } from '../../src/memory/file-memory';

describe('FileMemory write recovery', () => {
  let tempDir: string;

  beforeEach(async () => {
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'praisonai-write-recovery-'));
  });

  afterEach(async () => {
    jest.restoreAllMocks();
    await fs.rm(tempDir, { recursive: true, force: true });
  });

  test('persists later writes after the filesystem becomes available again', async () => {
    const directory = path.join(tempDir, 'store');
    const unavailableDirectory = path.join(tempDir, 'unavailable');
    await fs.mkdir(directory);
    const filePath = path.join(directory, 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    const initial = await memory.add('Before interruption', 'user');

    await fs.rename(directory, unavailableDirectory);
    await expect(memory.add('During interruption', 'user')).rejects.toMatchObject({ code: 'ENOENT' });
    await fs.rename(unavailableDirectory, directory);

    const recovered = await memory.add('After recovery', 'assistant');
    const reopened = new FileMemory({ filePath });
    expect(await reopened.getAll()).toEqual([initial, recovered]);
  });

  test('preserves each write result and continues queued writes after a rejection', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    const initial = await memory.add('Before interruption', 'user');
    const appendFile = fs.appendFile;
    const failure = new Error('Temporary append failure');
    let releaseFailure!: () => void;
    let notifyAppend!: () => void;
    const blocked = new Promise<void>(resolve => { releaseFailure = resolve; });
    const started = new Promise<void>(resolve => { notifyAppend = resolve; });
    jest.spyOn(fs, 'appendFile').mockImplementationOnce(async () => {
      notifyAppend();
      await blocked;
      throw failure;
    }).mockImplementation(appendFile);

    const failed = memory.add('Failed write', 'user');
    const queued = memory.add('Queued write', 'assistant');
    const settled = Promise.allSettled([failed, queued]);
    await started;
    releaseFailure();
    const [first, second] = await settled;

    expect(first).toEqual({ status: 'rejected', reason: failure });
    expect(second.status).toBe('fulfilled');
    if (second.status !== 'fulfilled') throw second.reason;
    const later = await memory.add('Later write', 'user');
    const reopened = new FileMemory({ filePath });
    expect(await reopened.getAll()).toEqual([initial, second.value, later]);
  });

  test.each([1, 2])('preserves later records after %i partial append failures', async (failures) => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    const initial = await memory.add('Before interruption', 'user');
    const appendFile = fs.appendFile;
    const failure = Object.assign(new Error('Disk full after a partial write'), { code: 'ENOSPC' });
    let attempts = 0;
    jest.spyOn(fs, 'appendFile').mockImplementation(async (file, data, options) => {
      if (attempts++ < failures) {
        // Write an actual unterminated JSON prefix before reporting failure.
        await appendFile(file, String(data).slice(0, 20), options);
        throw failure;
      }
      await appendFile(file, data, options);
    });

    for (let attempt = 0; attempt < failures; attempt++) {
      await expect(memory.add('Interrupted write', 'user')).rejects.toBe(failure);
    }
    const recovered = await memory.add('Recovered write', 'assistant');
    const later = await memory.add('Later write', 'user');
    const reopened = new FileMemory({ filePath });
    expect(await reopened.getAll()).toEqual([initial, recovered, later]);
  });

  test.each([
    ['incomplete JSON', false],
    ['complete JSON', true],
  ] as const)('preserves new records after loading an unterminated %s line', async (_, complete) => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const original = new FileMemory({ filePath });
    const initial = await original.add('Before restart', 'user');
    const last = { id: 'last-record', content: 'Last record', role: 'user', timestamp: initial.timestamp };
    const tail = complete ? JSON.stringify(last) : '{"id":"interrupted","content":';
    await fs.appendFile(filePath, tail);

    const restarted = new FileMemory({ filePath });
    const recovered = await restarted.add('After restart', 'assistant');
    const reopened = new FileMemory({ filePath });
    expect(await reopened.getAll()).toEqual(complete ? [initial, last, recovered] : [initial, recovered]);
  });

  /** Holds the next call of a file function until `release()`; then it goes on as usual. */
  const hold = (name: 'writeFile' | 'appendFile') => {
    const original: (...args: any[]) => Promise<any> = fs[name];
    let release!: () => void;
    let arrived!: () => void;
    const released = new Promise<void>(resolve => { release = resolve; });
    const started = new Promise<void>(resolve => { arrived = resolve; });
    (jest.spyOn(fs, name) as jest.SpyInstance).mockImplementationOnce(async (...args: any[]) => {
      arrived();
      await released;
      return original(...args);
    });
    return { started, release };
  };
  const full = () => Object.assign(new Error('No space left'), { code: 'ENOSPC' });
  const failNext = () => jest.spyOn(fs, 'appendFile').mockRejectedValueOnce(full());
  const contents = async (memory: FileMemory) => (await memory.getAll()).map(({ content }) => content);

  test('clear() removes an entry whose add() is still being written', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    await memory.add('before', 'user');

    const append = hold('appendFile');
    const adding = memory.add('during', 'user');
    await append.started;
    const clearing = memory.clear();
    append.release();
    await Promise.all([adding, clearing]);

    expect(memory.size).toBe(0);
    expect(await contents(new FileMemory({ filePath }))).toEqual([]);
  });

  test('a delete() that cannot be saved changes nothing and can be repeated', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    const { id } = await memory.add('kept', 'user');

    failNext();
    await expect(memory.delete(id)).rejects.toMatchObject({ code: 'ENOSPC' });
    expect(await contents(memory)).toEqual(['kept']);

    expect(await memory.delete(id)).toBe(true);
    expect(await memory.delete(id)).toBe(false);
    expect(await contents(new FileMemory({ filePath }))).toEqual([]);
  });

  test('an update() that cannot be saved or embedded changes nothing', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const embed = jest.fn(async (_text: string) => [1, 0]);
    const memory = new FileMemory({ filePath, embeddingProvider: { embed, embedBatch: async () => [] } });
    const entry = await memory.add('old', 'user', { a: 1 });
    const before = { ...entry };

    failNext();
    await expect(memory.update(entry.id, 'new')).rejects.toMatchObject({ code: 'ENOSPC' });
    embed.mockRejectedValueOnce(new Error('no embedding'));
    await expect(memory.update(entry.id, 'new')).rejects.toThrow('no embedding');
    expect(await memory.get(entry.id)).toEqual(before);
    expect(await memory.getVersions(entry.id)).toEqual([]);

    await Promise.all([memory.update(entry.id, 'new', { b: 2 }), memory.update(entry.id, 'newer', { c: 3 })]);
    const saved = await new FileMemory({ filePath }).get(entry.id);
    expect(saved).toMatchObject({ content: 'newer', metadata: { a: 1, b: 2, c: 3 } });
    expect((await memory.getVersions(entry.id)).map(({ content }) => content)).toEqual(['old', 'new']);
  });

  test('an update() that is still being embedded does not bring back a cleared entry', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    let finish!: () => void;
    const embedded = new Promise<void>(resolve => { finish = resolve; });
    const embed = async (text: string) => { if (text === 'new') await embedded; return [1]; };
    const memory = new FileMemory({ filePath, embeddingProvider: { embed, embedBatch: async () => [] } });
    const { id } = await memory.add('old', 'user');

    const updating = memory.update(id, 'new');
    await memory.clear();
    finish();
    expect(await updating).toBeNull();
    expect(await contents(new FileMemory({ filePath }))).toEqual([]);
  });

  test('a failed add() hides nothing at the default limit', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    (memory as any).maxEntries = 2; // Stand-in for the default of 10,000
    await memory.add('one', 'user');
    await memory.add('two', 'user');

    failNext();
    await expect(memory.add('lost', 'user')).rejects.toMatchObject({ code: 'ENOSPC' });
    expect(await contents(memory)).toEqual(['one', 'two']);
  });

  test('fromJSON() that cannot be written keeps the old entries, on disk too', async () => {
    const filePath = path.join(tempDir, 'new', 'memory.jsonl');
    const memory = new FileMemory({ filePath });
    const imported = { id: 'i', content: 'imported', role: 'user' as const, timestamp: 1 };
    await memory.fromJSON([{ ...imported, content: 'old' }]);

    const writeFile: (...args: any[]) => Promise<any> = fs.writeFile;
    const disk = (jest.spyOn(fs, 'writeFile') as jest.SpyInstance).mockImplementation(async (file: any, data: any) => {
      if (data) throw full(); // An empty file still fits on a full disk.
      return writeFile(file, data);
    });
    await expect(memory.fromJSON([imported])).rejects.toMatchObject({ code: 'ENOSPC' });
    disk.mockRestore();
    expect(await contents(memory)).toEqual(['old']);
    expect(await contents(new FileMemory({ filePath }))).toEqual(['old']);

    await memory.fromJSON([imported]);
    expect(await new FileMemory({ filePath }).getAll()).toEqual([imported]);
  });

  test('a read sees the writes that were started before it', async () => {
    const memory = new FileMemory({ filePath: path.join(tempDir, 'memory.jsonl') });
    await memory.initialize();
    const adding = memory.add('not awaited', 'user');
    expect(await contents(memory)).toEqual(['not awaited']);
    await adding;
  });

  test('a read right after update() sees the new text', async () => {
    const memory = new FileMemory({ filePath: path.join(tempDir, 'memory.jsonl') });
    const { id } = await memory.add('old', 'user');
    const updating = memory.update(id, 'new');
    expect((await memory.get(id))?.content).toBe('new');
    await updating;
  });

  test('a slow embedding does not undo a later update()', async () => {
    const filePath = path.join(tempDir, 'memory.jsonl');
    let finish!: () => void;
    const slow = new Promise<void>(resolve => { finish = resolve; });
    const embed = async (text: string) => { if (text === 'first') await slow; return [1]; };
    const memory = new FileMemory({ filePath, embeddingProvider: { embed, embedBatch: async () => [] } });
    const { id } = await memory.add('old', 'user');

    const updates = [memory.update(id, 'first'), memory.update(id, 'second')];
    // The content as it was when the read answered: the entry itself changes later
    const read = memory.get(id).then(entry => entry?.content);
    await new Promise(resolve => setImmediate(resolve));
    finish();
    await Promise.all(updates);
    expect(await read).toBe('second');
    expect((await new FileMemory({ filePath }).get(id))?.content).toBe('second');
  });

  /** A memory whose embedding of the text 'slow' waits for finish(). */
  function heldMemory() {
    const filePath = path.join(tempDir, 'memory.jsonl');
    let finish!: () => void;
    const held = new Promise<void>(resolve => { finish = resolve; });
    const embed = async (text: string) => { if (text === 'slow') await held; return [1]; };
    const memory = new FileMemory({ filePath, embeddingProvider: { embed, embedBatch: async () => [] } });
    return { filePath, memory, finish };
  }

  test('a slow update() does not hold up the reads of other entries', async () => {
    const { memory, finish } = heldMemory();
    const first = await memory.add('one', 'user');
    const second = await memory.add('two', 'user');

    const update = memory.update(first.id, 'slow');
    expect((await memory.get(second.id))?.content).toBe('two');
    expect((await memory.getAll()).map(entry => entry.content)).toEqual(['one', 'two']);
    finish();
    await update;
  });

  test('clear() also removes an entry whose add() is still being embedded', async () => {
    const { filePath, memory, finish } = heldMemory();

    const added = memory.add('slow', 'user');
    await memory.clear();
    finish();
    await added;

    expect(await memory.getAll()).toEqual([]);
    expect(await new FileMemory({ filePath }).getAll()).toEqual([]);
  });

  test('an update() does not write over entries imported after it was asked for', async () => {
    const { filePath, memory, finish } = heldMemory();
    const entry = await memory.add('old', 'user');

    const update = memory.update(entry.id, 'slow');
    await memory.fromJSON([{ ...entry, content: 'imported' }]);
    finish();

    expect(await update).toBeNull();
    expect((await memory.get(entry.id))?.content).toBe('imported');
    expect((await new FileMemory({ filePath }).get(entry.id))?.content).toBe('imported');
  });

  test.each(['delete', 'clear', 'fromJSON'])('a read does not wait for an update() that %s() has replaced', async (how) => {
    const { memory, finish } = heldMemory();
    const entry = await memory.add('old', 'user');

    const update = memory.update(entry.id, 'slow');
    if (how === 'delete') await memory.delete(entry.id);
    else if (how === 'clear') await memory.clear();
    else await memory.fromJSON([{ ...entry, content: 'imported' }]);

    expect((await memory.get(entry.id))?.content).toBe(how === 'fromJSON' ? 'imported' : undefined);
    finish();
    expect(await update).toBeNull();
  });

  test('indexSearch() finds the text of an update() saved after the index was built', async () => {
    const { memory, finish } = heldMemory();
    const { id } = await memory.add('apples', 'user');

    const update = memory.update(id, 'slow');
    await memory.buildIndex();
    finish();
    await update;

    expect((await memory.indexSearch('slow')).map(entry => entry.id)).toEqual([id]);
    expect(await memory.indexSearch('apples')).toEqual([]);
  });

  test('indexSearch() follows add(), fromJSON() and clear() after the index was built', async () => {
    const memory = new FileMemory({ filePath: path.join(tempDir, 'index.jsonl') });
    const first = await memory.add('apples', 'user');
    await memory.buildIndex();

    const second = await memory.add('bananas', 'user');
    expect((await memory.indexSearch('bananas')).map(entry => entry.id)).toEqual([second.id]);

    await memory.fromJSON([{ ...first, content: 'cherries' }]);
    expect((await memory.indexSearch('cherries')).map(entry => entry.id)).toEqual([first.id]);
    expect(await memory.indexSearch('apples')).toEqual([]);

    await memory.clear();
    expect(await memory.indexSearch('cherries')).toEqual([]);
  });
});
