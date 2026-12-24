import { afterEach, beforeEach, describe, expect, it } from '@jest/globals';
import { mkdtemp, readdir, rm, writeFile } from 'fs/promises';
import { spawnSync } from 'child_process';
import { tmpdir } from 'os';
import { join, resolve } from 'path';
import { createFileCache } from '../../../src/cache';
import { createStoredSession, FileSessionStore, MemorySessionStore } from '../../../src/session/store';

const KEYS = ['a/b', 'a_b', 'a:b', 'a b', 'a.b', '../a_b', 'பாடல்', '你好吗呀', 'x'.repeat(400), 'x'.repeat(401)];

describe('similar keys stay separate', () => {
  let dir: string;
  beforeEach(async () => { dir = await mkdtemp(join(tmpdir(), 'praison-keys-')); });
  afterEach(async () => { await rm(dir, { recursive: true, force: true }); });

  it('in the file cache', async () => {
    const cache = createFileCache({ cacheDir: dir });
    await cache.set('a/b', 'slash');
    expect(await cache.get('a_b')).toBeUndefined();
    expect(await cache.get('a:b')).toBeUndefined();

    for (const key of KEYS) await cache.set(key, `value of ${key}`);
    const reopened = createFileCache({ cacheDir: dir });
    for (const key of KEYS) expect(await reopened.get(key)).toBe(`value of ${key}`);
    expect((await reopened.keys()).sort()).toEqual([...KEYS].sort());
    expect(await reopened.size()).toBe(KEYS.length);

    expect(await reopened.delete('a:b')).toBe(true);
    expect(await reopened.has('a:b')).toBe(false);
    expect(await reopened.get('a/b')).toBe('value of a/b');
    await reopened.clear();
    expect(await readdir(dir)).toEqual([]);
  });

  it('in file cache lists', async () => {
    const cache = createFileCache({ cacheDir: dir });
    await Promise.all([cache.listPush('u/1', 'a'), cache.listPush('u:1', 'b'), cache.listPush('u_1', 'c')]);
    expect(await Promise.all(['u/1', 'u:1', 'u_1'].map(key => cache.listRange(key, 0)))).toEqual([['a'], ['b'], ['c']]);
  });

  it('and plain keys written by earlier versions are still found', async () => {
    await writeFile(join(dir, 'answer_1.json'), JSON.stringify({ value: 42, createdAt: 1 }));
    const cache = createFileCache({ cacheDir: dir });
    expect(await cache.get('answer_1')).toBe(42);
    expect(await cache.keys()).toEqual(['answer_1']);
  });

  it('in session stores, and saved session files are still found', async () => {
    const ids = ['a/b', 'a_b', 'a:b'];
    const file = join(dir, 'sessions.json');
    await writeFile(file, JSON.stringify([{ ...createStoredSession({ old: true }), id: 'user:1/x' }]));
    const saved = new FileSessionStore(file);
    await saved.load();
    expect((await saved.get('user:1/x'))?.data).toEqual({ old: true });
    for (const id of ids) await saved.set({ ...createStoredSession({ id }), id });
    await saved.save();
    const reopened = new FileSessionStore(file);
    await reopened.load();
    const memory = new MemorySessionStore();
    for (const id of ids) await memory.set({ ...createStoredSession({ id }), id });
    for (const id of ids) {
      expect((await reopened.get(id))?.data).toEqual({ id });
      expect((await memory.get(id))?.data).toEqual({ id });
    }
    expect((await reopened.get('user:1/x'))?.data).toEqual({ old: true });
  });

  it('in the cache command', async () => {
    const script = `
      const { execute } = require(${JSON.stringify(resolve(__dirname, '../../../src/cli/commands/cache.ts'))});
      (async () => {
        await execute(['set', 'a/b', 'slash'], { json: true });
        await execute(['set', 'a_b', 'plain'], { json: true });
        for (const key of ['a/b', 'a_b', 'a:b']) await execute(['get', key], { json: true });
        await execute(['list'], { json: true });
      })();`;
    const run = spawnSync(process.execPath, ['-r', 'ts-node/register/transpile-only', '-e', script], {
      cwd: resolve(__dirname, '../../..'), encoding: 'utf-8', env: { PATH: process.env.PATH, HOME: dir, USERPROFILE: dir },
    });
    expect(run.stderr).toBe('');
    const out = run.stdout.replace(/\s/g, '');
    expect(out).toContain('"key":"a/b","value":"slash"');
    expect(out).toContain('"key":"a_b","value":"plain"');
    expect(out).toContain('"key":"a:b","found":false');
    expect(out).toContain('"count":2');
    expect(out.match(/"key":"a\/b"/g)).toHaveLength(3);
  }, 15000);
});
