/** The hooks of a `Memory`, by themselves and in an agent. */
import { Agent, Memory, MemoryHooks, createEncryptionHooks, createLoggingHooks } from '../../../src';
import { mockModel } from '../../../src/testing';
import { Logger } from '../../../src/utils/logger';

describe('MemoryHooks', () => {
  it('beforeRetrieve: null cancels, nothing keeps the key', async () => {
    expect(await new MemoryHooks({ beforeRetrieve: () => null }).beforeRetrieve('a')).toBeNull();
    expect(await new MemoryHooks({ beforeRetrieve: (() => undefined) as any }).beforeRetrieve('a')).toBe('a');
    expect(await new MemoryHooks({ beforeRetrieve: (key) => `${key}2` }).beforeRetrieve('a')).toBe('a2');
  });

  it('logging hooks log searches too, and keep the metadata', async () => {
    const lines: string[] = [];
    const memory = new Memory({ hooks: createLoggingHooks((line) => lines.push(line)) });
    const { id } = await memory.add('I like tea', 'user', { source: 'chat' });
    expect((await memory.search('tea'))[0].entry.metadata).toEqual({ source: 'chat' });
    await memory.retrieve(id);
    await memory.remove(id);
    expect(lines).toEqual([
      `Storing: ${id}`, `Stored: ${id}`, 'Searching: tea', 'Searched: tea (1 results)',
      `Retrieving: ${id}`, `Retrieved: ${id} (found)`, `Deleting: ${id}`, `Deleted: ${id} (success)`,
    ].map((line) => `[Memory] ${line}`));
  });
});

describe('Memory with hooks', () => {
  it('stores what a hook makes of an entry, or not at all', async () => {
    const memory = new Memory({
      hooks: { beforeStore: (key, value) => (value === 'skip' ? null : { key: 'k', value: value.toUpperCase() }) },
    });
    await memory.add('skip', 'user');
    expect(memory.size).toBe(0);
    expect(await memory.add('tea', 'user', { a: 1 })).toMatchObject({ id: 'k', content: 'TEA', metadata: { a: 1 } });
    expect(memory.getAll().map(({ content }) => content)).toEqual(['TEA']);
  });

  it('asks the hooks before and after it looks something up or deletes it', async () => {
    const hooks = new MemoryHooks({
      beforeSearch: (query) => (query === 'no' ? null : { query: 'tea', options: { limit: 1 } }),
      afterSearch: (_query, results) => results.map((hit) => ({ ...hit, score: 7 })),
      beforeRetrieve: (key) => (key === 'no' ? null : key),
      afterRetrieve: (_key, value) => `${value}!`,
      beforeDelete: () => false,
    });
    const memory = new Memory({ hooks });
    const { id } = await memory.add('green tea', 'user');
    await memory.add('black tea', 'user');
    expect(await memory.search('no')).toEqual([]);
    expect((await memory.search('drinks')).map(({ score }) => score)).toEqual([7]);
    expect(await memory.retrieve('no')).toBeUndefined();
    expect((await memory.retrieve(id))?.content).toBe('green tea!');
    expect(await memory.remove(id)).toBe(false);
    expect(memory.size).toBe(2);
  });

  it.each([false, true])('decrypts what retrieve() and search() give back, and keeps it encrypted (async: %s)', async (later) => {
    const encrypt = (text: string) => `saved ${Buffer.from(text).toString('base64')}`;
    const decrypt = (saved: string) => Buffer.from(saved.slice('saved '.length), 'base64').toString();
    const memory = new Memory({ hooks: later ? createEncryptionHooks(async (text) => encrypt(text), async (saved) => decrypt(saved)) : createEncryptionHooks(encrypt, decrypt) });
    const { id } = await memory.add('1 Main Street', 'user', { source: 'chat' });
    const [hit] = await memory.search('saved');
    expect(hit.entry).toMatchObject({ id, content: '1 Main Street', metadata: { source: 'chat' } });
    expect(hit.score).toBeGreaterThan(0);
    expect((await memory.retrieve(id))?.content).toBe('1 Main Street');
    expect(memory.getAll()[0].content).toBe(encrypt('1 Main Street'));
  });

  it('says once that get() and delete() run none', () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      const memory = new Memory({ hooks: { afterRetrieve: (_key, value) => value } });
      memory.get('a');
      memory.get('a');
      new Memory({ hooks: { beforeStore: () => null } }).get('a');
      expect(warn.mock.calls).toEqual([[expect.stringContaining('await memory.retrieve(id)')]]);
    } finally {
      warn.mockRestore();
    }
  });

  it('works in the memory of an agent', async () => {
    const memory = new Memory({ hooks: { beforeStore: (key, value) => ({ key, value: value.replace(/\d{4,}/g, '[number]') }) } });
    await new Agent({ name: 'A', instructions: 'Help.', llm: mockModel(['ok']), memory, stream: false }).chat('My card is 12345678');
    expect(memory.getAll().map(({ content }) => content)).toEqual(['My card is [number]', 'ok']);
    expect(memory.getAll()[0].metadata).toMatchObject({ agent: 'A' });
  });
});
