/**
 * Python parity: `Agent(session_id=...)` keeps its conversation without a `db`.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Agent } from '../../../src';
import { forkAgent } from '../../../src/agent/fork';
import { SessionFileStore } from '../../../src/session/file-store';
import { Logger } from '../../../src/utils/logger';

describe('an agent with a sessionId and no db', () => {
  let home: string;
  let server: ModelServer;
  const before = process.env.PRAISONAI_HOME;
  const sessions = () => path.join(home, 'cli', 'sessions');
  const files = () => (fs.existsSync(sessions()) ? fs.readdirSync(sessions()) : []);
  const agent = (options: Record<string, unknown> = {}) => new Agent({
    name: 'Memo', instructions: 'Be brief.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, ...options,
  } as any);
  const texts = (request: any) => (request.body.messages as any[]).filter((m) => m.role !== 'system').map((m) => m.content);

  beforeEach(async () => {
    home = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-session-'));
    process.env.PRAISONAI_HOME = home;
    server = await startModelServer(() => ({ text: 'Noted.' }));
  });
  afterEach(async () => {
    if (before === undefined) delete process.env.PRAISONAI_HOME;
    else process.env.PRAISONAI_HOME = before;
    await server.close();
    fs.rmSync(home, { recursive: true, force: true });
  });

  it('remembers in a new agent', async () => {
    await agent({ sessionId: 'user-1' }).chat('My name is Ada.');
    await agent({ sessionId: 'user-1' }).chat('Who am I?');
    expect(texts(server.requests[1])).toEqual(['My name is Ada.', 'Noted.', 'Who am I?']);
  });

  it('says once where it is saved, unless that was asked for', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      await jest.isolateModulesAsync(async () => {
        const { sessionFiles } = await import('../../../src/session/file-store');
        const { Logger: Fresh } = await import('../../../src/utils/logger');
        const said = jest.spyOn(Fresh, 'warnAlways').mockResolvedValue(undefined as never);
        const row = (id: string) => ({ id, sessionId: 's', role: 'user', content: 'hi', createdAt: 1 }) as any;
        await sessionFiles()!.saveMessage(row('1'));
        expect(said).not.toHaveBeenCalled();
        await sessionFiles(true)!.saveMessage(row('2'));
        await sessionFiles(true)!.saveMessage(row('3'));
        expect(said.mock.calls).toEqual([[expect.stringContaining(`saved in ${sessions()}`)]]);
      });
    } finally {
      warn.mockRestore();
    }
  });

  it('on Cloudflare Workers says that a db is needed, and writes no file', async () => {
    const navigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'Cloudflare-Workers' }, configurable: true });
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      await agent({ sessionId: 'w', autoPersist: false }).chat('Hello.');
      expect(warn).not.toHaveBeenCalled();
      await agent({ sessionId: 'w' }).chat('Hello.');
      await agent({ sessionId: 'w' }).chat('Hello.');
      expect(warn.mock.calls).toEqual([[expect.stringMatching(/Workers keep no files.*Give the agent a db/)]]);
      expect(files()).toEqual([]);
    } finally {
      warn.mockRestore();
      if (navigator) Object.defineProperty(globalThis, 'navigator', navigator);
      else delete (globalThis as any).navigator;
    }
  });

  it('keeps ids apart that differ in case only', async () => {
    await agent({ sessionId: 'Bob' }).chat('I am the first.');
    await agent({ sessionId: 'bob' }).chat('Hello.');
    expect(texts(server.requests[1])).toEqual(['Hello.']);
    expect(new Set(files().map((name) => name.toLowerCase())).size).toBe(2);
  });

  it('keeps the rest of a chat whose last line was cut off', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      await agent({ sessionId: 's' }).chat('One.');
      fs.appendFileSync(path.join(sessions(), files()[0]), '{"message":{"id":"x","sessionId":"s","role":"us');
      await agent({ sessionId: 's' }).chat('Two.');
      await agent({ sessionId: 's' }).chat('Three.');
      expect(texts(server.requests[2])).toEqual(['One.', 'Noted.', 'Two.', 'Noted.', 'Three.']);
      expect(warn.mock.calls.filter(([text]) => /line 3/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('takes a number as an id, the same as its text', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      await agent({ sessionId: 42 }).chat('One.');
      await agent({ sessionId: 42 }).chat('Two.');
      await agent({ sessionId: '42' }).chat('Three.');
      expect(texts(server.requests[2])).toEqual(['One.', 'Noted.', 'Two.', 'Noted.', 'Three.']);
      expect(files()).toEqual(['42.jsonl']);
      expect((await new SessionFileStore().listSessions()).map(({ id }) => id)).toEqual(['42']);
      const next = agent({ sessionId: 42 });
      await next.clearHistory();
      await next.chat('Four.');
      expect(texts(server.requests[3])).toEqual(['Four.']);
      expect(warn.mock.calls.filter(([text]) => /could not/.test(String(text)))).toEqual([]);
    } finally {
      warn.mockRestore();
    }
  });

  it('takes 0 as an id', async () => {
    await agent({ sessionId: 0 }).chat('One.');
    await agent({ sessionId: 0 }).chat('Two.');
    expect(texts(server.requests[1])).toEqual(['One.', 'Noted.', 'Two.']);
    expect(files()).toEqual(['0.jsonl']);
  });

  it('writes nothing without a sessionId', async () => {
    await agent().chat('Hello.');
    expect(files()).toEqual([]);
  });

  it('follows autoPersist and autoRestore', async () => {
    await agent({ sessionId: 's', autoPersist: false }).chat('Not kept.');
    expect(files()).toEqual([]);
    await agent({ sessionId: 's', autoPersist: false }).runGoal('A task.', 'A secret goal.', { maxTurns: 1 });
    expect(files()).toEqual([]);
    server.requests.length = 0;
    await agent({ sessionId: 's', autoPersist: false }).chat('Not kept.');
    await agent({ sessionId: 's' }).chat('Kept.');
    await agent({ sessionId: 's', autoRestore: false }).chat('Fresh.');
    expect(texts(server.requests[2])).toEqual(['Fresh.']);
  });

  it('forgets with clearHistory, also before the first turn', async () => {
    await agent({ sessionId: 's' }).chat('Old.');
    const next = agent({ sessionId: 's' });
    await next.clearHistory();
    await next.chat('New.');
    expect(texts(server.requests[1])).toEqual(['New.']);
  });

  it('is not used by copies for the callers of a server', async () => {
    const template = agent({ sessionId: 's' });
    await template.chat('Mine.');
    const [name] = files();
    const saved = fs.readFileSync(path.join(sessions(), name), 'utf8');
    await forkAgent(template, 's').chat('A caller.');
    await forkAgent(template).chat('A one-off.');
    expect(texts(server.requests[1])).toEqual(['A caller.']);
    expect(files()).toEqual([name]);
    expect(fs.readFileSync(path.join(sessions(), name), 'utf8')).toBe(saved);
  });

  it('says once when the chat cannot be read, not with every turn', async () => {
    fs.mkdirSync(path.join(sessions(), 's.jsonl'), { recursive: true }); // reading a folder fails for every user
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      const one = agent({ sessionId: 's' });
      for (const text of ['One.', 'Two.', 'Three.']) expect(await one.chat(text)).toBe('Noted.');
      expect(texts(server.requests[2])).toEqual(['One.', 'Noted.', 'Two.', 'Noted.', 'Three.']);
      expect(warn.mock.calls.filter(([text]) => /could not be read/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('says once when the folder cannot be written, and still answers', async () => {
    fs.writeFileSync(path.join(home, 'cli'), 'a file where the folder should be');
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      const one = agent({ sessionId: 's' });
      expect(await one.chat('One.')).toBe('Noted.');
      expect(await one.chat('Two.')).toBe('Noted.');
      expect(texts(server.requests[1])).toEqual(['One.', 'Noted.', 'Two.']);
      expect(warn.mock.calls.filter(([text]) => /could not be written/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });
});
