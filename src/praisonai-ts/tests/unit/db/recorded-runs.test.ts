/** What an agent with a `db` leaves in `runs`, `tool_calls`, `traces` and `spans`, read back by a second connection. */
import { startModelServer, type ModelServer, type RecordedRequest, type ScriptedReply } from '../../helpers/http-model-server';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Agent, createDbTraceAdapter, db } from '../../../src';
import { forkAgent } from '../../../src/agent/fork';
import type { DbAdapter } from '../../../src/db';
import { resetObservabilityAdapter, setObservabilityAdapter } from '../../../src/observability';
import { FunctionTool } from '../../../src/tools/decorator';
import { Logger } from '../../../src/utils/logger';

const KEY = `sk-${'a1B2'.repeat(12)}`;
const lastUser = (request: RecordedRequest) => String(request.messages.filter((m) => m.role === 'user').pop()?.content);
const oneTool = (request: RecordedRequest): ScriptedReply =>
  request.messages[request.messages.length - 1].role === 'tool'
    ? { text: 'It is sunny.', usage: { prompt: 30, completion: 4 } }
    : { tools: [{ name: 'weather', args: { city: lastUser(request), apiKey: KEY } }], usage: { prompt: 10, completion: 2 } };

describe('what an agent records in its db', () => {
  let dir: string;
  let server: ModelServer;
  let store: DbAdapter;
  let readBack: DbAdapter;
  const agent = (options: Record<string, unknown> = {}, run: () => unknown = () => 'sunny') => new Agent({
    name: 'Forecaster', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false,
    sessionId: 's', db: store,
    tools: [new FunctionTool({
      name: 'weather', description: 'The weather', parameters: { type: 'object', properties: { city: { type: 'string' } } }, execute: async () => run(),
    } as any)],
    ...options,
  } as any);

  beforeEach(async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-runs-'));
    server = await startModelServer(oneTool);
    store = db(`sqlite:${path.join(dir, 'data.db')}`);
    readBack = db(`sqlite:${path.join(dir, 'data.db')}`);
  });
  afterEach(async () => {
    resetObservabilityAdapter();
    await store.disconnect();
    await readBack.disconnect();
    await server.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('a run for each turn, with its messages, tokens and tool calls', async () => {
    const one = agent();
    await one.chat('Paris');
    await one.chat('Rome');
    const runs = await readBack.listRuns('s');
    expect(runs).toHaveLength(2);
    for (const run of runs) {
      expect(run).toMatchObject({
        agentName: 'Forecaster', status: 'completed',
        tokenUsage: { promptTokens: 40, completionTokens: 6, totalTokens: 46 }, metadata: { model: 'gpt-4o-mini', llmCalls: 2 },
      });
      expect(run.completedAt).toBeGreaterThanOrEqual(run.startedAt);
      const [call, ...more] = await readBack.getToolCalls(run.id);
      expect(more).toEqual([]);
      expect(call).toMatchObject({ name: 'weather', status: 'completed', result: 'sunny' });
      expect(call.arguments).not.toContain(KEY);
    }
    const messages = await readBack.getMessages('s');
    expect(new Set(messages.map((m) => m.runId))).toEqual(new Set(runs.map((run) => run.id)));
    expect(await readBack.getSession('s')).toMatchObject({ id: 's' });
  });

  it('a tool that fails, and a run that fails', async () => {
    await agent({}, () => { throw new Error('no signal'); }).chat('Paris');
    const [first] = await readBack.listRuns('s');
    expect(first.status).toBe('completed');
    expect((await readBack.getToolCalls(first.id))[0]).toMatchObject({ status: 'failed', error: expect.stringContaining('no signal') });

    server.setScript(() => ({ status: 401, error: { message: 'bad key' } }));
    await expect(agent({ sessionId: 'broken' }).chat('Paris')).rejects.toThrow();
    const [failed] = await readBack.listRuns('broken');
    expect(failed).toMatchObject({ status: 'failed', error: expect.stringContaining('bad key') });
    expect(failed.completedAt).toBeDefined();
  });

  it('a given runId, and copies that do not write over each other', async () => {
    const template = agent({ runId: 'mine' });
    await template.chat('Paris');
    await Promise.all(['a', 'b'].map((id) => forkAgent(template, id).chat('Rome')));
    const [[mine], [a], [b]] = await Promise.all(['s', 'a', 'b'].map((id) => readBack.listRuns(id)));
    expect(mine.id).toBe('mine');
    expect(new Set([mine.id, a.id, b.id]).size).toBe(3);
  });

  it.each([
    ['SQLite', () => ({ writes: store, reads: readBack })],
    ['memory', () => { const kept = db('memory:'); return { writes: kept, reads: kept }; }],
  ])('goes on with the run of a given runId, also in a later program (%s)', async (_name, open) => {
    const { writes, reads } = open();
    const ticket = () => agent({ runId: 'ticket-7', db: writes });
    const one = ticket();
    await one.chat('Paris');
    await writes.updateRun('ticket-7', { startedAt: 1000, metadata: { ...(await reads.getRun('ticket-7'))!.metadata, ticket: 7 } });
    await one.chat('Rome');
    server.setScript(() => ({ status: 401, error: { message: 'bad key' } }));
    await expect(ticket().chat('Oslo')).rejects.toThrow();
    const runs = await reads.listRuns('s');
    expect(runs).toHaveLength(1);
    expect(runs[0]).toMatchObject({
      id: 'ticket-7', startedAt: 1000, status: 'failed', error: expect.stringContaining('bad key'),
      tokenUsage: { promptTokens: 80, completionTokens: 12, totalTokens: 92 }, metadata: { ticket: 7, llmCalls: 4 },
    });
    expect(await reads.getToolCalls('ticket-7')).toHaveLength(2);
  });

  it('nothing with autoPersist: false', async () => {
    await agent({ autoPersist: false }).chat('Paris');
    expect(await readBack.listRuns('s')).toEqual([]);
    expect(await readBack.getMessages('s')).toEqual([]);
  });

  it('answers when runs cannot be written, and says so once', async () => {
    store.createRun = async () => { throw new Error('disk full'); };
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    try {
      const one = agent();
      expect(await one.chat('Paris')).toBe('It is sunny.');
      expect(await one.chat('Rome')).toBe('It is sunny.');
      expect(warn.mock.calls.filter(([text]) => /could not be recorded/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
    expect((await readBack.getMessages('s')).length).toBeGreaterThan(3);
  });

  it('traces and spans, with createDbTraceAdapter', async () => {
    const tracing = createDbTraceAdapter(store);
    const ids: string[] = [];
    const start = tracing.startTrace.bind(tracing);
    tracing.startTrace = (...args) => {
      const trace = start(...args);
      ids.push(trace.traceId);
      return trace;
    };
    setObservabilityAdapter(tracing);
    await agent().chat('Paris');
    await tracing.flush();
    expect(ids).toHaveLength(1);
    expect(await readBack.getTrace(ids[0])).toMatchObject({ status: 'completed', completedAt: expect.any(Number) });
    const spans = await readBack.getSpans(ids[0]);
    const kinds = spans.map((span) => span.attributes?.kind);
    expect(kinds.filter((kind) => kind === 'llm')).toHaveLength(2);
    expect(kinds.filter((kind) => kind === 'tool')).toHaveLength(1);
    expect(spans.every((span) => span.completedAt! >= span.startedAt)).toBe(true);
    expect(JSON.stringify(spans)).not.toContain('Paris');
  });
});
