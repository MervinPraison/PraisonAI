/** An answer that goes on while the page reloads: `ResumableStreams`, read as `useChat({ resume: true })` reads it. */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { AbstractChat, DefaultChatTransport, simulateReadableStream, uiMessageChunkSchema, type ChatState, type UIMessage } from 'ai';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, ResumableStreams } from '../../../src';
import { sendResponse } from '../../../src/utils/web-server';

/** A source that says what it is told to, and remembers how it was stopped. */
function script() {
  const waiting: unknown[] = [];
  let wake = () => {};
  const push = (...pieces: unknown[]) => { waiting.push(...pieces); wake(); };
  const seen = { runs: 0, signal: undefined as AbortSignal | undefined, closed: false };
  const source = (signal: AbortSignal) => {
    seen.runs++;
    seen.signal = signal;
    return (async function* () {
      try {
        for (;;) {
          while (waiting.length === 0 && !signal.aborted) {
            await new Promise<void>((resolve) => { wake = resolve; signal.addEventListener('abort', () => resolve(), { once: true }); });
          }
          const piece = waiting.shift();
          if (signal.aborted || piece === 'END') return;
          if (piece instanceof Error) throw piece;
          yield piece as string;
        }
      } finally {
        seen.closed = true;
      }
    })();
  };
  return { source, push, seen };
}

/** Everything a page can read so far, and a way to read on. */
function reader(response: Response) {
  const body = response.body!.getReader();
  const decoder = new TextDecoder();
  let text = '';
  const read = async () => {
    const { done, value } = await body.read();
    if (value) text += decoder.decode(value, { stream: true });
    return !done;
  };
  return {
    /** Until the page has seen `wanted`. */
    async until(wanted: string) {
      while (!text.includes(wanted)) if (!await read()) throw new Error(`The answer ended without ${wanted}: ${text}`);
      return text;
    },
    async rest() {
      while (await read()) { /* on */ }
      return text;
    },
    leave: () => body.cancel(),
  };
}
const said = (text: string) => [...text.matchAll(/^data: (\{.*"text-delta".*\})$/gm)].map(([, chunk]) => JSON.parse(chunk).delta).join('');
const chunksOf = (text: string) => text.split('\n\n').filter(Boolean).map((line) => line.slice('data: '.length));
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve)); };

let logged: jest.SpyInstance;
beforeEach(() => { logged = jest.spyOn(console, 'error').mockImplementation(() => {}); });
afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
});
const clock = () => jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask', 'setImmediate'] });

describe('a page that comes back', () => {
  it('gets the answer from the beginning and then what is new; the source runs once', async () => {
    const streams = new ResumableStreams();
    const { source, push, seen } = script();
    const first = reader(streams.start('c', source));
    push('one ');
    await first.until('one ');
    await first.leave();
    push('two ');
    await settle();
    expect(seen).toMatchObject({ runs: 1, closed: false });

    const response = streams.resume('c');
    expect(response.status).toBe(200);
    expect(response.headers.get('content-type')).toBe('text/event-stream');
    expect(response.headers.get('x-vercel-ai-ui-message-stream')).toBe('v1');
    const second = reader(response);
    await second.until('two ');
    push('three', 'END');
    const all = await second.rest();
    expect(said(all)).toBe('one two three');
    expect(all.endsWith('data: [DONE]\n\n')).toBe(true);
    for (const chunk of chunksOf(all).slice(0, -1)) {
      expect(await uiMessageChunkSchema().validate!(JSON.parse(chunk))).toMatchObject({ success: true });
    }
    expect(seen).toMatchObject({ runs: 1, closed: true });
    expect(seen.signal!.aborted).toBe(false);
  });

  it('gets 204 when nothing is known of the chat', () => {
    const response = new ResumableStreams().resume('nobody');
    expect([response.status, response.body, response.headers.get('cache-control')]).toEqual([204, null, 'no-store']);
  });

  it.each([undefined, '', { a: 1 }])('needs an id for its chat, not %j', (id) => {
    const { source, seen } = script();
    expect(() => new ResumableStreams().start(id as string, source)).toThrow(TypeError);
    expect(seen.runs).toBe(0);
  });

  it('gets a finished answer until keepSeconds have passed', async () => {
    clock();
    const streams = new ResumableStreams({ keepSeconds: 5 });
    const { source, push } = script();
    const page = reader(streams.start('c', source));
    push('done', 'END');
    const all = await page.rest();
    jest.advanceTimersByTime(4_999);
    expect(await reader(streams.resume('c')).rest()).toBe(all);
    jest.advanceTimersByTime(1);
    expect(streams.resume('c').status).toBe(204);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('sees that the answer failed, without the details', async () => {
    const streams = new ResumableStreams();
    const { source, push } = script();
    const page = reader(streams.start('c', source));
    push('half ', new Error('secret detail'));
    const all = await page.rest();
    expect(chunksOf(all).slice(-2)).toEqual(['{"type":"error","errorText":"An error occurred."}', '[DONE]']);
    expect(await reader(streams.resume('c')).rest()).toBe(all);
    expect(logged.mock.calls.flat().join()).toContain('secret detail');
  });

  it.each<[string, () => any]>([
    ['throws', () => { throw new Error('no model'); }],
    ['rejects', async () => { throw new Error('no model'); }],
    ['breaks off in chunks of its own', () => (async function* () { yield { type: 'start' }; throw new Error('no model'); })()],
  ])('sees the failure of a source that %s', async (_how, source) => {
    const page = reader(new ResumableStreams().start('c', source, { onError: (e) => `Sorry: ${(e as Error).message}` }));
    expect(chunksOf(await page.rest()).slice(-2)).toEqual(['{"type":"error","errorText":"Sorry: no model"}', '[DONE]']);
  });

  it('survives an onError that throws', async () => {
    const page = reader(new ResumableStreams().start('c', () => { throw new Error('x'); }, { onError: () => { throw new Error('y'); } }));
    expect(await page.rest()).toContain('An error occurred.');
  });

  it('takes the result of streamText() of ai, also as a promise', async () => {
    const { streamText } = await import('ai');
    const { MockLanguageModelV3 } = await import('ai/test');
    const usage = { inputTokens: { total: 1 }, outputTokens: { total: 1 } } as any;
    const model = () => new MockLanguageModelV3({
      doStream: async () => ({ stream: simulateReadableStream({ chunks: [
        { type: 'text-start', id: '1' }, { type: 'text-delta', id: '1', delta: 'Hey' }, { type: 'text-end', id: '1' },
        { type: 'finish', finishReason: { unified: 'stop', raw: 'stop' }, usage },
      ] as any[] }) }),
    });
    const streams = new ResumableStreams();
    const page = reader(streams.start('c', async (abortSignal) => streamText({ model: model(), prompt: 'x', abortSignal }), { messageId: 'm1' }));
    const all = await page.rest();
    expect(said(all)).toBe('Hey');
    expect(JSON.parse(chunksOf(all)[0])).toEqual({ type: 'start', messageId: 'm1' });
  });
});

it('gives chunks that a source makes itself the id too', async () => {
  const source = async function* () { yield { type: 'start' }; yield { type: 'finish' }; };
  const page = reader(new ResumableStreams().start('c', source, { messageId: 'm1' }));
  expect(chunksOf(await page.rest())).toEqual(['{"type":"start","messageId":"m1"}', '{"type":"finish"}', '[DONE]']);

  const named = async function* () { yield { type: 'start', messageId: 'own' }; yield { type: 'finish' }; };
  for (const [messageId, id] of [['m1', 'm1'], [undefined, 'own']]) {
    expect(await reader(new ResumableStreams().start('c', named, { messageId })).until('finish')).toContain(`"messageId":"${id}"`);
  }
});

describe('several pages', () => {
  it('each read the whole answer at their own speed', async () => {
    const streams = new ResumableStreams();
    const { source, push } = script();
    const fast = reader(streams.start('c', source));
    const slow = reader(streams.resume('c'));
    push('one ');
    await fast.until('one ');
    push('two', 'END');
    expect(said(await fast.rest())).toBe('one two');
    expect(said(await slow.rest())).toBe('one two');
  });

  it('do not share bytes: one that takes its piece away does not take it from the others', async () => {
    const streams = new ResumableStreams();
    const { source, push } = script();
    const body = streams.start('c', source).body!.getReader();
    push('one ');
    const { value } = await body.read();
    structuredClone(value!.buffer, { transfer: [value!.buffer] });
    push('END');
    expect(said(await reader(streams.resume('c')).rest())).toBe('one ');
  });

  it('a second question in the same chat cancels the first; other chats go on', async () => {
    const streams = new ResumableStreams();
    const [a, b, other] = [script(), script(), script()];
    const first = reader(streams.start('c', a.source));
    streams.start('d', other.source);
    a.push('old');
    await first.until('old');
    const second = reader(streams.start('c', b.source));
    expect(a.seen.signal!.aborted).toBe(true);
    expect(chunksOf(await first.rest()).slice(-2)).toEqual(['{"type":"abort"}', '[DONE]']);
    b.push('new', 'END');
    expect(said(await second.rest())).toBe('new');
    expect(said(await reader(streams.resume('c')).rest())).toBe('new');
    expect(other.seen.signal!.aborted).toBe(false);
  });

  it('the end of a cancelled answer does not end the one that took its place', async () => {
    clock();
    const streams = new ResumableStreams({ keepSeconds: 5 });
    const [a, b] = [script(), script()];
    const old = reader(streams.start('c', a.source));
    a.push('old');
    await old.until('old');
    const page = reader(streams.start('c', b.source));
    b.push('new');
    await page.until('new');
    await settle();
    expect(jest.getTimerCount()).toBe(0);
    jest.advanceTimersByTime(10_000);
    expect(streams.resume('c').status).toBe(200);
  });

  it('more than 100 of them end the oldest, and the answer goes on for the others', async () => {
    const streams = new ResumableStreams();
    const { source, push, seen } = script();
    const pages = [reader(streams.start('c', source))];
    push('one ');
    await pages[0].until('one ');
    const waits = expect(pages[0].rest()).rejects.toThrow(/Too many pages/);
    for (let i = 0; i < 100; i++) await pages[pages.push(reader(streams.resume('c'))) - 1].until('one ');
    await waits;
    push('two', 'END');
    expect(new Set((await Promise.all(pages.slice(1).map((page) => page.rest()))).map(said))).toEqual(new Set(['one two']));
    expect(seen).toMatchObject({ runs: 1, closed: true });
  });
});

describe('stop()', () => {
  it('ends the answer for every page at once, also when the source does not listen', async () => {
    const streams = new ResumableStreams();
    let signal: AbortSignal | undefined;
    let late = (_piece: string) => {};
    const page = reader(streams.start('c', (s) => {
      signal = s;
      return (async function* () { yield 'half '; yield await new Promise<string>((resolve) => { late = resolve; }); })();
    }));
    await page.until('half ');
    expect(streams.stop('c')).toBe(true);
    expect(signal!.aborted).toBe(true);
    const all = await page.rest();
    expect(chunksOf(all).slice(-2)).toEqual(['{"type":"abort"}', '[DONE]']);
    late('too late');
    await settle();
    expect(await reader(streams.resume('c')).rest()).toBe(all);
    expect(streams.stop('c')).toBe(false);
    expect(streams.stop('nobody')).toBe(false);
    expect(logged).not.toHaveBeenCalled();
  });

  it('says that the tasks at work were stopped too', async () => {
    const streams = new ResumableStreams();
    const { source, push } = script();
    const page = reader(streams.start('c', source as any, { showTasks: true, messageId: 'm1' }));
    push({ type: 'task_start', task: 'write', taskId: 0, agent: 'Ann' });
    const [, prefix] = /"id":"(\w{8}-)task-0"/.exec(await page.until('running'))!;
    streams.stop('c');
    expect(chunksOf(await page.rest()).slice(-3)).toEqual([
      JSON.stringify({ type: 'data-task', id: `${prefix}task-0`, data: { task: 'write', agent: 'Ann', status: 'cancelled' } }), '{"type":"abort"}', '[DONE]']);
  });

  it('before the source is there, lets go of it when it comes', async () => {
    const streams = new ResumableStreams();
    const { source, seen } = script();
    let ready = () => {};
    const gate = new Promise<void>((resolve) => { ready = resolve; });
    const page = reader(streams.start('c', async (signal) => { await gate; return source(signal); }));
    streams.stop('c');
    expect(chunksOf(await page.rest())).toEqual(['{"type":"abort"}', '[DONE]']);
    ready();
    await settle();
    expect(seen.signal!.aborted).toBe(true);
  });
});

describe('an answer without a reader', () => {
  it('goes on for abandonedSeconds and is then cancelled', async () => {
    clock();
    const streams = new ResumableStreams({ abandonedSeconds: 30 });
    const { source, push, seen } = script();
    const page = reader(streams.start('c', source));
    push('one ');
    await page.until('one ');
    jest.advanceTimersByTime(100_000);
    expect(seen.signal!.aborted).toBe(false);
    await page.leave();
    jest.advanceTimersByTime(29_999);
    const back = reader(streams.resume('c'));
    await back.until('one ');
    jest.advanceTimersByTime(100_000);
    expect(seen.signal!.aborted).toBe(false);
    await back.leave();
    jest.advanceTimersByTime(30_000);
    expect(seen.signal!.aborted).toBe(true);
  });

  it('is cancelled too when its response was never read', async () => {
    clock();
    const { source, seen } = script();
    new ResumableStreams({ abandonedSeconds: 30 }).start('c', source);
    jest.advanceTimersByTime(29_999);
    expect(seen.signal!.aborted).toBe(false);
    jest.advanceTimersByTime(1);
    expect(seen.signal!.aborted).toBe(true);
  });

  it('stops when the page leaves with abandonedSeconds: 0, but waits for the page to come', async () => {
    clock();
    const { source, push, seen } = script();
    const page = reader(new ResumableStreams({ abandonedSeconds: 0 }).start('c', source));
    jest.advanceTimersByTime(5_000);
    push('one ');
    await page.until('one ');
    jest.advanceTimersByTime(100_000);
    expect(seen.signal!.aborted).toBe(false);
    await page.leave();
    jest.advanceTimersByTime(1);
    expect(seen.signal!.aborted).toBe(true);
  });

  it('goes on to its end with abandonedSeconds: Infinity', async () => {
    clock();
    const streams = new ResumableStreams({ abandonedSeconds: Infinity });
    const { source, push, seen } = script();
    await reader(streams.start('c', source)).leave();
    jest.advanceTimersByTime(1e9);
    push('done', 'END');
    await settle();
    expect(seen.signal!.aborted).toBe(false);
    expect(said(await reader(streams.resume('c')).rest())).toBe('done');
  });
});

describe('memory', () => {
  it('a page that comes back and stops reading holds a small part of a long answer', async () => {
    const streams = new ResumableStreams();
    const { source, push } = script();
    const page = reader(streams.start('c', source));
    push(...Array.from({ length: 2_000 }, () => 'x'.repeat(1_000)), 'END');
    const all = await page.rest();
    const body = streams.resume('c').body!.getReader();
    const { value } = await body.read();
    expect(value!.byteLength).toBeLessThan(all.length / 4);
    let length = value!.byteLength;
    for (let piece = await body.read(); !piece.done; piece = await body.read()) length += piece.value.byteLength;
    expect(length).toBe(all.length);
  });

  const kept = (streams: ResumableStreams) => (streams as unknown as { total: number }).total;

  it('an answer past maxBytes is no longer kept, but the page that reads it gets all of it', async () => {
    const streams = new ResumableStreams({ maxBytes: 2_000 });
    const { source, push } = script();
    const page = reader(streams.start('c', source));
    push('a'.repeat(900));
    await page.until('aaa');
    expect(streams.resume('c').status).toBe(200);
    // One piece may be larger than what is kept.
    push('b'.repeat(5_000), 'c');
    await page.until('"c"');
    expect(streams.resume('c').status).toBe(204);
    expect(kept(streams)).toBe(0);
    push('END');
    expect(said(await page.rest())).toBe(`${'a'.repeat(900)}${'b'.repeat(5_000)}c`);
    expect(streams.resume('c').status).toBe(204);
  });

  it('a page that is too slow is cut off with an error, and the others read on', async () => {
    const streams = new ResumableStreams({ maxBytes: 2_000 });
    const { source, push } = script();
    const fast = reader(streams.start('c', source));
    const slow = reader(streams.resume('c'));
    push('first');
    await slow.until('first');
    for (let i = 0; i < 20; i++) {
      push(`<${i}>${'x'.repeat(100_000)}`);
      await fast.until(`<${i}>`);
    }
    // An end without a word would look like a whole answer.
    await expect(slow.rest()).rejects.toThrow(/too slow/);
    push('END');
    expect(said(await fast.rest())).toContain('<19>');
  });

  it('many chats: the oldest finished answers go first, then what is kept of running ones', async () => {
    const streams = new ResumableStreams({ maxTotalBytes: 3_800 });
    const answer = async (id: string, end: boolean) => {
      const { source, push, seen } = script();
      const page = reader(streams.start(id, source));
      push('x'.repeat(800), ...(end ? ['END'] : []));
      await (end ? page.rest() : page.until('xxx'));
      return { page, push, seen };
    };
    const running = await answer('running', false);
    await answer('old', true);
    await answer('newer', true);
    await answer('newest', true);
    expect(['running', 'old', 'newer', 'newest'].map((id) => streams.resume(id).status)).toEqual([200, 204, 200, 200]);
    for (const id of ['r2', 'r3', 'r4']) await answer(id, false);
    expect(kept(streams)).toBeLessThanOrEqual(3_800);
    expect(['running', 'newer', 'newest', 'r4'].map((id) => streams.resume(id).status)).toEqual([204, 204, 204, 200]);
    running.push('still here', 'END');
    expect(said(await running.page.rest())).toContain('still here');
  });

  it('nothing is left of finished chats', async () => {
    clock();
    const streams = new ResumableStreams({ keepSeconds: 1 });
    for (let i = 0; i < 200; i++) {
      const { source, push } = script();
      push(...Array.from({ length: 300 }, (_, n) => `${n} `), 'END');
      await reader(streams.start(`chat-${i}`, source)).rest();
    }
    expect(said(await reader(streams.resume('chat-199')).rest())).toMatch(/^0 1 2 .* 299 $/);
    jest.advanceTimersByTime(1_000);
    expect(kept(streams)).toBe(0);
    expect((streams as unknown as { answers: Map<string, unknown> }).answers.size).toBe(0);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('refuses limits that are no numbers', () => {
    for (const options of [{ keepSeconds: -1 }, { maxBytes: NaN }, { abandonedSeconds: '5' as any }]) {
      expect(() => new ResumableStreams(options)).toThrow(RangeError);
    }
  });
});

describe('useChat with an agent over HTTP', () => {
  let model: ModelServer;
  let site: http.Server;
  let url: string;
  let streams: ResumableStreams;
  let calls: number;
  let finishTool: () => void;
  beforeEach(async () => {
    calls = 0;
    streams = new ResumableStreams();
    const toolEnds = new Promise<void>((resolve) => { finishTool = resolve; });
    model = await startModelServer(({ messages }) => (messages.some((message: any) => message.role === 'tool')
      ? { text: 'Clear in Paris.' } : { text: 'Let me look.', tools: [{ name: 'look', args: {} }] }));
    const agent = () => new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: model.url, verbose: false,
      tools: [{ type: 'function', function: { name: 'look', description: 'l', parameters: { type: 'object', properties: {} } } }],
      toolFunctions: { look: async () => { calls++; await toolEnds; return 'clear'; } },
    });
    site = http.createServer((req, res) => {
      const [, , , id, action] = req.url!.split('/');
      if (action === 'stream') return void sendResponse(streams.resume(id), res);
      let raw = '';
      req.on('data', (part) => { raw += part; }).on('end', () => {
        const body = JSON.parse(raw);
        void sendResponse(streams.start(body.id, (signal) => agent().streamEvents('Weather?', { signal })), res);
      });
    });
    await new Promise<void>((resolve) => site.listen(0, '127.0.0.1', resolve));
    url = `http://127.0.0.1:${(site.address() as AddressInfo).port}/api/chat`;
  });
  afterEach(async () => {
    site.closeAllConnections();
    await Promise.all([new Promise((resolve) => site.close(resolve)), model.close()]);
  });

  /** `useChat` without React: the class behind it. */
  class Page extends AbstractChat<UIMessage> {
    constructor(messages: UIMessage[] = []) {
      const state: ChatState<UIMessage> = {
        status: 'ready', error: undefined, messages,
        pushMessage: (message) => { state.messages = [...state.messages, message]; },
        popMessage: () => { state.messages = state.messages.slice(0, -1); },
        replaceMessage: (index, message) => { state.messages = state.messages.map((old, i) => (i === index ? message : old)); },
        snapshot: (value) => structuredClone(value),
      };
      super({ id: 'c', state, transport: new DefaultChatTransport({ api: url }) });
    }
    shows = () => this.messages.map(({ role, parts }) => [role, ...parts.filter((part) => part.type !== 'step-start')
      .map((part: any) => (part.type === 'text' ? part.text : `${part.type}:${part.state}`))]);
    async until(test: () => boolean) { while (!test()) await new Promise((resolve) => setImmediate(resolve)); }
  }

  it('shows the whole answer after a reload in the middle, and the tool runs once', async () => {
    const before = new Page();
    const asked = before.sendMessage({ text: 'Weather?' });
    await before.until(() => calls === 1 && JSON.stringify(before.shows()).includes('tool-look'));
    const stored = structuredClone(before.messages);
    await before.stop();
    await asked;

    // A page that stored only the question, and one that stored the half answer too.
    const pages = [new Page(stored.slice(0, 1)), new Page(stored)];
    const resumed = pages.map((page) => page.resumeStream());
    for (const page of pages) await page.until(() => JSON.stringify(page.shows()).includes('tool-look:input-available'));
    finishTool();
    await Promise.all(resumed);
    for (const page of pages) {
      expect(page.shows()).toEqual([['user', 'Weather?'], ['assistant', 'Let me look.', 'tool-look:output-available', 'Clear in Paris.']]);
      expect(page.status).toBe('ready');
    }
    expect(calls).toBe(1);
    expect(model.requests).toHaveLength(2);

    // A page that has the whole answer already does not show it twice.
    await pages[1].resumeStream();
    expect(pages[1].messages).toHaveLength(2);
  });

  it('a stop button stops the model', async () => {
    model.setScript(() => ({ hang: true }));
    const page = new Page();
    const asked = page.sendMessage({ text: 'Weather?' });
    await model.waitForRequests(1);
    expect(streams.stop('c')).toBe(true);
    await model.waitForAborts(1);
    await asked;
    expect([page.status, page.error]).toEqual(['ready', undefined]);
  });
});
