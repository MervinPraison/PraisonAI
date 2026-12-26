/** Routes whose agent is not an `Agent`: any object with `chat()`, or a `Router`. */
import { startModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { Router } from '../../../src/agent/router';
import { createRouteHandler } from '../../../src/ai/nextjs';

describe('a route whose agent only has chat()', () => {
  const messages = [
    { role: 'user', content: 'I am Ada' }, { role: 'assistant', content: 'Hi Ada' }, { role: 'user', content: 'Who am I?' },
  ];
  const post = async (handler: (request: Request) => Promise<Response>, body: object = { messages }) =>
    (await handler(new Request('http://localhost', { method: 'POST', body: JSON.stringify(body) }))).json();
  /** Remembers what it was told, as many chat objects do. */
  class Memo {
    #heard: string[] = [];
    async chat(prompt: string) { this.#heard.push(prompt); return { text: this.#heard.join(' // ') }; }
  }
  let warn: jest.SpyInstance;
  beforeEach(() => { warn = jest.spyOn(console, 'warn').mockImplementation(() => {}); });
  afterEach(() => jest.restoreAllMocks());

  it('gets the earlier messages', async () => {
    const { text } = await post(createRouteHandler({ agent: new Memo() })) as any;
    expect(text).toMatch(/user: I am Ada\nassistant: Hi Ada\n[\s\S]*Who am I\?$/);
  });

  it('can be made for each request, so visitors share nothing', async () => {
    const own = createRouteHandler({ agent: () => new Memo() });
    expect(await post(own, { message: 'one' })).toMatchObject({ text: 'one' });
    expect(await post(own, { message: 'two' })).toMatchObject({ text: 'two' });
    expect(warn).not.toHaveBeenCalled();
    const shared = createRouteHandler({ agent: new Memo() });
    await post(shared, { message: 'one' });
    await post(shared, { message: 'two' });
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toContain('agent: () =>');
  });

  it('says that visitors share a memory store', async () => {
    const server = await startModelServer(() => ({ text: 'ok' }));
    try {
      const agent = (memory: any) =>
        new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false, memory });
      const own = createRouteHandler({ agent: agent(true) });
      await post(own);
      expect(warn).not.toHaveBeenCalled();
      const shared = createRouteHandler({ agent: agent({ search: async () => [], add: async () => {} }) });
      await post(shared);
      await post(shared);
      expect(warn).toHaveBeenCalledTimes(1);
      expect(warn.mock.calls[0][0]).toContain('all visitors share');
    } finally {
      await server.close();
    }
  });

  it('is copied with its agents when it is a Router', async () => {
    const server = await startModelServer(() => ({ text: 'ok' }));
    try {
      const expert = (instructions: string) =>
        new Agent({ instructions, llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false, markdown: false });
      const math = expert('MATH');
      const POST = createRouteHandler({
        agent: new Router({ code: { agent: expert('CODE'), keywords: ['ada'] }, math: { agent: math, keywords: ['who'] } }),
      });
      await post(POST);
      await post(POST, { message: 'who?' });
      // Chosen by the new message alone; the conversation reaches the chosen agent.
      expect(server.requests[0].messages.map(message => message.content)).toEqual(['MATH', 'I am Ada', 'Hi Ada', 'Who am I?']);
      expect(server.requests[1].messages.map(message => message.content)).toEqual(['MATH', 'who?']);
      expect(math.getHistory()).toEqual([]);
      expect(warn).not.toHaveBeenCalled();
    } finally {
      await server.close();
    }
  });
});
