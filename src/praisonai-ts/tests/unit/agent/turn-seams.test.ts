/** Features of one agent turn used together, over a real local server. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent, type AgentEvent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { tool } from '../../../src/tools';

const mustSayGood = (text: string) => ({ status: text.includes('good') ? 'passed' : 'failed', message: 'say good' }) as any;
const guarded = { guardrails: mustSayGood, maxGuardrailRetries: 1 };
const critique = (satisfactory: string) => ({ text: JSON.stringify({ reflection: 'add detail', satisfactory }) });
const all = async <T>(items: AsyncIterable<T>) => {
  const list: T[] = [];
  for await (const item of items) list.push(item);
  return list;
};

describe.each([['OpenAI', 'gpt-4o-mini'], ['Claude', 'anthropic/claude-sonnet-4-5']])('one turn on %s', (_, llm) => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(); });
  afterEach(() => server.close());

  let looked = 0;
  const lookUp = { text: 'Let me check. ', tools: [{ name: 'lookUp', args: {} }] };
  const agent = (script: ModelScript, extra: Partial<SimpleAgentConfig>) => {
    server.setScript(script);
    looked = 0;
    return new Agent({
      instructions: 'x', llm, apiKey: 'dummy', baseURL: server.url, verbose: false,
      tools: [function lookUp() { looked++; return 'found'; }], ...extra,
    });
  };
  const retries = (events: AgentEvent[]) => events.filter((event) => event.type === 'retry');

  it('an improved answer that a guardrail rejects is withdrawn too', async () => {
    const script = [lookUp, { text: 'draft' }, critique('no'), { text: 'better' }, critique('yes'), { text: 'good' }, critique('yes')];
    const events = await all(agent(script, { ...guarded, reflection: true }).streamEvents('go'));
    expect(retries(events)).toEqual([
      { type: 'retry', reason: 'add detail', text: 'Let me check. ' },
      { type: 'retry', reason: expect.stringContaining('say good'), text: 'Let me check. ' },
    ]);
  });

  it('correcting an answer does not force the tool to run again', async () => {
    const chat = agent([lookUp, { text: 'bad' }, { text: 'good' }], { ...guarded, stream: false });
    expect(await chat.chat('go', undefined, undefined, { toolChoice: 'required' })).toBe('good');
    const choices = server.requests.map(({ body }) => body.tool_choice?.type ?? body.tool_choice ?? 'auto');
    expect(choices).toEqual([llm.startsWith('anthropic') ? 'any' : 'required', 'auto', 'auto']);
    expect(looked).toBe(1);
  });

  describe('with a schema and tools', () => {
    const outputSchema = { type: 'object', properties: { n: { type: 'number' } }, required: ['n'], additionalProperties: false };

    it('stream() gives the structured answer, not the draft before it', async () => {
      const script = [lookUp, { text: 'It is one' }, { text: '{"n":1}' }];
      expect(await all(agent(script, { outputSchema }).stream('go'))).toEqual(['{"n":1}']);
      expect(await all(agent(script, {}).stream('go', { outputJson: outputSchema }))).toEqual(['{"n":1}']);
    });

    it('streamEvents() marks a draft that may be withdrawn', async () => {
      const script = [lookUp, { text: 'one' }, { text: '{"n":"one"}' }, { text: 'again' }, { text: '{"n":1}' }];
      const events = await all(agent(script, { outputSchema, maxGuardrailRetries: 1 }).streamEvents('go'));
      expect(events.filter((event) => event.type === 'text').every((event) => (event as any).provisional)).toBe(true);
      expect(retries(events)).toMatchObject([{ text: 'Let me check. ' }]);
      expect(events.at(-1)).toEqual({ type: 'finish', text: '{"n":1}' });
      expect(looked).toBe(1);
    });
  });
});

it('getBackend() gives a provider whose own methods still work', async () => {
  class Mine {
    readonly providerId = 'mine';
    readonly modelId = 'm';
    #region = 'eu';
    region() { return this.#region; }
    async generateText() { return { text: 'hi', finishReason: 'stop' }; }
    async streamText() { throw new Error('not used'); }
  }
  const backend: any = await new Agent({ llm: new Mine() as any, verbose: false }).getBackend();
  expect(backend.region()).toBe('eu');
  expect(backend.constructor).toBe(Mine);
});

it('a tool can read the id of its call', async () => {
  const server = await startModelServer([{ tools: [{ name: 'id', id: 'call_7' }] }, { text: 'done' }]);
  const seen: unknown[] = [];
  const id = tool({ name: 'id', parameters: { type: 'object', properties: {} }, execute: (_args, context) => { seen.push(context?.toolCallId); } });
  await new Agent({ llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, tools: [id] }).chat('go');
  await server.close();
  expect(seen).toEqual(['call_7']);
});
