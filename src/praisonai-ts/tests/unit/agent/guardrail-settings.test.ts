/**
 * Agent guardrails over a real HTTP model server: a rejected answer goes back to
 * the model with the reason (3 times by default, as in Python), streaming or
 * not; a written rule is judged with the agent's own key, address and model; and
 * Python's config object is accepted.
 */
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';

let server: ModelServer | undefined;
afterEach(async () => { await server?.close(); server = undefined; });

const isJudge = (r: RecordedRequest) => JSON.stringify(r.messages).includes('Evaluate the following content');
const verdict = (ok: boolean, reasoning = 'because') => ({ text: JSON.stringify({ score: ok ? 1 : 0, passed: ok, reasoning }) });

/** The model answers "draft" until it has been told the reason, then "final". */
async function correctable(reason: string) {
  server = await startModelServer((r) => ({ text: JSON.stringify(r.messages).includes(reason) ? 'final answer' : 'draft answer' }));
  return { baseURL: server.url, apiKey: 'agent-key', llm: 'gpt-4o-mini', instructions: 'x', verbose: false };
}
const mustBeFinal = (text: string): [boolean, string] => (text.startsWith('final') ? [true, text] : [false, 'say it is final']);

describe('a rejected answer goes back with the reason', () => {
  it('also from the same function in an object with a name', async () => {
    const guardrails = { name: 'final', check: mustBeFinal } as any;
    expect(await new Agent({ ...await correctable('say it is final'), guardrails }).start('hi')).toBe('final answer');
  });

  it.each([[undefined], [false]])('without any retry option (stream: %s)', async (stream) => {
    const agent = new Agent({ ...await correctable('say it is final'), guardrails: mustBeFinal, ...(stream === undefined ? {} : { stream }) });
    expect(await agent.start('hi')).toBe('final answer');
    expect(server!.requests).toHaveLength(2);
    const sent = server!.requests[1].messages;
    expect(sent.map((m: any) => m.role).slice(-2)).toEqual(['assistant', 'user']);
    expect(sent[sent.length - 2].content).toBe('draft answer');
    expect(server!.requests[1].stream).toBe(stream !== false);
  });

  it('stream() yields the accepted answer only', async () => {
    const agent = new Agent({ ...await correctable('say it is final'), guardrails: mustBeFinal });
    let text = '';
    for await (const token of agent.stream('hi')) text += token;
    expect(text).toBe('final answer');
  });

  it('gives up after 3 retries, or after the number set', async () => {
    const never = () => false;
    const base = await correctable('nothing can help');
    await expect(new Agent({ ...base, guardrails: never }).start('hi')).rejects.toThrow(/blocked the response/);
    expect(server!.requests).toHaveLength(4);
    await expect(new Agent({ ...base, guardrails: never, maxGuardrailRetries: 0 }).start('hi')).rejects.toThrow(/blocked the response/);
    expect(server!.requests).toHaveLength(5);
  });
});

describe('a written rule', () => {
  it('is judged with the key, address and model of the agent, and its reason reaches the model', async () => {
    server = await startModelServer((r) => {
      if (isJudge(r)) return verdict(JSON.stringify(r.messages).includes('final'), 'it is only a draft');
      return { text: JSON.stringify(r.messages).includes('it is only a draft') ? 'final answer' : 'draft answer' };
    });
    const agent = new Agent({ baseURL: server.url, apiKey: 'agent-key', llm: 'my-model', instructions: 'x', verbose: false, guardrails: 'The text is ready to publish' });
    expect(await agent.start('hi')).toBe('final answer');
    expect(server.requests).toHaveLength(4);
    expect(new Set(server.requests.map((r) => r.headers.authorization))).toEqual(new Set(['Bearer agent-key']));
    expect(new Set(server.requests.map((r) => r.body.model))).toEqual(new Set(['my-model']));
  });

  it('rejects when the judge gives no verdict, as in Python', async () => {
    server = await startModelServer((r) => ({ text: isJudge(r) ? 'hmm' : 'an answer' }));
    const agent = new Agent({ baseURL: server.url, apiKey: 'k', llm: 'my-model', instructions: 'x', verbose: false, guardrails: 'Be polite', maxGuardrailRetries: 0 });
    await expect(agent.start('hi')).rejects.toThrow(/blocked the response/);
  });
});

describe('the config object', () => {
  const requestsFor = async (guardrails: any) => {
    const agent = new Agent({ ...await correctable('nothing can help'), guardrails });
    const answer = await agent.start('hi').catch((e: Error) => e);
    const count = server!.requests.length;
    await server!.close();
    return { answer, count };
  };
  const no = () => false;

  it('sets the retries', async () => {
    expect((await requestsFor({ validator: no, maxRetries: 1 })).count).toBe(2);
    expect((await requestsFor({ validators: [() => true, no], maxRetries: 0 })).count).toBe(1);
    expect((await requestsFor({ validator: no })).count).toBe(4);
    expect((await requestsFor(['strict', { validator: no }])).count).toBe(6);
  });

  it('raises at once, or keeps the answer', async () => {
    const raised = await requestsFor({ validator: no, onFail: 'raise' });
    expect(raised.answer).toBeInstanceOf(Error);
    expect(raised.count).toBe(1);
    expect(await requestsFor({ validator: no, onFail: 'skip' })).toEqual({ answer: 'draft answer', count: 1 });
  });

  it('takes a written rule', async () => {
    server = await startModelServer((r) => (isJudge(r) ? verdict(false, 'rude') : { text: 'an answer' }));
    const agent = new Agent({ baseURL: server.url, apiKey: 'k', llm: 'm', instructions: 'x', verbose: false, guardrails: { llmValidator: 'Be polite', maxRetries: 0 } });
    await expect(agent.start('hi')).rejects.toThrow(/rude/);
  });

  it('that checks nothing, or asks for the unknown, is an error', () => {
    expect(() => new Agent({ instructions: 'x', guardrails: { maxRetries: 2 } })).toThrow(/needs something to check/);
    expect(() => new Agent({ instructions: 'x', guardrails: { validator: no, onFail: 'explode' } })).toThrow(/explode/);
    expect(() => new Agent({ instructions: 'x', guardrails: { validator: no, maxRetries: -1 } })).toThrow(/maxRetries/);
  });
});
