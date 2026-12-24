/**
 * The model object and the knowledge object a caller passes are the ones used.
 *
 * Every connection attempt is counted at the socket, so "the script answered"
 * and "nothing was sent anywhere" are both checked for real.
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

jest.unmock('openai');

import http from 'node:http';
import net, { type AddressInfo } from 'node:net';
import { Agent } from '../../../src/agent/simple';
import { ApprovalManager } from '../../../src/ai/tool-approval';
import { BaseLLM } from '../../../src/llm';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { KnowledgeBase } from '../../../src/knowledge/rag';
import { ScriptedModel } from '../../../src/model-harness/scripted';

const quiet = { verbose: false } as const;
let connections: jest.SpyInstance;

beforeEach(() => { connections = jest.spyOn(net.Socket.prototype, 'connect'); });
afterEach(() => { connections.mockRestore(); });

function lookup({ id }: { id: string }): string { return `order ${id}`; }

describe('a model object passed to Agent', () => {
  it.each([
    ['plain', false, {}],
    ['streaming', true, {}],
    ['with tools', false, { tools: [lookup] }],
    ['streaming with tools', true, { tools: [lookup] }],
    ['with approval', false, { tools: [lookup], approval: new ApprovalManager() }],
    ['streaming with approval', true, { tools: [lookup], approval: new ApprovalManager() }],
  ])('answers from the script and opens no connection: %s', async (_name, stream, extra) => {
    const model = new ScriptedModel(['Refunded order A1.']);
    const agent = new Agent({ instructions: 'Support bot.', llm: model, stream, ...extra, ...quiet });

    expect(await agent.chat('refund order A1')).toBe('Refunded order A1.');
    expect(model.requestCount).toBe(1);
    expect(model.requests[0].prompt).toBe('refund order A1');
    expect(model.requests[0].systemPrompt).toContain('Support bot.');
    expect(connections).not.toHaveBeenCalled();
    expect(agent.getModel()).toBe('scripted/test-model');
    expect(agent.getBackendSource()).toBe('custom');
  });

  it('streams tokens from the script', async () => {
    const agent = new Agent({ instructions: 'x', llm: new ScriptedModel(['Hello']), ...quiet });
    const tokens: string[] = [];
    for await (const token of agent.stream('hi')) tokens.push(token);
    expect(tokens.join('')).toBe('Hello');
  });

  it('is accepted as `model`, which wins over `llm`', async () => {
    const model = new ScriptedModel(['from model']);
    const other = new ScriptedModel(['from llm']);
    expect(await new Agent({ instructions: 'x', model, llm: other, ...quiet }).chat('hi')).toBe('from model');
    expect(other.requestCount).toBe(0);
    const named = new Agent({ instructions: 'x', model: 'gpt-4o', llm: other, ...quiet });
    expect(named.getModel()).toBe('gpt-4o');
    expect(named.getBackendSource()).toBe('legacy');
  });

  it('gives its settings with `model`, which win over those in `llm`', () => {
    const settings = (config: object) => {
      const agent = new Agent({ instructions: 'x', ...config, ...quiet } as any) as any;
      return [agent.getModel(), agent.defaultTemperature, agent.defaultMaxTokens, agent._apiKey, agent._baseURL];
    };
    const model = { model: 'gpt-4o', temperature: 0, maxTokens: 7, apiKey: 'a', baseURL: 'http://127.0.0.1:1/a' };
    const llm = { model: 'gpt-4o-mini', temperature: 1, maxTokens: 9, apiKey: 'b', baseURL: 'http://127.0.0.1:1/b' };
    expect(settings({ model, llm })).toEqual(['gpt-4o', 0, 7, 'a', 'http://127.0.0.1:1/a']);
    expect(settings({ model: 'gpt-4o', llm })).toEqual(['gpt-4o', 1, 9, 'b', 'http://127.0.0.1:1/b']);
    expect(settings({ model, llm: 'gpt-4o-mini' })).toEqual(['gpt-4o', 0, 7, 'a', 'http://127.0.0.1:1/a']);
  });

  it('is kept when a team offers its default model', async () => {
    const agent = new Agent({ instructions: 'x', llm: new ScriptedModel(['mine']), ...quiet });
    expect(agent.applyDefaultModel('gpt-4o')).toBe(false);
    expect(await agent.chat('hi')).toBe('mine');
  });

  it('also serves the plan, the guardrail and the reflection of that agent', async () => {
    const model = new ScriptedModel([
      '1. Look up the order',
      'Refunded.',
      JSON.stringify({ score: 1, passed: true, reasoning: 'ok' }),
    ]);
    const agent = new Agent({
      instructions: 'x', llm: model, stream: false, planning: true, guardrails: 'must be polite', ...quiet,
    });
    expect(await agent.chat('refund A1')).toBe('Refunded.');
    expect(model.requestCount).toBe(3);
    expect(connections).not.toHaveBeenCalled();
  });

  it('still takes settings without a model name', () => {
    expect(() => new Agent({ instructions: 'x', llm: { temperature: 0.2 } as any, ...quiet })).not.toThrow();
    expect(new Agent({ instructions: 'x', llm: { model: 'gpt-4o', maxTokens: 5 }, ...quiet }).getModel()).toBe('gpt-4o');
  });

  it.each<[string, unknown]>([
    ['a misspelt setting', { modelName: 'gpt-4o' }],
    ['a model object without the needed methods', { modelId: 'x', doGenerate: () => undefined }],
    ['a low-level LLM client', new BaseLLM({ model: 'gpt-4o' })],
    ['a function', () => 'hi'],
    ['an object where the model name belongs', { model: { name: 'gpt-4o' } }],
  ])('refuses %s and names what it accepts', (_name, llm) => {
    for (const option of ['llm', 'model']) {
      const build = () => new Agent({ instructions: 'x', [option]: llm, ...quiet } as any);
      expect(build).toThrow(TypeError);
      expect(build).toThrow(new RegExp(`Agent ${option}:.*model name.*LLMConfig.*generateText\\(\\).*ScriptedModel`));
    }
  });
});

describe('a knowledge object passed to Agent', () => {
  const ask = async (knowledge: any, question: string): Promise<string> => {
    const model = new ScriptedModel(['ok']);
    await new Agent({ instructions: 'x', knowledge, llm: model, ...quiet }).chat(question);
    return model.requests[0].systemPrompt ?? '';
  };

  it('puts the matching text of the documented quick start in the real request', async () => {
    const bodies: any[] = [];
    const server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (part) => { raw += part; });
      req.on('end', () => {
        bodies.push(JSON.parse(raw));
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: '30 days' } }] }));
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    try {
      const kb = new Knowledge();
      await kb.store('Returns are accepted within 30 days.', { userId: 'u1' });
      await kb.store('The office is closed on Sunday.', { userId: 'u1' });
      const agent = new Agent({
        instructions: 'Answer support questions using the knowledge base.',
        knowledge: kb, model: 'gpt-4o-mini', stream: false, apiKey: 'test',
        baseURL: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`, ...quiet,
      });
      expect(agent.getKnowledge<Knowledge>()).toBe(kb);

      expect(await agent.chat('What is the return policy?')).toBe('30 days');
      const system = bodies[0].messages[0].content;
      expect(system).toContain('Returns are accepted within 30 days.');
      expect(system).not.toContain('Sunday');
    } finally {
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it('sees text added after the agent was built', async () => {
    const kb = new Knowledge();
    const model = new ScriptedModel(['ok']);
    const agent = new Agent({ instructions: 'x', knowledge: kb, llm: model, ...quiet });
    await kb.store('The door code is blue.');
    await agent.chat('door code');
    expect(model.requests[0].systemPrompt).toContain('The door code is blue.');
  });

  it('accepts any object with search(), whatever form its hits take', async () => {
    const queries: string[] = [];
    const store = {
      search(query: string) {
        queries.push(query);
        return ['plain', { text: 'as text' }, { memory: 'as memory' }, { content: 'as content' }, null, {}];
      },
    };
    const system = await ask(store, 'anything');
    expect(queries).toEqual(['anything']);
    expect(system).toContain('[1] plain\n\n[2] as text\n\n[3] as memory\n\n[4] as content');
    expect(await ask({ search: async () => ({ results: [] }) }, 'q')).not.toContain('Relevant knowledge');
  });

  it('keeps the shapes that worked before', async () => {
    const kb = new KnowledgeBase();
    await kb.add({ id: 'a', content: 'The sky is green.' });
    expect(await ask(kb, 'sky is')).toContain('[1] The sky is green.');
    for (const shape of [true, false, undefined, {}, { maxResults: 2 }, { similarityThreshold: 0.5 }, { vectorStore: {} }]) {
      expect(await ask(shape, 'q')).not.toContain('Relevant knowledge');
    }
  });

  it.each<[string, unknown]>([
    ['an unknown object', { documents: ['a'] }],
    ['a list with something other than paths', [{ id: 'a', content: 'b' }]],
    ['a number', 3],
  ])('refuses %s and names what it accepts', (_name, knowledge) => {
    const build = () => new Agent({ instructions: 'x', knowledge, ...quiet } as any);
    expect(build).toThrow(TypeError);
    expect(build).toThrow(/Agent knowledge:.*path.*KnowledgeBaseConfig.*search\(\).*Knowledge/);
  });
});
