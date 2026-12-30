/** The answer of a managed backend passes the same checks as one made here. */
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';
import { resetParityNotices } from '../../../src/utils/parity-notice';

const seen: any[] = [];
const agentOn = (answer: string, config: object = {}) =>
  new Agent({ instructions: 'x', verbose: false, stream: false, backend: { execute: async (prompt: string, options: any) => { seen.push({ prompt, ...options }); return answer; } }, ...config } as any);
beforeEach(() => { seen.length = 0; });
afterEach(() => jest.restoreAllMocks());

it('checks the answer with the guardrails of the agent, once', async () => {
  let calls = 0;
  const agent = agentOn('BAD', { guardrails: [() => { calls++; return { status: 'failed', message: 'no swearing' }; }] });
  await expect(agent.chat('q')).rejects.toThrow('no swearing');
  expect([calls, seen.length]).toEqual([1, 1]);
  expect(agent.getHistory()).toEqual([]);
});

it('gives the text that a guardrail made of it', async () => {
  const agent = agentOn('call 555-1234', { guardrails: [(text: string) => ({ status: 'passed', modifiedContent: text.replace(/[\d-]+/, '***') })] });
  await expect(agent.chat('q')).resolves.toBe('call ***');
});

it('sends the schema of the agent, and holds the answer to it', async () => {
  const outputSchema = z.object({ a: z.number() });
  await expect(agentOn('BAD', { outputSchema }).chat('q')).rejects.toMatchObject({ code: 'INVALID_OUTPUT' });
  expect(seen[0].outputJson).toMatchObject({ properties: { a: { type: 'number' } } });
  await expect(agentOn('{"a":1}', { outputSchema }).chat('q')).resolves.toBe('{"a":1}');
  // That of the call wins.
  await expect(agentOn('{"b":"x"}', { outputSchema }).chat('q', { outputPydantic: z.object({ b: z.string() }) })).resolves.toBe('{"b":"x"}');
  expect(seen[2].outputJson).toBeUndefined();
});

it('has given a listener the text before it is refused', async () => {
  const tokens: string[] = [];
  const backend = { execute: async () => '', stream: async function* () { yield 'BA'; yield 'D'; } };
  const agent = agentOn('', { stream: true, backend, guardrails: [() => ({ status: 'failed', message: 'no' })] });
  await expect(agent.start('q', undefined, (token) => tokens.push(token))).rejects.toThrow('no');
  expect(tokens.join('')).toBe('BAD');
});

it('runs each hook once', async () => {
  const ran: string[] = [];
  const hooks = { beforeAgent: () => { ran.push('before'); }, afterAgent: () => { ran.push('after'); } };
  await agentOn('fine', { hooks }).chat('q');
  expect(ran).toEqual(['before', 'after']);
});

it('sends a temperature only when somebody set one', async () => {
  await agentOn('fine').chat('q');
  await agentOn('fine', { llm: { model: 'gpt-4o-mini', temperature: 0.3 } }).chat('q');
  await agentOn('fine').chat('q', { temperature: 0.1 });
  expect(seen.map(({ temperature }) => temperature)).toEqual([undefined, 0.3, 0.1]);
});

it('names what a backend cannot carry out', () => {
  const silent = process.env.PRAISONAI_PARITY_SILENT;
  delete process.env.PRAISONAI_PARITY_SILENT;
  const warnings = ([] as string[]);
  for (const level of ['warn', 'warnAlways'] as const) jest.spyOn(Logger, level).mockImplementation(async (...[text]: any[]) => { warnings.push(text); });
  jest.spyOn(console, 'warn').mockImplementation((text: string) => { warnings.push(String(text)); });
  try {
    resetParityNotices();
    agentOn('x', { reflection: true, maxBudget: 1, llm: { model: 'gpt-4o-mini', maxTokens: 10, fallbackModels: ['gpt-4o'] } });
    for (const name of ['reflection', 'maxBudget', 'maxTokens', 'fallbackModels']) {
      expect(warnings.filter((text) => text.includes(name) && text.includes('The `backend` runs the whole turn.'))).toHaveLength(1);
    }
    resetParityNotices();
    warnings.length = 0;
    agentOn('x');
    expect(warnings).toEqual([]);
  } finally {
    resetParityNotices();
    if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
  }
});
