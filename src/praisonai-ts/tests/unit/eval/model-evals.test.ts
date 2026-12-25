/** Evaluations of real agent runs, with a model as the judge. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent';
import { accuracyEval, EvalSuite, parseJudgeResponse, reliabilityEval } from '../../../src/eval';

let server: ModelServer;
const saved = { ...process.env };
beforeAll(async () => {
  server = await startModelServer();
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'dummy';
});
afterAll(async () => { process.env = saved; await server.close(); });

const question = { input: 'What is 2+2?', expectedOutput: '4', actualOutput: '2+2 equals 4' };

it('accuracyEval with a model goes by the meaning, not by the words', async () => {
  server.setScript([{ text: 'SCORE: 9\nREASONING: Same meaning.' }, { text: 'SCORE: 6\nREASONING: Vague.' }]);
  expect((await accuracyEval(question)).passed).toBe(false);
  expect(server.requests).toHaveLength(0);
  expect(await accuracyEval({ ...question, model: 'gpt-4o-mini' })).toMatchObject({ passed: true, score: 0.9, message: 'Same meaning.' });
  const suite = new EvalSuite();
  expect((await suite.runAccuracy('vague', { ...question, model: 'gpt-4o-mini' })).passed).toBe(false);
  expect(suite.getSummary()).toMatchObject({ total: 1, failed: 1, avgScore: 0.6 });
});

it('accuracyEval throws when the judge gives no answer at all', async () => {
  server.setScript([{ status: 400, error: { message: 'no such model' } }]);
  await expect(accuracyEval({ ...question, model: 'gpt-4o-mini' })).rejects.toThrow(/could not be judged: .*no such model/);
});

it('onToolCall and reliabilityEval check which tools an agent used', async () => {
  const tool = (name: string) => ({ name, description: name, parameters: { type: 'object', properties: { a: { type: 'number' } } }, execute: async () => '105' });
  const agent = new Agent({ instructions: 'Use tools.', llm: 'gpt-4o-mini', verbose: false, stream: false, tools: [tool('calculator'), tool('delete')] } as any);
  const called: string[] = [];
  const args: unknown[] = [];
  const stop = agent.onToolCall((name, given) => { called.push(name); args.push(given); });
  const useBoth = () => server.setScript([{ tools: [{ name: 'calculator', args: { a: 15 } }, { name: 'delete', args: {} }] }, { text: '105' }]);
  useBoth();
  await agent.chat('What is 15 * 7?');
  expect(called).toEqual(['calculator', 'delete']);
  expect(args[0]).toEqual({ a: 15 });

  expect(await reliabilityEval({ expectedToolCalls: ['calculator'], actualToolCalls: called })).toMatchObject({ passed: true, score: 1 });
  expect(await reliabilityEval({ expectedToolCalls: ['calculator', 'search'], forbiddenToolCalls: ['delete', 'send'], actualToolCalls: called }))
    .toMatchObject({ passed: false, score: 0.5, message: 'Missing tool calls: search. Forbidden tool calls: delete', details: { forbiddenCalled: ['delete'] } });

  stop();
  useBoth();
  await agent.chat('again');
  expect(called).toHaveLength(2);
});

it.each([
  ['**SCORE:** 8\n**REASONING:** Good.', 8],
  ['- Score: **9/10**', 9],
  ['SCORE: [7]', 7],
  ['SCORE: 20/100', 2],
  ['SCORE: 85 out of 100', 8.5],
  ['SCORE: **4**/5', 8],
  ['score: 15', 10],
])('a judge may write its score as %j', (text, score) => {
  expect(parseJudgeResponse(text, 'x', null, null, 7)).toMatchObject({ score, passed: score >= 7 });
});

it.each(['SCORE: 8-9', 'SCORE: high', 'REASONING: fine', ''])('%j says no score, which never passes', (text) => {
  expect(parseJudgeResponse(text, 'x', null, null, 0)).toMatchObject({ score: 1, passed: false });
});

it('keeps reasoning of several lines, and suggestions as a list', () => {
  expect(parseJudgeResponse('SCORE: 5\nREASONING: One.\nTwo.\n**SUGGESTIONS:**\n- add **more**\n* and this\n- none', 'x', null, null, 7))
    .toMatchObject({ reasoning: 'One. Two.', suggestions: ['add **more**', 'and this'] });
});
