/** QueryRewriterAgent over real HTTP to a scripted model. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { QueryRewriterAgent, RewriteStrategy } from '../../../src/agent/query-rewriter';

let server: ModelServer;
const saved = { ...process.env };
beforeEach(async () => {
  server = await startModelServer([]);
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'k';
  delete process.env.PRAISONAI_BACKEND;
});
afterEach(async () => {
  process.env = { ...saved };
  await server.close();
});
const answers = (...texts: string[]) => server.setScript(texts.map((text) => ({ text })));
const told = (index = 0) => server.requests[index].messages.map((m: any) => m.content).join('\n');

it('keeps the old strategies and reads lists of any kind', async () => {
  answers('1. one [draft]\n- two\n3) three');
  const result = await new QueryRewriterAgent().rewrite('how to learn coding', 'rephrase');
  expect(result).toMatchObject({ original: 'how to learn coding', rewritten: ['one [draft]', 'two', 'three'], strategy: 'rephrase', primaryQuery: 'one [draft]' });
});

it('basic writes abbreviations out', async () => {
  answers('Better');
  const agent = new QueryRewriterAgent({ instructions: 'We sell bikes.', maxTokens: 50 });
  agent.addAbbreviation('mtb', 'Mountain Bike');
  await agent.rewriteBasic('AI for mtb?');
  expect(told()).toContain('Input: AI (Artificial Intelligence) for mtb (Mountain Bike)?');
  expect(server.requests[0].messages[0]).toEqual({ role: 'system', content: 'We sell bikes.' });
  expect(JSON.stringify(server.requests[0].body)).toContain('50');
});

it('hyde gives the whole document and a short query', async () => {
  answers('x'.repeat(600));
  const result = await new QueryRewriterAgent().rewrite('What is $& HyDE?', RewriteStrategy.HYDE);
  expect(result.hypotheticalDocument).toHaveLength(600);
  expect(result.rewritten[0]).toHaveLength(500);
  expect(told()).toContain('Query: What is $& HyDE?');
});

it('step_back asks a more general question as well', async () => {
  server.setScript((request) => ({ text: request.rawBody.includes('Step-back question:') ? 'General?' : 'Clear?' }));
  expect(await new QueryRewriterAgent().rewriteStepBack('q')).toMatchObject({ rewritten: ['Clear?'], stepBackQuestion: 'General?', allQueries: ['q', 'Clear?', 'General?'] });
});

it('sub_queries and multi_query read JSON arrays', async () => {
  answers('```json\n["a [1]", "b"]\n```', '["a", "b", "c"]');
  const agent = new QueryRewriterAgent({ maxQueries: 2 });
  expect((await agent.rewriteSubQueries('q')).subQueries).toEqual(['a [1]', 'b']);
  expect((await agent.rewriteMultiQuery('q')).rewritten).toEqual(['a', 'b']);
  expect(told(1)).toContain('generate 2 different versions');
});

it('auto uses the chat for a follow-up question', async () => {
  answers('How fast is Python?');
  const result = await new QueryRewriterAgent().rewrite('What about its speed?', { chatHistory: [{ role: 'user', content: 'Tell me about Python' }], context: 'A programming wiki' });
  expect(result).toMatchObject({ strategy: 'contextual', rewritten: ['How fast is Python?'] });
  expect(told()).toContain('User: Tell me about Python');
  expect(told()).toContain('A programming wiki');
});

it('lets the model call tools first', async () => {
  server.setScript([{ tools: [{ name: 'lookup', args: { q: 'x' } }] }, { text: 'Better' }]);
  const lookup = { name: 'lookup', description: 'Look up', parameters: { type: 'object', properties: { q: { type: 'string' } } }, execute: async () => 'found it' };
  expect((await new QueryRewriterAgent({ tools: [lookup] }).rewrite('q', 'basic')).rewritten).toEqual(['Better']);
  expect(server.requests[1].toolMessages[0].content).toContain('found it');
});

it('refuses a strategy that does not exist', async () => {
  await expect(new QueryRewriterAgent().rewrite('q', 'magic' as any)).rejects.toThrow("Unknown rewrite strategy 'magic'");
});
