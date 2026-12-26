/** CodeAgent with a scripted model over HTTP and a real child process. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { CodeAgent, createSubprocessExecutor } from '../../../src/agent/code';

let server: ModelServer;
const saved = { ...process.env };
beforeEach(async () => {
  server = await startModelServer([]);
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'k';
});
afterEach(async () => { process.env = { ...saved }; await server.close(); });

it('generates code that runs as it is', async () => {
  server.setScript([{ text: '```javascript\nconsole.log(`${1 + 1}`)\n```' }]);
  const agent = new CodeAgent({
    model: 'gpt-4o', verbose: false, instructions: 'No comments.',
    code: { executor: createSubprocessExecutor(), allowedLanguages: ['javascript'] },
  });
  const code = await agent.generate('print two', 'javascript');
  expect(code).toBe('console.log(`${1 + 1}`)');
  expect(await agent.execute(code, 'javascript')).toMatchObject({ success: true, output: '2\n' });

  expect(server.requests[0].body.model).toBe('gpt-4o');
  const told = JSON.stringify(server.requests[0].messages);
  expect(told).toContain('Only output the code');
  expect(told).toContain('No comments.');
});

it('leaves an answer with text and several blocks alone, and starts anew each time', async () => {
  const mixed = '```js\na\n```\nand\n```js\nb\n```';
  server.setScript([{ text: mixed }, { text: 'Looks fine.' }, { text: '```py\nx = 1\n```' }]);
  const agent = new CodeAgent({ verbose: false });
  expect(await agent.generate('two files')).toBe(mixed);
  expect(await agent.review('x = 2', 'python')).toBe('Looks fine.');
  expect(await agent.fix('x = 2', 'should be 1')).toBe('x = 1');
  expect(JSON.stringify(server.requests[1].messages)).not.toContain('two files');
  expect(JSON.stringify(server.requests[2].messages)).toContain('should be 1');
});
