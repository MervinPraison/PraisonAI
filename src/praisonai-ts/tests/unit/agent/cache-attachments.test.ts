/** With `cache: true`, the same question about another picture is another question. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';

describe('response cache and attachments', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer((_request, index) => ({ text: `answer ${index}` })); });
  afterEach(() => server.close());

  it('keys the answer by its attachments', async () => {
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false, cache: true,
    });
    const ask = (...attachments: string[]) => agent.chat('What is this?', undefined, undefined, { attachments });
    const [cat, dog] = ['https://example.com/cat.png', 'https://example.com/dog.png'];

    expect(await ask(cat)).toBe('answer 0');
    expect(await ask(dog)).toBe('answer 1');
    expect(await agent.chat('What is this?')).toBe('answer 2');
    expect(await ask(cat, dog)).toBe('answer 3');

    expect(await ask(cat)).toBe('answer 0');
    expect(await ask(dog)).toBe('answer 1');
    expect(await ask()).toBe('answer 2');
    expect(server.requests).toHaveLength(4);
  });
});
