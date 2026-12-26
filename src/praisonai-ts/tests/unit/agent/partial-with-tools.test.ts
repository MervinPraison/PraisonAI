import { startModelServer } from '../../helpers/http-model-server';
import { z } from 'zod/v4';
import { Agent } from '../../../src/index';

let server: Awaited<ReturnType<typeof startModelServer>>;
afterEach(() => server.close());

it.each([
  ['an object', z.object({ city: z.string(), days: z.number() }), '{"city":"Rome and more","days":3}'],
  ['a list', z.array(z.string()), '{"final_answer":["Rome","Oslo"]}'],
])('OpenAI: %s is shown while it is written, in the request that has the tools', async (_, output: any, text) => {
  server = await startModelServer([{ tools: [{ name: 'look', args: {} }] }, { chunks: text.match(/.{1,6}/g)! }]);
  const openAI = 'https://api.openai.com/v1';
  const agent = new Agent({
    instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'sk-dummy', verbose: false,
    tools: [function look() { return 'y'; }],
    fetch: ((url: string, init: any) => {
      expect(String(url).startsWith(openAI)).toBe(true);
      return fetch(String(url).replace(openAI, server.url), init);
    }) as any,
  });
  const events: any[] = [];
  for await (const event of agent.streamEvents('x', { output })) events.push(event);
  expect(server.requests).toHaveLength(2);
  expect(events.filter(({ type }) => type === 'partial').length).toBeGreaterThan(0);
  expect(JSON.stringify(events)).not.toContain('final_answer');
});
