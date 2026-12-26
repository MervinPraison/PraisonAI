import { startModelServer } from '../../helpers/http-model-server';
import { z } from 'zod/v4';
import { Agent } from '../../../src/index';
it.each([[z.object({ city: z.string(), days: z.number() }), '{"city":"Rome and more","days":3}'], [z.array(z.string()), '{"final_answer":["Rome","Oslo"]}']])('partial with tools', async (output: any, text) => {
  const server = await startModelServer([{ tools: [{ name: 'look', args: {} }] }, { chunks: text.match(/.{1,6}/g)! }]);
  const f = ((u: string, i: any) => { if (!String(u).startsWith('https://api.openai.com/v1')) throw new Error('no'); return fetch(String(u).replace('https://api.openai.com/v1', server.url), i); }) as any;
  const seen: any[] = [];
  for await (const e of new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 't', fetch: f, verbose: false, tools: [function look() { return 'y'; }] } as any).streamEvents('x', { output })) seen.push(e);
  console.log(server.requests.length, seen.map((e) => JSON.stringify(e)).join('\n'));
  expect(server.requests).toHaveLength(2);
  expect(seen.some((e) => e.type === 'partial')).toBe(true);
  expect(JSON.stringify(seen)).not.toContain('final_answer');
  await server.close();
});
