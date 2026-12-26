/** The types of `returnOutcome` and `run()` together with a schema. Compiled by `tsc -p tsconfig.test.json`. */
import { z } from 'zod';
import { Agent } from '../../../src/agent';
import { startModelServer } from '../../helpers/http-model-server';

const Person = z.object({ name: z.string(), age: z.number() });

it('gives the typed value with what the run did', async () => {
  const server = await startModelServer([{ text: '{"name":"Ada","age":36}' }, { text: '{"name":"Ada","age":36}' }]);
  try {
    const agent = new Agent({ llm: 'gpt-6-luna', apiKey: 'test-key', baseURL: server.url, output: 'silent' });
    const run = await agent.run('Ada Lovelace, 36', { output: Person, returnOutcome: true });
    if (!run.succeeded) throw new Error(run.error);
    const next: number = run.output.age + 1;
    expect(next).toBe(37);
    expect(run.text).toBe('{"name":"Ada","age":36}');
    expect(run.steps).toEqual([expect.objectContaining({ step: 1, text: run.text })]);
    const person = await agent.run('Ada Lovelace, 36', { output: Person });
    expect(person.name.toUpperCase()).toBe('ADA');
  } finally {
    await server.close();
  }
});
