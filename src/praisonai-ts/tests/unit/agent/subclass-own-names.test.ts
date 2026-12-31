/** A subclass of Agent may have fields and methods of its own under names that 1.13.0 did not use. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { runReflectionLoop } from '../../../src/agent/features/reflection';
import { Agent } from '../../../src/agent/simple';

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(() => ({ text: 'fine' })); });
afterAll(() => server.close());

const NAMES = ['_knowledge', '_learning', '_memory', '_reflection', 'attachConfiguredTools', 'getReady', 'modelPort', 'openSavedTurn', 'toolHost', 'toolOwner', 'untilEnded', 'withOutcome'];

it.each(NAMES)('%s', async (name) => {
  const Base: any = Agent;
  class Mine extends Base {
    constructor(config: object) {
      super(config);
      (this as any)[name] = ['mine'];
    }
  }
  const agent: any = new Mine({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, maxExecutionTime: 2, tools: [function clock() { return 'noon'; }] });
  const asked = server.requests.length;
  await expect(agent.chat('hi')).resolves.toBe('fine');
  await expect(agent.run('hi', { returnOutcome: true })).resolves.toMatchObject({ output: 'fine' });
  expect(server.requests.length - asked).toBe(2);
  expect(agent[name]).toEqual(['mine']);
});

it.each([['no', '{"reflection":"meh","satisfactory":"no"}'], ['no readable', 'hm']])('reflection without a usable limit ends after one round with %s verdict', async (_what, said) => {
  let calls = 0;
  const stop = new AbortController();
  const complete = async () => {
    if (++calls <= 5) return said;
    stop.abort();
    throw new Error('no end');
  };
  await expect(runReflectionLoop({ response: 'v1', messages: [], config: {} as any, complete, signal: stop.signal })).resolves.toMatchObject({ response: 'v1' });
  expect(calls).toBe(1);
});

/** Checked by the compiler, never run: written for 1.13.0. */
export class Typed extends Agent {
  _memory = new Map<string, string>();
  _knowledge = ['a'];
  getReady(): string { return 'ready'; }
}
