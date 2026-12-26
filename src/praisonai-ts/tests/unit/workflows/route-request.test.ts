/** What an agent is told when the answer of the step before only chose it. Over a real local server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, AgentFlow, Loop, Parallel, Route, when, type FlowStep } from '../../../src';

let server: ModelServer;
let env: NodeJS.ProcessEnv;
beforeEach(async () => {
  env = { ...process.env };
  server = await startModelServer((request) => ({
    text: String(request.messages[0].content).includes('classify') ? 'technical' : 'done',
  }));
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'dummy' });
});
afterEach(async () => { process.env = env; await server.close(); });

const agent = (name: string) => new Agent({ name, instructions: name });
const told = async (steps: FlowStep[], variables = {}) => {
  await new AgentFlow({ steps, variables }).run('How do I sort a list?');
  return server.requests.map(({ messages }) => messages[messages.length - 1].content);
};
const with_ = (request: string) => `${request}\n\nContext from previous step:\ntechnical`;

it('tells the agents of a route the request; the next one goes on from their answer', async () => {
  const steps = [agent('classify'), new Route({ technical: [new Parallel([agent('expert'), agent('checker')]), agent('editor')] }), agent('end')];
  expect(await told(steps)).toEqual([
    'How do I sort a list?', with_('How do I sort a list?'), with_('How do I sort a list?'), 'done\n---\ndone', 'done',
  ]);
});

it('tells it to the branch of a condition on the answer as well', async () => {
  const steps = [agent('classify'), when('{{previous_output}} contains technical', [agent('expert')])];
  expect((await told(steps))[1]).toBe(with_('How do I sort a list?'));
});

it('means the item inside a loop', async () => {
  const step = new Loop([agent('classify'), new Route({ technical: [agent('expert')] })], { over: 'tickets' });
  expect(await told([step], { tickets: ['one', 'two'] })).toEqual(['one', with_('one'), 'two', with_('two')]);
});
