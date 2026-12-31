import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { sleep, until } from '../../helpers/wait';
import { Agent } from '../../../src/agent/simple';

/** Options of one call that nothing reads were ignored in silence: a cancel button that did not work, for example. */
let server: ModelServer;
let warned: string[];
const silent = process.env.PRAISONAI_PARITY_SILENT;
/** Warnings come a little later: waits for as many as there have to be, and then for one too many. */
const settle = async (count = 0) => {
  await until(() => warned.length >= count);
  await sleep(20);
};
const make = () => new Agent({ instructions: 'x', llm: { model: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url }, verbose: false, rules: false });

beforeAll(async () => { server = await startModelServer(() => ({ text: 'Hi' })); });
afterAll(() => server.close());
beforeEach(() => {
  delete process.env.PRAISONAI_PARITY_SILENT;
  warned = [];
  jest.spyOn(console, 'warn').mockImplementation((text) => { warned.push(String(text)); });
});
afterEach(() => {
  jest.restoreAllMocks();
  if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
});

it.each([
  ['temprature', 0.1, /"temprature".*Did you mean temperature\?/],
  ['tool_choice', 'none', /"tool_choice".*Did you mean toolChoice\?/],
  ['maxTokens', 5, /"maxTokens".*new Agent\(\{ llm: \{ model, maxTokens \} \}\)/],
  ['max_tokens', 5, /"max_tokens".*new Agent\(\{ llm: \{ model, maxTokens \} \}\)/],
  ['promptCaching', true, /"promptCaching".*new Agent\(\{ llm: \{ model, promptCaching \} \}\)/],
  ['maxIterations', 5, /"maxIterations".*new Agent\(\{ maxIterations \}\)/],
  ['guardrials', 'x', /"guardrials".*new Agent\(\{ guardrails \}\)/],
  ['abortSignal', new AbortController().signal, /"abortSignal".*Did you mean signal\?/],
  ['system', 'x', /"system".*instructions/],
  ['onToken', () => {}, /"onToken".*start\(prompt, options, onToken\)/],
  ['zzzzzz', 1, /"zzzzzz".*Options: .*temperature/],
])('says once that %s of a call does nothing', async (name, value, text) => {
  const agent = make();
  for (let i = 0; i < 2; i++) await agent.start('Hi', { [name]: value } as any);
  await agent.chat('Hi', undefined, undefined, { [name]: value } as any);
  for await (const _ of agent.stream('Hi', { [name]: value } as any));
  await settle(1);
  expect(warned).toEqual([expect.stringMatching(text)]);
});

it.each([
  ['a signal', () => new AbortController().signal, /signal.*\{ signal \}/],
  ['a function', () => () => {}, /function.*start\(prompt, options, onToken\)/],
])('says that %s in the place of the options does nothing', async (_, value, text) => {
  await make().start('Hi', value() as any);
  await settle(1);
  expect(warned).toEqual([expect.stringMatching(text)]);
});

it('says where returnOutcome and errorsAsNull work when a method does not read them', async () => {
  const agent = make();
  for await (const _ of agent.stream('Hi', { returnOutcome: true } as any));
  for (const method of ['start', 'run'] as const) await agent[method]('Hi', { errorsAsNull: true } as any);
  await settle(2);
  expect(warned).toEqual([
    expect.stringMatching(/returnOutcome has no effect here.*agent\.run\(\)/),
    expect.stringMatching(/errorsAsNull has no effect here.*agent\.chat\(\)/),
  ]);
});

it('says nothing about options that work, unset ones, an earlier answer, or its own turns', async () => {
  const agent = make();
  const signal = new AbortController().signal;
  await agent.start('Hi', { temperature: 0, signal, previousResult: 'x', temprature: undefined } as any);
  await agent.chat('Hi', { errorsAsNull: true, seed: 1, taskName: 't' });
  await agent.chat('Hi', { errorsAsNull: true, returnOutcome: true } as any);
  await agent.start('Hi', { errorsAsNull: false, returnOutcome: true } as any);
  await agent.start('{{previous}}', 'an earlier answer');
  for await (const _ of agent.streamEvents('Hi', { output: 'silent' }));
  await settle();
  expect(warned).toEqual([]);
});

it('points from the constructor to the call for an option of one call', async () => {
  new Agent({ toolChoice: 'required' } as any);
  new Agent({ output_json: {} } as any);
  await settle(2);
  expect(warned).toEqual([
    expect.stringMatching(/"toolChoice".*agent\.start\(prompt, \{ toolChoice \}\)/),
    expect.stringMatching(/"output_json".*agent\.start\(prompt, \{ outputJson \}\)/),
  ]);
});

it('reads signal and previousResult among the last options too', async () => {
  const agent = make();
  await agent.start('Say {{previous}}', undefined, undefined, undefined, undefined, { previousResult: 'moon' });
  expect(server.requests.at(-1)!.messages.at(-1).content).toBe('Say moon');
  await expect(agent.chat('Hi', undefined, undefined, { signal: AbortSignal.abort() })).rejects.toThrow();
  await expect(agent.start('Hi', undefined, undefined, undefined, undefined, { signal: AbortSignal.abort() })).rejects.toThrow();
});
