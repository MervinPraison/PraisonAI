/** `onIteration` and `onError` of a loop or repeat: nobody waits for them, so an async one that rejects must not end the program. */
import { AgentFlow, Loop, Repeat } from '../../../src';
import { Logger } from '../../../src/utils/logger';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

let warned: jest.SpyInstance;
beforeEach(() => { warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined); });
afterEach(() => warned.mockRestore());

const later = (message: string) => async () => { throw new Error(message); };
const loopOf = (parallel: boolean) => new Loop(() => { throw new Error('no'); }, {
  over: 'items', parallel, continueOnError: true, onIteration: later('mail is down'), onError: later('log is down'),
});
const repeatOf = () => new Repeat((input: string) => `${input}.`, { maxIterations: 2, onIteration: later('mail is down') });
const items = ['a', 'b'];

it.each([
  ['a loop in a flow', () => new AgentFlow({ steps: [loopOf(false)] }).run('x', { variables: { items } }), true],
  ['a parallel loop in a flow', () => new AgentFlow({ steps: [loopOf(true)] }).run('x', { variables: { items } }), true],
  ['a loop alone', () => loopOf(false).run({ items }), true],
  ['a repeat in a flow', () => new AgentFlow({ steps: [repeatOf()] }).run('x'), false],
  ['a repeat alone', () => repeatOf().run('x'), false],
])('%s goes on when its callbacks reject, and says so', async (_what, run, hasErrors) => {
  await run();
  await reportUnhandledRejections();
  const said = warned.mock.calls.map(([message, { message: reason }]) => `${message} ${reason}`);
  expect(said.filter((text) => /onIteration.*mail is down/.test(text))).toHaveLength(2);
  expect(said.filter((text) => /onError.*log is down/.test(text))).toHaveLength(hasErrors ? 2 : 0);
});

it('a callback that throws at once still stops the loop', async () => {
  const loop = new Loop(() => 1, { over: 'items', onIteration: () => { throw new Error('stop here'); } });
  await expect(loop.run({ items })).rejects.toThrow('stop here');
  await expect(new AgentFlow({ steps: [loop] }).run('x', { variables: { items } })).rejects.toThrow('stop here');
});
