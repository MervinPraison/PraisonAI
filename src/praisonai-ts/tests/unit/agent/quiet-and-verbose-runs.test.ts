/** `verbose: false` silences the runs of that agent, not what other agents print meanwhile. */
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';
import { ScriptedModel } from '../../../src/model-harness/scripted';
import { childPrograms } from '../../helpers/child-program';

/** A model that logs, waits until it is let go, and logs again. */
class LoggingModel extends ScriptedModel {
  started!: () => void;
  release!: () => void;
  readonly running = new Promise<void>((resolve) => { this.started = resolve; });
  private readonly gate = new Promise<void>((resolve) => { this.release = resolve; });
  constructor(private readonly label: string) { super(['ok']); }
  async generateText(options: any): Promise<any> {
    await Logger.warn(`${this.label} before`);
    this.started();
    await this.gate;
    await Logger.warn(`${this.label} after`);
    return super.generateText(options);
  }
}

const start = (label: string, verbose: boolean) => {
  const model = new LoggingModel(label);
  const agent = new Agent({ name: label, instructions: 'x', llm: model, verbose, stream: false });
  return { model, run: () => agent.chat('go') };
};

/** Node 18 has no async store to tell runs apart; the last test covers what it does instead. */
const itWithStore = 'getBuiltinModule' in process ? it : it.skip;

let lines: string[];
beforeEach(() => {
  lines = [];
  jest.spyOn(console, 'warn').mockImplementation((line) => { lines.push(String(line).replace('[WARN] ', '')); });
});
afterEach(() => {
  jest.restoreAllMocks();
  Logger.setVerbose(true);
});

itWithStore.each([['quiet', 'loud'], ['loud', 'quiet']])('keeps overlapping runs apart (%s starts first)', async (...order) => {
  const agents = { quiet: start('quiet', false), loud: start('loud', true) } as Record<string, ReturnType<typeof start>>;
  const runs: Promise<string>[] = [];
  for (const name of order) {
    runs.push(agents[name].run());
    await agents[name].model.running;
  }
  for (const name of order) agents[name].model.release();
  await Promise.all(runs);
  expect(lines).toEqual(['loud before', 'loud after']);
});

// In a process of its own: a test file that ran here before may have left another store on.
itWithStore('switches the store off after overlapping runs, as it slows every await', async () => {
  const programs = childPrograms();
  try {
    const { out, err } = await programs.start(`
      const { executionAsyncId } = require('async_hooks');
      const { Agent } = sdk('agent/simple');
      const { mockModel } = sdk('testing');
      (async () => {
        await null;
        const before = executionAsyncId();
        let during;
        const run = (verbose) => new Agent({
          name: 'A', instructions: 'x', verbose, stream: false,
          llm: mockModel([async () => { await new Promise((done) => setTimeout(done, 20)); during = executionAsyncId(); return 'ok'; }]),
        }).chat('go');
        await Promise.all([run(false), run(true)]);
        await null;
        console.log('ids', before, during > 0, executionAsyncId());
      })();`).ended;
    expect({ out: out.split('\n').filter((line) => line.startsWith('ids')), err }).toEqual({ out: ['ids 0 true 0'], err: '' });
  } finally {
    await programs.close();
  }
}, 30_000);

it('keeps two quiet runs silent until the last one ends, then prints again', async () => {
  const [one, two] = [start('one', false), start('two', false)];
  Logger.setVerbose(true);
  const first = one.run();
  await one.model.running;
  const second = two.run();
  await two.model.running;
  two.model.release();
  await second;
  one.model.release();
  await first;
  expect(lines).toEqual([]);
  await Logger.warn('later');
  expect(lines).toEqual(['later']);
});

itWithStore('an agent called from a tool of another agent follows its own setting', async () => {
  for (const [outer, inner] of [[true, false], [false, true]]) {
    lines = [];
    const nested = start('inner', inner);
    nested.model.release();
    const outerModel = new LoggingModel('outer');
    outerModel.release();
    const original = outerModel.generateText.bind(outerModel);
    outerModel.generateText = async (options: any) => { await nested.run(); return original(options); };
    const agent = new Agent({ name: 'outer', instructions: 'x', llm: outerModel, verbose: outer, stream: false });
    Logger.setVerbose(true);
    await agent.chat('go');
    const speaker = outer ? 'outer' : 'inner';
    expect(lines).toEqual([`${speaker} before`, `${speaker} after`]);
  }
});

it('setVerbose(false) still silences everything but errors', async () => {
  const [quiet, loud] = [start('quiet', false), start('loud', true)];
  Logger.setVerbose(false);
  const runs = [quiet.run(), loud.run()];
  quiet.model.release();
  loud.model.release();
  await Promise.all(runs);
  expect(lines).toEqual([]);
});

it('loses no warning of a loud run where there is no async store (Node 18)', async () => {
  const before = (Logger as any).runVerbosity;
  (Logger as any).runVerbosity = null;
  try {
    const [quiet, loud] = [start('quiet', false), start('loud', true)];
    const first = quiet.run();
    await quiet.model.running;
    const second = loud.run();
    await loud.model.running;
    loud.model.release();
    await second;
    quiet.model.release();
    await first;
    expect(lines).toEqual(['loud before', 'loud after']);
  } finally {
    (Logger as any).runVerbosity = before;
  }
});
