/**
 * Items of a loop stay apart when they run at the same time, and `loop()` runs
 * an agent once per item, as on the Loops page of the docs.
 */
import { startTeamModelServer, type TeamModelServer } from '../agent/team-model-server';
import { Agent, AgentFlow, If, Include, Loop, Parallel, Task, loop, type LoopResult, type WorkflowContext } from '../../../src/index';

const items = ['x', 'y', 'z'];
/** Lets the others run first, in a different order each time. */
const pause = async () => {
  for (let i = Math.floor(Math.random() * 4); i > 0; i--) await new Promise((resolve) => setImmediate(resolve));
};

describe('a parallel loop in a flow', () => {
  it('gives the second step its own item and its own first step, 100 times in 100', async () => {
    for (let run = 0; run < 100; run++) {
      const flow = new AgentFlow('flow').addStep(new Loop([
        new Task({ name: 'first', execute: async (item: string) => { await pause(); return `1${item}`; } }),
        new Task({
          name: 'second',
          execute: async (_input: string, ctx: WorkflowContext) => {
            await pause();
            return `${ctx.metadata.item}${ctx.metadata.loopIndex}${ctx.metadata.loop_index}:${ctx.get('first')}`;
          },
        }),
      ], { over: 'items', parallel: true }));
      const { context } = await flow.run('go', { variables: { items } });
      expect(context.metadata.loop_outputs).toEqual(['x00:1x', 'y11:1y', 'z22:1z']);
    }
  });

  it('keeps what the steps wrote, in item order, but not the current item', async () => {
    const flow = new AgentFlow('flow').addStep(new Loop(
      async (item: string, ctx: WorkflowContext) => {
        // The first item finishes last.
        for (let i = items.indexOf(item); i < 3; i++) await new Promise((resolve) => setImmediate(resolve));
        ctx.set(`seen_${item}`, true);
        ctx.set('last', item);
      },
      { over: 'items', parallel: true },
    ));
    const { context } = await flow.run('go', { variables: { items, item: 'mine' } });
    expect(context.metadata).toMatchObject({ seen_x: true, seen_y: true, seen_z: true, last: 'z', item: 'mine' });
    expect(context.metadata).not.toHaveProperty('loopIndex');
  });

  it('lets the last item win, also when it writes the value from before the loop', async () => {
    const write = async (item: string, ctx: WorkflowContext) => { ctx.set('mode', item); };
    const flow = (step: Loop | Parallel) => new AgentFlow('flow').addStep(step)
      .run('go', { variables: { mode: 'old', modes: ['new', 'old'], groups: [1] } });
    const inner = new Loop(write, { over: 'modes', parallel: true });
    expect((await flow(inner)).context.metadata.mode).toBe('old');
    // The same through a second level: the first branch writes 'new', the second one 'old' in a loop of its own.
    const branches = [async (_: unknown, ctx: WorkflowContext) => write('new', ctx), inner];
    expect((await flow(new Parallel(branches))).context.metadata.mode).toBe('old');
    // A branch that does not write the value leaves it alone.
    expect((await flow(new Parallel([branches[0], async () => 'nothing']))).context.metadata.mode).toBe('new');
  });

  it('a variable or result deleted in a branch or item is gone afterwards', async () => {
    const remove = async (_: unknown, ctx: WorkflowContext) => { delete ctx.metadata.flag; delete (ctx.metadata as any).constructor; ctx.stepResults.delete('first'); };
    const run = async (step: Loop | Parallel) => {
      const { context } = await new AgentFlow('flow').step('first', async () => 1).addStep(step)
        .run('go', { variables: { flag: true, constructor: true, other: 1, items } });
      expect(Object.keys(context.metadata).includes('constructor')).toBe(context.stepResults.has('first'));
      return [context.metadata.flag, context.metadata.other, context.stepResults.has('first')];
    };
    const nothing = async () => 'nothing';
    const put = async (_: unknown, ctx: WorkflowContext) => { ctx.set('flag', 'back'); };
    expect(await run(new Parallel([remove, nothing]))).toEqual([undefined, 1, false]);
    expect(await run(new Loop(remove, { over: 'items', parallel: true }))).toEqual([undefined, 1, false]);
    expect(await run(new Parallel([nothing, new Parallel([remove, nothing])]))).toEqual([undefined, 1, false]);
    expect(await run(new Parallel([remove, put]))).toEqual(['back', 1, false]);
    expect(await run(new Parallel([nothing, nothing]))).toEqual([true, 1, true]);
  });

  describe('with an included workflow, where the last branch or item wins too', () => {
    const write = (value: string) => async (_: unknown, ctx: WorkflowContext) => { ctx.set('mode', value); };
    const writeItem = async (_: unknown, ctx: WorkflowContext) => { ctx.set('mode', ctx.metadata.item); };
    const nothing = async () => 'nothing';
    const fail = async () => { throw new Error('bad'); };
    const include = (...steps: any[]) => new Include(null, new AgentFlow({ name: 'included', steps }));
    const loopOf = (step: any) => new Loop(step, { over: 'modes', parallel: true, maxWorkers: 2 });
    const mode = async (step: Loop | Parallel) => (await new AgentFlow('flow').addStep(step)
      .run('go', { variables: { mode: 'old', modes: ['new', 'old'] } })).context.metadata.mode;

    it.each<[string, any, string]>([
      ['writes the value from before', include(write('old')), 'old'],
      ['includes one that writes it', include(include(write('old'))), 'old'],
      ['writes it in branches of its own', include(new Parallel([nothing, write('old')])), 'old'],
      ['writes it in a loop of its own', include(loopOf(writeItem)), 'old'],
      ['writes nothing', include(nothing), 'new'],
      ['includes one that writes nothing', include(include(nothing)), 'new'],
      ['has branches that write nothing', include(new Parallel([nothing, nothing])), 'new'],
      // What it wrote is dropped with it, so it must not count as a write of the old value.
      ['throws after it wrote', include(write('other'), new Parallel([fail], null, 'fail_all')), 'new'],
    ])('%s', async (_name, included, expected) => {
      expect(await mode(new Parallel([write('new'), included], 1))).toBe(expected);
    });

    it('in a loop with several workers', async () => {
      expect(await mode(loopOf(include(writeItem)))).toBe('old');
      expect(await mode(loopOf(include(new If('{{item}} == new', [writeItem], [nothing]))))).toBe('new');
    });
  });

  it.each([false, true])('reports each item that failed to onError (parallel: %s)', async (parallel) => {
    const run = async (continueOnError: boolean, last: any) => {
      const failed: string[] = [];
      const flow = new AgentFlow('flow').addStep(new Loop([async (item: string) => item, last], {
        over: 'items', parallel, maxWorkers: 1, continueOnError,
        onError: (error, item) => { failed.push(`${item}: ${error.message}`); },
      }));
      const { context } = await flow.run('go', { variables: { items } });
      return { failed, outputs: context.metadata.loop_outputs };
    };
    const step = async (item: string) => { if (item === 'x') return item; throw new Error(`bad ${item}`); };
    expect(await run(true, step)).toEqual({ failed: ['y: bad y', 'z: bad z'], outputs: ['x', undefined, undefined] });
    expect((await run(false, step)).failed).toEqual(['y: bad y']);
    expect((await run(false, new Task({ name: 'optional', onError: 'skip', execute: step }))).failed).toEqual(['y: bad y', 'z: bad z']);
  });

  it('keeps nested loops and conditions apart too', async () => {
    const inner = new Loop([pause, async (_: unknown, ctx: WorkflowContext) => `${ctx.metadata.outer}${ctx.metadata.item}`], { over: 'inner', parallel: true });
    const flow = new AgentFlow('flow').addStep(new Loop(
      [pause, new If('{{outer}} == b', [inner], [async (_: unknown, ctx: WorkflowContext) => `only ${ctx.metadata.outer}`])],
      { over: 'items', varName: 'outer', parallel: true },
    ));
    const { context } = await flow.run('go', { variables: { items: ['a', 'b'], inner: ['1', '2'] } });
    expect(context.metadata.loop_outputs).toEqual(['only a', 'b1\n---\nb2']);
  });

  it('keeps loops in separate Parallel branches apart', async () => {
    const branch = (over: string) => new Loop([pause, async (_: unknown, ctx: WorkflowContext) => ctx.metadata.item], { over });
    for (let run = 0; run < 20; run++) {
      const flow = new AgentFlow('flow').addStep(new Parallel([branch('left'), branch('right')]));
      const { context } = await flow.run('go', { variables: { left: ['a', 'b'], right: ['c', 'd'] } });
      expect(context.metadata.parallel_outputs).toEqual(['a\n---\nb', 'c\n---\nd']);
    }
  });
});

describe('Loop.run()', () => {
  it('honours parallel and maxWorkers, and answers in item order', async () => {
    let open = 0;
    let peak = 0;
    const step = async (item: string, ctx: WorkflowContext) => {
      peak = Math.max(peak, ++open);
      await pause();
      await new Promise((resolve) => setTimeout(resolve, item === 'x' ? 15 : 5));
      open -= 1;
      return `${ctx.metadata.item}${ctx.metadata.loopIndex}`;
    };
    const run = async (config: object) => {
      peak = 0;
      const { results } = await new Loop(step, { over: 'items', ...config }).run({ items: ['x', 'y', 'z', 'w'] });
      expect(results).toEqual(['x0', 'y1', 'z2', 'w3']);
      return peak;
    };
    expect(await run({})).toBe(1);
    expect(await run({ parallel: true })).toBe(3);
    expect(await run({ parallel: true, maxWorkers: 2 })).toBe(2);
    expect(await run({ parallel: true, maxWorkers: 9 })).toBe(4);
  });

  it.each([false, true])('reports the items that failed (parallel: %s)', async (parallel) => {
    const failed: string[] = [];
    const step = async (item: string) => { if (item !== 'y') return item; throw new Error('bad y'); };
    const onError = (error: Error, item: string) => { failed.push(`${item}: ${error.message}`); };
    const all = await new Loop(step, { over: 'items', parallel, continueOnError: true, onError }).run({ items });
    expect(all).toMatchObject({ results: ['x', 'z'], iterations: 3, success: false, errors: [{ index: 1 }] });
    expect(failed).toEqual(['y: bad y']);
    const stopped = await new Loop(step, { over: 'items', parallel, maxWorkers: 1 }).run({ items });
    expect(stopped).toMatchObject({ results: ['x'], iterations: 2, success: false });
  });
});

describe('loop()', () => {
  let server: TeamModelServer;
  let savedEnv: NodeJS.ProcessEnv;
  beforeEach(async () => {
    savedEnv = { ...process.env };
    server = await startTeamModelServer((request) => `summary of ${request.prompt}`);
    process.env.OPENAI_BASE_URL = server.url;
    process.env.OPENAI_API_KEY = 'dummy';
  });
  afterEach(async () => { process.env = savedEnv; await server.close(); });

  it.each([false, true])('runs the example on the Loops page (parallel: %s)', async (parallel) => {
    const agent = new Agent({ instructions: 'Summarize the given text concisely', llm: 'gpt-4o-mini', verbose: false, stream: false });
    const texts = ['First article', 'Second article', 'Third article'];
    const seen: string[] = [];
    const result: LoopResult<string> = await loop(agent, {
      over: 'texts',
      parallel,
      onIteration: (item, index, total) => { seen.push(`${item} ${index + 1} of ${total}`); },
      onError: (error, item) => { seen.push(`${item}: ${error.message}`); },
    }).run({ texts });
    expect(result.results).toEqual(texts.map((text) => `summary of ${text}`));
    expect(result.success).toBe(true);
    expect(seen).toEqual(['First article 1 of 3', 'Second article 2 of 3', 'Third article 3 of 3']);
  });

  it('an agent used for two steps continues the conversation of its own item', async () => {
    const agent = new Agent({ name: 'A', instructions: 'A', llm: 'gpt-4o-mini', verbose: false, stream: false });
    await agent.chat('before');
    const flow = new AgentFlow('flow').addStep(new Loop([agent, agent], { over: 'items', parallel: true }));
    await flow.run('go', { variables: { items } });
    const second = server.seen.slice(1).filter((request) => request.prompt.startsWith('summary of'));
    expect(second).toHaveLength(3);
    for (const request of second) {
      const item = request.prompt.slice(-1);
      const turns = JSON.parse(request.all).filter((m: any) => m.role === 'user').map((m: any) => m.content);
      expect(turns).toEqual(['before', item, `summary of ${item}`]);
    }
    expect(agent.getHistory()).toHaveLength(2);
  });

  it('still repeats a function until its condition says stop', async () => {
    const numbers: number[] = await loop(async (i) => i * 2, (result, i) => result < 4 && i < 9);
    expect(numbers).toEqual([0, 2, 4]);
    expect(await loop(async (i) => i, () => true, 2)).toEqual([0, 1]);
  });
});
