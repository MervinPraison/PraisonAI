/** The computer tools that a model is offered, and the options of `createComputerUse()`. */
import { promises as fs } from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer } from '../../helpers/http-model-server';
import { createComputerUse, createComputerUseAgent } from '../../../src/integrations/computer-use';
import { Agent } from '../../../src/agent/simple';

it('Object.values(getTools()) keeps every tool name', async () => {
  const server = await startModelServer(() => ({ text: 'ok' }));
  try {
    const tools = createComputerUse({ requireApproval: true }).getTools();
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false,
      tools: Object.values(tools),
    });
    await agent.chat('hi');
    expect(server.requests[0].toolNames).toEqual(Object.keys(tools));
  } finally {
    await server.close();
  }
});

const never = () => new Promise<never>(() => {});

describe('timeout', () => {
  it.each([
    ['click', (c: any) => c.click(1, 1)],
    ['type', (c: any) => c.type('a')],
    ['scroll', (c: any) => c.getTools().computer_scroll.execute({ direction: 'up' })],
    ['execute', (c: any) => c.execute('ls')],
    ['getScreenSize', (c: any) => c.getTools().computer_screen_size.execute({})],
  ] as const)('ends an action that hangs: %s', async (name, act) => {
    const computer = createComputerUse({ requireApproval: false, timeout: 20, tools: { [name]: never } });
    await expect(act(computer)).rejects.toThrow(`${name} did not finish within 20 ms`);
  });

  it('does not count the time a person takes, and leaves wait alone', async () => {
    const pause = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));
    const click = jest.fn(async () => {});
    const computer = createComputerUse({ timeout: 20, tools: { click, wait: pause } }).onApproval(async () => {
      await pause(60);
      return true;
    });
    await computer.click(1, 2);
    expect(click).toHaveBeenCalledWith(1, 2, 'left');
    expect(await computer.getTools().computer_wait.execute({ ms: 60 })).toBe('Waited 60 ms');
  });

  it('is 30 seconds when not set, but not for execute', async () => {
    jest.useFakeTimers();
    try {
      const computer = createComputerUse({ requireApproval: false, tools: { key: never, execute: never } });
      const outcome = jest.fn();
      computer.key('a').catch(error => outcome(error.message));
      computer.execute('make').catch(error => outcome(error.message));
      await jest.advanceTimersByTimeAsync(29_999);
      expect(outcome).not.toHaveBeenCalled();
      await jest.advanceTimersByTimeAsync(3_600_000);
      expect(outcome.mock.calls).toEqual([[expect.stringContaining('key did not finish within 30000 ms')]]);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each([0, Infinity])('%p sets no limit, and no timer stays behind', async (timeout) => {
    const computer = createComputerUse({ requireApproval: false, timeout, tools: { execute: async (command) => command } });
    expect(await computer.execute('ls')).toBe('ls');
    const limited = createComputerUse({ requireApproval: false, timeout: 60_000, tools: { execute: async () => { throw new Error('no such file'); } } });
    const clear = jest.spyOn(global, 'clearTimeout');
    await expect(limited.execute('ls')).rejects.toThrow('no such file');
    expect(clear).toHaveBeenCalled();
    clear.mockRestore();
  });
});

describe('screenshotDir', () => {
  const shot = (base64: string, more = {}) => ({ screenshot: async () => ({ base64, width: 2, height: 1, ...more }) });

  it.each([['png', 'iVBORw0KGgo='], ['jpg', '/9j/4AAQ'], ['png', 'data:image/png;base64,iVBORw0KGgo=']])('saves a %s and says where', async (type, base64) => {
    const folder = path.join(await fs.mkdtemp(path.join(os.tmpdir(), 'praisonai-screens-')), 'new');
    try {
      const computer = createComputerUse({ requireApproval: false, screenshotDir: folder, tools: shot(base64) });
      const [one, two] = [await computer.screenshot(), await computer.screenshot()];
      expect(one).toMatchObject({ base64, width: 2, height: 1 });
      expect(path.extname(one.path!)).toBe(`.${type}`);
      expect((await fs.readFile(one.path!)).toString('base64')).toBe(base64.replace(/^data:.*,/, ''));
      if (process.platform !== 'win32') {
        expect((await fs.stat(one.path!)).mode & 0o777).toBe(0o600);
      }
      expect((await fs.readdir(folder)).sort()).toEqual([one, two].map(({ path: file }) => path.basename(file!)).sort());
    } finally {
      await fs.rm(path.dirname(folder), { recursive: true, force: true });
    }
  });

  it('writes nothing when there is no picture or the function saved it itself', async () => {
    const folder = path.join(os.tmpdir(), `praisonai-no-screens-${process.pid}`);
    for (const tools of [shot(''), shot('iVBORw0KGgo=', { path: '/mine.png' })]) {
      await createComputerUse({ requireApproval: false, screenshotDir: folder, tools }).screenshot();
    }
    await expect(fs.stat(folder)).rejects.toMatchObject({ code: 'ENOENT' });
  });
});

describe('getTools()', () => {
  const basic = ['computer_screenshot', 'computer_click', 'computer_type', 'computer_key', 'computer_scroll', 'computer_execute'];

  it('offers the other four when their functions are there', () => {
    expect(Object.keys(createComputerUse({ tools: { click: async () => {} } }).getTools())).toEqual(basic);
    const all = createComputerUse({ tools: {
      doubleClick: async () => {}, moveMouse: async () => {}, wait: async () => {}, getScreenSize: async () => ({ width: 1, height: 1 }),
    } }).getTools();
    expect(Object.keys(all)).toEqual([...basic, 'computer_double_click', 'computer_move_mouse', 'computer_wait', 'computer_screen_size']);
    expect(Object.values(all).every(({ parallel }) => parallel === false)).toBe(true);
  });

  it('asks before a double click and a mouse move, not before a wait or the screen size', async () => {
    const doubleClick = jest.fn(async () => {});
    const moveMouse = jest.fn(async () => {});
    const wait = jest.fn(async () => {});
    const asked: string[] = [];
    const tools = createComputerUse({ tools: { doubleClick, moveMouse, wait, getScreenSize: async () => ({ width: 800, height: 600 }) } })
      .onApproval(async ({ type }) => { asked.push(type); return type === 'doubleClick'; })
      .getTools();

    await tools.computer_double_click.execute({ x: 1, y: 2 });
    await expect(tools.computer_move_mouse.execute({ x: 1, y: 2 })).rejects.toThrow('MoveMouse action denied');
    expect(doubleClick).toHaveBeenCalledWith(1, 2);
    expect(moveMouse).not.toHaveBeenCalled();

    await tools.computer_wait.execute({ ms: 1e9 });
    expect(wait).toHaveBeenCalledWith(60000);
    expect(await tools.computer_screen_size.execute({})).toBe('{"width":800,"height":600}');
    expect(asked).toEqual(['doubleClick', 'moveMouse']);
  });
});

it('createComputerUseAgent() passes the options on', async () => {
  const server = await startModelServer([{ tools: [{ name: 'computer_click', args: { x: 1, y: 1 } }] }, { text: 'done' }]);
  const { OPENAI_API_KEY, OPENAI_BASE_URL } = process.env;
  Object.assign(process.env, { OPENAI_API_KEY: 'dummy', OPENAI_BASE_URL: server.url });
  try {
    const agent = await createComputerUseAgent({ approvalMode: 'auto', timeout: 20, tools: { click: never } });
    await agent.chat('click');
    expect(JSON.stringify(server.requests[1].toolMessages)).toContain('click did not finish within 20 ms');
  } finally {
    process.env.OPENAI_API_KEY = OPENAI_API_KEY;
    process.env.OPENAI_BASE_URL = OPENAI_BASE_URL;
    if (OPENAI_API_KEY === undefined) delete process.env.OPENAI_API_KEY;
    if (OPENAI_BASE_URL === undefined) delete process.env.OPENAI_BASE_URL;
    await server.close();
  }
});
