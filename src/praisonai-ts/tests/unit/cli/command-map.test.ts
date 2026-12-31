import fs from 'fs';
import path from 'path';
import { COMMANDS, validateCommand } from '../../../src/cli/spec/cli-spec';
import { executeCommand } from '../../../src/cli';
import { loadCommand } from '../../../src/cli/runtime/lazy';
import * as pretty from '../../../src/cli/output/pretty';

const { COMMAND_LOADERS } = require('../../../src/cli/runtime/command-map');

describe('the command map', () => {
  it('holds every command of the spec, and every command file', () => {
    const files = fs.readdirSync(path.join(__dirname, '../../../src/cli/commands')).map((f) => f.replace(/\.ts$/, ''));
    expect(Object.keys(COMMAND_LOADERS).sort()).toEqual(Object.keys(COMMANDS).sort());
    expect(Object.keys(COMMAND_LOADERS).sort()).toEqual(files.sort());
  });

  it('loads a module that can run', async () => {
    expect(typeof (await loadCommand('version')).execute).toBe('function');
  });

  it.each(['toString', '__proto__', 'constructor', '../index', 'nosuch'])('does not know the command %j', async (command) => {
    expect(validateCommand(command)).toBe(false);
    await expect(loadCommand(command)).rejects.toThrow(/Unknown command/);
    const exit = jest.spyOn(process, 'exit').mockImplementation(((code: number) => { throw new Error(`exit ${code}`); }) as never);
    const print = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    await expect(executeCommand({ command, args: [], options: {} })).rejects.toThrow('exit 2');
    expect(print.mock.calls[0][0]).toContain(`Unknown command '${command}'`);
    exit.mockRestore();
    print.mockRestore();
  });
});

describe('colours', () => {
  const saved = { ...process.env };
  const tty = process.stdout.isTTY;
  let printed: string[];
  beforeEach(() => {
    printed = [];
    delete process.env.NO_COLOR;
    delete process.env.FORCE_COLOR;
    process.env.TERM = 'xterm';
    jest.spyOn(console, 'log').mockImplementation((line) => { printed.push(String(line)); });
  });
  afterEach(() => {
    jest.restoreAllMocks();
    process.env = { ...saved };
    process.stdout.isTTY = tty;
  });
  // No colour package may be needed.
  for (const name of ['chalk', 'boxen', 'ora', 'figlet']) {
    jest.doMock(name, () => { throw new Error(`${name} is not installed`); }, { virtual: true });
  }

  it.each([
    [true, {}, true],
    [false, {}, false],
    [false, { FORCE_COLOR: '1' }, true],
    [true, { NO_COLOR: '1' }, false],
    [true, { TERM: 'dumb' }, false],
  ] as const)('terminal: %j, environment: %j', async (terminal, env, coloured) => {
    process.stdout.isTTY = terminal as never;
    Object.assign(process.env, env);
    await pretty.success('saved');
    await pretty.keyValue({ a: 1 });
    expect(printed).toEqual(coloured
      ? ['\x1b[32m✓\x1b[39m saved', '  \x1b[36ma\x1b[39m  1']
      : ['✓ saved', '  a  1']);
  });

  it('prints a table', () => {
    pretty.table(['Name', 'N'], [['one', '1'], ['longer', '2']]);
    expect(printed).toEqual(['Name    N', '-'.repeat(9), 'one     1', 'longer  2']);
  });
});
