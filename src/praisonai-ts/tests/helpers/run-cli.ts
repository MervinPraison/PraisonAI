/**
 * Run a CLI command as a new process would: nothing in memory is shared with the
 * command before it, only what was saved. PRAISONAI_HOME decides where that is.
 */
export interface CliResult {
  code: number;
  out: string;
  err: string;
  /** The printed output as JSON. */
  json: any;
}

class Exit extends Error {}

/** What the command at work has printed so far. */
export let printed = '';

export function runCli(...argv: string[]): Promise<CliResult> {
  return capture(({ parseArgs, executeCommand }) => executeCommand(parseArgs(argv)));
}

/** The same, from the entry point of the program on. */
export async function runMain(...argv: string[]): Promise<CliResult> {
  const { argv: before, env } = process;
  process.argv = [...before.slice(0, 2), ...argv];
  process.env = { ...env, NODE_DISABLE_COMPILE_CACHE: '1' };
  try {
    return await capture(({ main }) => main());
  } finally {
    process.argv = before;
    process.env = env;
  }
}

async function capture(run: (cli: typeof import('../../src/cli')) => Promise<void>): Promise<CliResult> {
  let code: number | undefined;
  let out = '';
  printed = '';
  let err = '';
  const spies = [
    jest.spyOn(process, 'exit').mockImplementation(((status?: number) => {
      code ??= status ?? 0;
      throw new Exit(`exit ${status}`);
    }) as never),
    // What a command would print after its exit is not output.
    jest.spyOn(console, 'log').mockImplementation((...args) => { if (code === undefined) printed = out += `${args.join(' ')}\n`; }),
    jest.spyOn(console, 'error').mockImplementation((...args) => { if (code === undefined) err += `${args.join(' ')}\n`; }),
    jest.spyOn(process.stdout, 'write').mockImplementation(((text: string) => { if (code === undefined) printed = out += text; return true; }) as never),
  ];
  const exitCode = process.exitCode;
  process.exitCode = undefined;
  try {
    jest.resetModules();
    await run(require('../../src/cli'));
  } catch (error) {
    if (!(error instanceof Exit)) throw error;
  } finally {
    code ??= Number(process.exitCode ?? 0);
    process.exitCode = exitCode;
    spies.forEach((spy) => spy.mockRestore());
  }
  return { code, out, err, get json() { return JSON.parse(out); } };
}
