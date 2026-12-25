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

export async function runCli(...argv: string[]): Promise<CliResult> {
  let code: number | undefined;
  let out = '';
  let err = '';
  const spies = [
    jest.spyOn(process, 'exit').mockImplementation(((status?: number) => {
      code ??= status ?? 0;
      throw new Exit(`exit ${status}`);
    }) as never),
    // What a command would print after its exit is not output.
    jest.spyOn(console, 'log').mockImplementation((...args) => { if (code === undefined) out += `${args.join(' ')}\n`; }),
    jest.spyOn(console, 'error').mockImplementation((...args) => { if (code === undefined) err += `${args.join(' ')}\n`; }),
    jest.spyOn(process.stdout, 'write').mockImplementation(((text: string) => { if (code === undefined) out += text; return true; }) as never),
  ];
  const exitCode = process.exitCode;
  process.exitCode = undefined;
  try {
    jest.resetModules();
    const { parseArgs, executeCommand } = require('../../src/cli') as typeof import('../../src/cli');
    await executeCommand(parseArgs(argv));
  } catch (error) {
    if (!(error instanceof Exit)) throw error;
  } finally {
    code ??= Number(process.exitCode ?? 0);
    process.exitCode = exitCode;
    spies.forEach((spy) => spy.mockRestore());
  }
  return { code, out, err, get json() { return JSON.parse(out); } };
}
