/**
 * Unit tests for canonical CLI error helpers (`exitWithError`, `exitMissingArg`,
 * `handleCommandError`) and consolidated `EXIT_CODES` usage across commands.
 */
import { ERROR_CODES, exitMissingArg, exitWithError, handleCommandError } from '../../../src/cli/output/errors';
import { EXIT_CODES } from '../../../src/cli/spec/cli-spec';

describe('CLI error helpers', () => {
  let stdout: string[];
  let stderr: string[];

  beforeEach(() => {
    stdout = [];
    stderr = [];
    jest.spyOn(console, 'log').mockImplementation((...args) => { stdout.push(args.join(' ')); });
    jest.spyOn(console, 'error').mockImplementation((...args) => { stderr.push(args.join(' ')); });
    jest.spyOn(process, 'exit').mockImplementation((code) => {
      throw new Error(`EXIT:${code}`);
    });
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('exitMissingArg outputs JSON error and exits with INVALID_ARGUMENTS (2)', async () => {
    await expect(exitMissingArg('json', 'Missing prompt', 'Usage: cmd <prompt>')).rejects.toThrow(`EXIT:${EXIT_CODES.INVALID_ARGUMENTS}`);
    expect(stderr).toEqual([]);
    expect(JSON.parse(stdout.join(''))).toEqual({
      success: false,
      error: {
        code: ERROR_CODES.MISSING_ARG,
        message: 'Missing prompt',
      },
    });
  });

  it('exitMissingArg outputs pretty error plus single or multi-line hint', async () => {
    await expect(exitMissingArg('pretty', 'Missing url', ['Line 1', 'Line 2'])).rejects.toThrow(`EXIT:${EXIT_CODES.INVALID_ARGUMENTS}`);
    expect(stderr.join('\n')).toContain('Missing url');
    expect(stdout).toEqual(['Line 1', 'Line 2']);
  });

  it('exitWithError supports custom code, exitCode, details, and string hint', async () => {
    await expect(
      exitWithError('json', 'Bad provider', {
        code: 'PROVIDER_NOT_FOUND',
        exitCode: EXIT_CODES.AUTH_ERROR,
        details: { provider: 'nope' },
        hint: 'Try openai',
      })
    ).rejects.toThrow(`EXIT:${EXIT_CODES.AUTH_ERROR}`);
    expect(JSON.parse(stdout.join(''))).toEqual({
      success: false,
      error: {
        code: 'PROVIDER_NOT_FOUND',
        message: 'Bad provider',
        details: { provider: 'nope' },
      },
    });
  });

  it('exitWithError prints pretty error and single hint in non-json mode', async () => {
    await expect(
      exitWithError('pretty', 'Unknown subcommand: foo', {
        code: ERROR_CODES.INVALID_ARGS,
        exitCode: EXIT_CODES.INVALID_ARGUMENTS,
        hint: 'Available: a, b',
      })
    ).rejects.toThrow(`EXIT:${EXIT_CODES.INVALID_ARGUMENTS}`);
    expect(stderr.join('\n')).toContain('Unknown subcommand: foo');
    expect(stdout).toEqual(['Available: a, b']);
  });

  it('handleCommandError formats Error and non-Error values consistently', async () => {
    await expect(handleCommandError('json', new Error('boom'))).rejects.toThrow(`EXIT:${EXIT_CODES.RUNTIME_ERROR}`);
    expect(JSON.parse(stdout.join(''))).toEqual({
      success: false,
      error: {
        code: ERROR_CODES.UNKNOWN,
        message: 'boom',
      },
    });

    stdout = [];
    stderr = [];
    await expect(handleCommandError('pretty', 'plain failure')).rejects.toThrow(`EXIT:${EXIT_CODES.RUNTIME_ERROR}`);
    expect(stderr.join('\n')).toContain('plain failure');
  });
});
