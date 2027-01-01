/**
 * Unit tests for canonical CLI error helpers (`exitWithError`, `exitMissingArg`,
 * `handleCommandError`) and consolidated `EXIT_CODES` usage across commands.
 */
import { ERROR_CODES, exitMissingArg, exitWithError, handleCommandError } from '../../../src/cli/output/errors';
import * as pretty from '../../../src/cli/output/pretty';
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

  it('exitMissingArg outputs JSON error without invoking text hint and exits with INVALID_ARGUMENTS (2)', async () => {
    const hint = jest.fn();
    await expect(exitMissingArg('json', 'Missing prompt', hint)).rejects.toThrow(`EXIT:${EXIT_CODES.INVALID_ARGUMENTS}`);
    expect(hint).not.toHaveBeenCalled();
    expect(stderr).toEqual([]);
    expect(JSON.parse(stdout.join(''))).toEqual({
      success: false,
      error: {
        code: ERROR_CODES.MISSING_ARG,
        message: 'Missing prompt',
      },
    });
  });

  it('exitMissingArg outputs pretty error and awaits hint callback in text mode', async () => {
    await expect(exitMissingArg('pretty', 'Missing url', async () => {
      await pretty.dim('Line 1');
      await pretty.dim('Line 2');
    })).rejects.toThrow(`EXIT:${EXIT_CODES.INVALID_ARGUMENTS}`);
    expect(stderr.join('\n')).toContain('Missing url');
    expect(stdout).toEqual(['Line 1', 'Line 2']);
  });

  it('exitWithError supports custom ErrorCode and exitCode in JSON mode without invoking hint', async () => {
    const hint = jest.fn();
    await expect(
      exitWithError('json', 'Bad provider', {
        code: ERROR_CODES.PROVIDER_ERROR,
        exitCode: EXIT_CODES.AUTH_ERROR,
        hint,
      })
    ).rejects.toThrow(`EXIT:${EXIT_CODES.AUTH_ERROR}`);
    expect(hint).not.toHaveBeenCalled();
    expect(JSON.parse(stdout.join(''))).toEqual({
      success: false,
      error: {
        code: ERROR_CODES.PROVIDER_ERROR,
        message: 'Bad provider',
      },
    });
  });

  it('exitWithError prints pretty error and invokes hint callback in non-json mode', async () => {
    await expect(
      exitWithError('pretty', 'Unknown subcommand: foo', {
        code: ERROR_CODES.INVALID_ARGS,
        exitCode: EXIT_CODES.INVALID_ARGUMENTS,
        hint: () => pretty.plain('Available: a, b'),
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
