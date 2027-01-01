/**
 * Error normalization for CLI
 * Ensures consistent error codes and messages across implementations
 */

import { EXIT_CODES } from '../spec/cli-spec';
import { formatError, outputJson } from './json';
import * as pretty from './pretty';

export const ERROR_CODES = {
  // General errors
  UNKNOWN: 'UNKNOWN_ERROR',
  INVALID_ARGS: 'INVALID_ARGUMENTS',
  MISSING_ARG: 'MISSING_ARGUMENT',
  INVALID_FLAG: 'INVALID_FLAG',
  
  // Config errors
  CONFIG_NOT_FOUND: 'CONFIG_NOT_FOUND',
  CONFIG_PARSE_ERROR: 'CONFIG_PARSE_ERROR',
  INVALID_PROFILE: 'INVALID_PROFILE',
  
  // Auth errors
  MISSING_API_KEY: 'MISSING_API_KEY',
  INVALID_API_KEY: 'INVALID_API_KEY',
  
  // Network errors
  NETWORK_TIMEOUT: 'NETWORK_TIMEOUT',
  NETWORK_UNREACHABLE: 'NETWORK_UNREACHABLE',
  
  // Runtime errors
  RUNTIME_ERROR: 'RUNTIME_ERROR',
  PROVIDER_ERROR: 'PROVIDER_ERROR',
  MODEL_NOT_FOUND: 'MODEL_NOT_FOUND',
  TOOL_NOT_FOUND: 'TOOL_NOT_FOUND',
  WORKFLOW_ERROR: 'WORKFLOW_ERROR',
  AGENT_ERROR: 'AGENT_ERROR'
} as const;

export type ErrorCode = typeof ERROR_CODES[keyof typeof ERROR_CODES];

export interface CLIError extends Error {
  code: ErrorCode;
  exitCode: number;
  details?: Record<string, unknown>;
}

export function createError(
  code: ErrorCode,
  message: string,
  exitCode: number = EXIT_CODES.RUNTIME_ERROR,
  details?: Record<string, unknown>
): CLIError {
  const error = new Error(message) as CLIError;
  error.code = code;
  error.exitCode = exitCode;
  error.details = details;
  return error;
}

export function isCLIError(error: unknown): error is CLIError {
  return error instanceof Error && 'code' in error && 'exitCode' in error;
}

export function normalizeError(error: unknown): CLIError {
  if (isCLIError(error)) {
    return error;
  }
  
  if (error instanceof Error) {
    // Try to categorize common errors
    const message = error.message.toLowerCase();
    
    if (/api[ _]?key/.test(message) || message.includes('unauthorized') || message.includes('401')) {
      return createError(ERROR_CODES.MISSING_API_KEY, error.message, EXIT_CODES.AUTH_ERROR);
    }
    
    if (message.includes('timeout') || message.includes('timed out')) {
      return createError(ERROR_CODES.NETWORK_TIMEOUT, error.message, EXIT_CODES.NETWORK_ERROR);
    }
    
    if (message.includes('network') || message.includes('connection error') || message.includes('econnrefused') || message.includes('enotfound')) {
      return createError(ERROR_CODES.NETWORK_UNREACHABLE, error.message, EXIT_CODES.NETWORK_ERROR);
    }
    
    if (message.includes('config') || message.includes('configuration')) {
      return createError(ERROR_CODES.CONFIG_PARSE_ERROR, error.message, EXIT_CODES.CONFIG_ERROR);
    }
    
    return createError(ERROR_CODES.UNKNOWN, error.message);
  }
  
  return createError(ERROR_CODES.UNKNOWN, String(error));
}

export function formatCLIError(error: CLIError) {
  return formatError(error.code, error.message, error.details);
}

/**
 * Report an uncaught command error (JSON error object or pretty message) and exit.
 */
export async function handleCommandError(outputFormat: string, error: unknown): Promise<never> {
  if (outputFormat === 'json') {
    outputJson(formatError(ERROR_CODES.UNKNOWN, error instanceof Error ? error.message : String(error)));
  } else {
    await pretty.error(error instanceof Error ? error.message : String(error));
  }
  process.exit(EXIT_CODES.RUNTIME_ERROR);
}

/** Report what stopped a command, and exit with the code that fits the error. `verbose` shows the stack too. */
export async function exitWithNormalizedError(
  outputFormat: string,
  error: unknown,
  { verbose, details }: { verbose?: boolean; details?: Record<string, unknown> } = {}
): Promise<never> {
  const cliError = normalizeError(error);
  if (outputFormat === 'json') {
    outputJson(formatError(cliError.code, cliError.message, details ? { ...cliError.details, ...details } : cliError.details));
  } else {
    await pretty.error(cliError.message);
    if (verbose && error instanceof Error && error.stack) await pretty.dim(error.stack);
  }
  process.exit(cliError.exitCode);
}

/** Report a problem the command found itself, in the chosen output format, and exit. */
export async function exitWithError(
  outputFormat: string,
  message: string,
  { code = ERROR_CODES.UNKNOWN, exitCode = EXIT_CODES.RUNTIME_ERROR, hint, details }: {
    code?: ErrorCode | (string & {});
    exitCode?: number;
    hint?: string | string[];
    details?: Record<string, unknown>;
  } = {}
): Promise<never> {
  if (outputFormat === 'json') {
    outputJson(formatError(code, message, details));
  } else {
    await pretty.error(message);
    if (hint) {
      for (const line of Array.isArray(hint) ? hint : [hint]) {
        await pretty.dim(line);
      }
    }
  }
  process.exit(exitCode);
}

/** `exitWithError` for an argument that was left out. */
export function exitMissingArg(
  outputFormat: string,
  message: string,
  hint?: string | string[]
): Promise<never> {
  return exitWithError(outputFormat, message, {
    code: ERROR_CODES.MISSING_ARG,
    exitCode: EXIT_CODES.INVALID_ARGUMENTS,
    hint,
  });
}

/** Report a problem and exit, for a command whose JSON is plain `{ success, error }`. */
export function fail(message: string, isJson: boolean): never {
  if (isJson) console.log(JSON.stringify({ success: false, error: message }));
  else console.error(`Error: ${message}`);
  process.exit(EXIT_CODES.RUNTIME_ERROR);
}
