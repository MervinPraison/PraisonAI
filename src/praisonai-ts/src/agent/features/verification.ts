/**
 * The checks written as data in `autonomy.verification` (Python
 * `_build_verification_hooks`, `CommandVerificationHook`, `FileCheckHook`).
 * Loaded by an autonomous run that has such checks only. Node's modules are
 * imported on use: the Agent has to load in a web view as well.
 */
import { splitCommand } from '../../utils/split-command';
import type { VerificationHook, VerificationResult } from './autonomy';

/** Run a command: it passes when the exit code is 0. A string is split into words; no shell runs it (except on Windows). */
export interface CommandCheck {
  name?: string;
  command: string | readonly string[];
  cwd?: string;
  /**
   * Variables for the command. It often runs what the model wrote, so it gets
   * no keys of this process: only PATH, HOME and the like, and these.
   */
  env?: Record<string, string>;
  /** Seconds (default 60). */
  timeout?: number;
  blocking?: boolean;
}

/** Look at a file. */
export interface FileCheck {
  name?: string;
  file: string;
  /** `false`: the file must not exist (default true). */
  exists?: boolean;
  nonEmpty?: boolean;
  contains?: string;
  /** Dotted path of a value in a JSON file, which has to be `equals`. */
  jsonField?: string;
  equals?: unknown;
  blocking?: boolean;
}

const MAX_OUTPUT = 10 * 1024 * 1024;

async function runCommand({ command, cwd, env, timeout = 60 }: CommandCheck, signal?: AbortSignal): Promise<VerificationResult> {
  // Windows gives a line to its shell as it was written.
  const isLine = typeof command === 'string' && process.platform === 'win32';
  const words = isLine ? [command.trim()] : typeof command === 'string' ? splitCommand(command.trim()) : command;
  const [file] = words;
  if (!file) throw new Error('The command is empty');
  const [{ runProcess }, { commandToStart }] = await Promise.all([import('../../tools/local/run-process'), import('../../utils/program-exists')]);
  const start = isLine ? { command: file, args: [], shell: true } : await commandToStart(words, { ...process.env, ...env });
  try {
    // Without its own group, what a stopped command had started would run on.
    const { stdout, stderr, exitCode, stopped } = await runProcess(start.command, start.args, { cwd, env, shell: start.shell, signal, timeoutMs: timeout * 1000, maxOutput: MAX_OUTPUT });
    const output = `${stdout}${stderr}`;
    if (stopped === 'timeout') return { success: false, output: `${output}\nCommand timed out after ${timeout}s`.trim(), error: 'timeout' };
    if (stopped) return { success: false, output: output || 'The command was cancelled', error: 'cancelled' };
    if (exitCode === 0) return { success: true, output, details: { returncode: 0 } };
    return exitCode === null
      ? { success: false, output: output || `${file} was ended by a signal`, error: 'signal' }
      : { success: false, output, details: { returncode: exitCode } };
  } catch (error) {
    return { success: false, output: (error as Error).message, error: (error as Error).message };
  }
}

async function checkFile(check: FileCheck): Promise<VerificationResult> {
  const { file, exists = true, contains, jsonField, equals } = check;
  const fail = (output: string, error: string): VerificationResult => ({ success: false, output, error });
  const { readFile, stat } = await import('fs/promises');
  const found = await stat(file).catch(() => undefined);
  if (!exists) return found?.isFile() ? fail(`File exists but was expected absent: ${file}`, 'exists') : { success: true };
  if (!found?.isFile()) return fail(`File not found: ${file}`, 'not_found');
  if (check.nonEmpty && found.size === 0) return fail(`File is empty: ${file}`, 'empty');
  if (contains === undefined && jsonField === undefined) return { success: true };
  const text = await readFile(file, 'utf8');
  if (contains !== undefined && !text.includes(contains)) return fail(`File ${file} does not contain ${JSON.stringify(contains)}`, 'missing_substring');
  if (jsonField === undefined) return { success: true };
  let value: any;
  try {
    value = JSON.parse(text);
  } catch (error) {
    return fail(`File ${file} is not valid JSON: ${(error as Error).message}`, 'invalid_json');
  }
  for (const part of jsonField.split('.')) value = value !== null && typeof value === 'object' && Object.prototype.hasOwnProperty.call(value, part) ? value[part] : undefined;
  return JSON.stringify(value) === JSON.stringify(equals)
    ? { success: true }
    : fail(`${file}: ${jsonField} is ${JSON.stringify(value)}, expected ${JSON.stringify(equals)}`, 'mismatch');
}

/** The checks for the entries of `autonomy.verification`. Python's `non_empty` and `json_field` are understood. */
export function declaredChecks(entries: ReadonlyArray<CommandCheck | FileCheck>): VerificationHook[] {
  return entries.map((entry) => {
    if ('command' in entry) {
      return { name: entry.name ?? 'command', blocking: entry.blocking, run: (context) => runCommand(entry, context?.signal) };
    }
    const raw = entry as FileCheck & { non_empty?: boolean; json_field?: string };
    const check: FileCheck = { ...raw, nonEmpty: raw.nonEmpty ?? raw.non_empty, jsonField: raw.jsonField ?? raw.json_field };
    return { name: entry.name ?? 'file', blocking: entry.blocking, run: () => checkFile(check) };
  });
}
