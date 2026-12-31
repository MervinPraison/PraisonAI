/**
 * Running the tool calls of one model reply (Python parity:
 * `tools/call_executor.py` `ParallelToolCallExecutor`, `tools/path_overlap.py`).
 *
 * Calls are begun in the model's order, so hooks and approval questions come
 * one at a time, and up to five then run together. A round whose calls touch
 * the same files, or a call that must run alone, keeps the model's order.
 */
import { resolveUnderlyingCall } from './tool-search-option';

/** Python `ParallelToolCallExecutor(max_workers=5)`. */
export const MAX_TOOLS_TOGETHER = 5;

/** Tools that run commands or code: what they touch cannot be read from the arguments. */
const SHELL_TOOLS = new Set([
  'execute_command', 'acp_execute_command', 'execute_code', 'executeCode', 'codeMode', 'computer_execute',
]);
const WRITE_HINT = /write|edit|patch|create|save|update|delete|remove|mkdir|rmdir|move|copy|persist|modify|append|skill_manage/;
const READ_NAME = /^(read|get|fetch|load|list|ls|search|find|query|select|scan|inspect|view|show|describe|head|tail|cat)(_|$)/;
const PATH_ARGS = new Set([
  'path', 'file_path', 'filePath', 'filepath', 'dst', 'dest', 'destination', 'target', 'source', 'src', 'output',
  'output_path', 'outputPath', 'filename', 'file', 'directory', 'dir', 'folder',
]);
const PAYLOAD_ARGS = new Set(['content', 'data', 'text', 'body', 'patch', 'diff', 'value']);

interface PlannedCall { name: string; args: Record<string, unknown> }

/** readFile and read_file are the same name. */
const plainName = (name: string): string => name.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase();

/** Whether a tool only reads, going by its name. */
export const isReadTool = (name: string): boolean => READ_NAME.test(plainName(name));

function mayWrite({ name, args }: PlannedCall): boolean {
  if (SHELL_TOOLS.has(name)) return true;
  if (isReadTool(name)) return false;
  const plain = plainName(name);
  if (WRITE_HINT.test(plain)) return true;
  const given = Object.keys(args);
  return given.some((a) => PATH_ARGS.has(a)) && given.some((a) => PAYLOAD_ARGS.has(a));
}

/** Absolute, without `.` and `..`, in one case: some file systems ignore it. */
function normalisePath(path: string): string {
  let full = path.trim().replace(/\\/g, '/');
  if (!/^(\/|[a-z]:\/)/i.test(full)) {
    const cwd = typeof process !== 'undefined' && typeof process.cwd === 'function' ? process.cwd() : '';
    full = `${cwd.replace(/\\/g, '/')}/${full}`;
  }
  const parts: string[] = [];
  for (const part of full.toLowerCase().split('/')) {
    if (part === '..') parts.pop();
    else if (part && part !== '.') parts.push(part);
  }
  return `/${parts.join('/')}`;
}

const overlap = (a: string, b: string) => a === b || a === '/' || b === '/' || a.startsWith(`${b}/`) || b.startsWith(`${a}/`);

/**
 * Whether two calls of a round could disturb each other. Python compares the
 * paths of writes only; a read next to a write of the same file counts here too.
 */
function touchSameFiles(calls: PlannedCall[]): boolean {
  const writes = calls.map(mayWrite);
  const writers = writes.filter(Boolean).length;
  if (writers === 0) return false;
  if (writers > 1 && calls.some((c) => SHELL_TOOLS.has(c.name))) return true;
  const paths = calls.map(({ args }) => Object.keys(args)
    .filter((a) => PATH_ARGS.has(a))
    .map((a) => args[a])
    .filter((p): p is string => typeof p === 'string' && p.trim() !== '')
    .map(normalisePath));
  return calls.some((_, i) => writes[i] && calls.some((__, j) =>
    j !== i && paths[i].some((p) => paths[j].some((q) => overlap(p, q)))));
}

/** Which calls of a round run alone, by position. `runsAlone` answers for one tool. */
export function planToolRound(toolCalls: readonly any[], runsAlone: (name: string) => boolean): (at: number) => boolean {
  // One call has nothing beside it to disturb.
  if (toolCalls.length < 2) return () => false;
  const calls = toolCalls.map((call): PlannedCall => {
    const { name, arguments: json } = call.function;
    try {
      const args = JSON.parse(json);
      // Arguments that are not an object are refused later, before anything runs.
      if (args && typeof args === 'object') return resolveUnderlyingCall(name, args);
    } catch { /* the same */ }
    return { name, args: {} };
  });
  if (touchSameFiles(calls)) return () => true;
  const alone = calls.map(({ name }) => runsAlone(name));
  return (at) => alone[at];
}

/**
 * Begin `count` calls in order and run what each `begin` returns, together
 * where allowed. Rejects as soon as `signal` aborts, whatever is still running.
 * On any other failure nothing new begins, and the calls in progress end first.
 */
export async function runToolRound(
  count: number,
  alone: (at: number) => boolean,
  begin: (at: number) => Promise<(() => Promise<void>) | undefined>,
  signal?: AbortSignal,
): Promise<void> {
  const running = new Set<Promise<void>>();
  const failures: unknown[] = [];
  let stop: (() => void) | undefined;
  const cancelled = signal && new Promise<never>((_, reject) => {
    stop = () => reject(signal.reason ?? new Error('The operation was aborted'));
    if (signal.aborted) stop();
    else signal.addEventListener('abort', stop, { once: true });
  });
  cancelled?.catch(() => undefined);
  const unlessCancelled = <T>(work: Promise<T>): Promise<T> => (cancelled ? Promise.race([work, cancelled]) : work);

  try {
    for (let at = 0; at < count && !failures.length; at++) {
      const only = alone(at);
      while (running.size >= (only ? 1 : MAX_TOOLS_TOGETHER)) await unlessCancelled(Promise.race(running));
      if (failures.length) break;
      const run = await unlessCancelled(begin(at)).catch((error) => {
        if (signal?.aborted) throw error;
        failures.push(error);
      });
      if (!run) continue;
      const task: Promise<void> = run()
        .catch((error) => { failures.push(error); })
        .then(() => { running.delete(task); });
      running.add(task);
      if (only) await unlessCancelled(task);
    }
    if (running.size) await unlessCancelled(Promise.all(running));
  } finally {
    if (stop) signal!.removeEventListener('abort', stop);
  }
  if (failures.length) throw failures[0];
}
