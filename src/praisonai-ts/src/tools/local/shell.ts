/**
 * System tools: execute_command, list_processes, kill_process and
 * get_system_info. Same names and arguments as Python (`tools/shell_tools.py`).
 *
 * A command starts in the working folder and runs without a shell, so pipes,
 * redirects and `&&` are refused instead of being passed on as plain text.
 * Running and killing ask for approval every time: an approved command can do
 * whatever the user running this process can.
 */
import * as fs from 'fs';
import * as os from 'os';
import { tool } from '../decorator';
import { buildChildEnv } from '../../utils/child-env';
import type { RunOnPlace } from '../../compute/tool-place';
import { shellQuote } from '../../compute/types';
import { Output, runProcess } from './run-process';
import { Workspace, fields, type LocalToolOptions } from './workspace';

const MAX_TIMEOUT_S = 600;

const SHELL_SYNTAX = ['>>', '<<', '&&', '||', '>', '<', '|', ';', '&', '`', '$(', '\n', '\r'];

/** Split a command line as a shell would, with `~` and `$NAME` filled in from `env`. */
export function splitCommand(command: string, env: Record<string, string>): string[] {
  const words: string[] = [];
  let word: string | undefined;
  let quote = '';
  const refuse = (what: string) => {
    throw new Error(`Commands run without a shell, so ${JSON.stringify(what)} does not work. Run one command at a time, or put it in quotes to use it as text.`);
  };
  for (let i = 0; i < command.length; i++) {
    const char = command[i];
    if (quote === "'") {
      if (char === quote) quote = '';
      else word += char;
      continue;
    }
    const syntax = (quote ? ['`', '$('] : SHELL_SYNTAX).find((token) => command.startsWith(token, i));
    if (syntax) refuse(syntax);
    if (char === '\\' && process.platform !== 'win32' && i + 1 < command.length && (!quote || '"\\$`'.includes(command[i + 1]))) {
      word = (word ?? '') + command[++i];
    } else if (char === '$') {
      const name = /^\$(?:(\w+)|\{(\w+)\})/.exec(command.slice(i, i + 200));
      word = (word ?? '') + (name ? env[name[1] ?? name[2]] ?? '' : char);
      if (name) i += name[0].length - 1;
    } else if (quote) {
      if (char === quote) quote = '';
      else word += char;
    } else if (char === '"' || char === "'") {
      quote = char;
      word ??= '';
    } else if (/\s/.test(char)) {
      if (word !== undefined) words.push(word);
      word = undefined;
    } else if (char === '~' && word === undefined && /^~(?=[/\\\s]|$)/.test(command.slice(i, i + 2))) {
      word = os.homedir();
    } else {
      word = (word ?? '') + char;
    }
  }
  if (quote) throw new Error(`The command has no closing ${quote}`);
  if (word !== undefined) words.push(word);
  if (words.length === 0 || !words[0]) throw new Error('The command is empty');
  return words;
}

type CommandArgs = { command: string; cwd?: string; timeout?: number; max_output_size?: number };

const secondsOf = (timeout: unknown) => Math.min(MAX_TIMEOUT_S, Number(timeout) > 0 ? Number(timeout) : 30);
const outputOf = (size: unknown) => Math.min(200_000, Math.max(200, Number(size) || 10_000));

/** `execute_command` of an agent with `toolsRunOn: 'docker'`: in the container, with a result like that of this computer. */
const commandOnPlace: RunOnPlace = async ({ command, cwd, timeout, max_output_size }, execute, placeName) => {
  if (typeof command !== 'string' || !command.trim()) throw new Error('The command is empty');
  const seconds = secondsOf(timeout);
  const result = await execute(cwd ? `cd -- ${shellQuote(cwd)} && sh -c ${shellQuote(command)}` : command, seconds);
  const cut = (text: string) => {
    const output = new Output(outputOf(max_output_size));
    output.add(text);
    return String(output);
  };
  return {
    stdout: cut(result.stdout),
    stderr: cut(result.stderr),
    exit_code: result.exitCode,
    success: result.exitCode === 0 && !result.timedOut,
    execution_time: result.durationMs / 1000,
    ran_on: placeName,
    ...(result.timedOut && { error: `Stopped after ${seconds} seconds` }),
  };
};

export function shellTools(options: LocalToolOptions | Workspace = {}) {
  const workspace = options instanceof Workspace ? options : new Workspace(options);
  return {
    execute_command: Object.assign(tool({
      name: 'execute_command',
      category: 'system',
      approval: 'critical',
      description: 'Run one command in the working folder and return its output. There is no shell: pipes, redirects, && and ; are not available.',
      parameters: fields({
        command: ['string', 'The command, for example: git status --short'],
        'cwd?': ['string', 'Folder to run it in, inside the working folder'],
        'timeout?': ['number', `Seconds before it is stopped. Default: 30, at most ${MAX_TIMEOUT_S}`],
        'max_output_size?': ['integer', 'Characters of output to return. Default: 10000'],
      }),
      execute: async ({ command, cwd, timeout, max_output_size }: CommandArgs, context) => {
        const folder = cwd ? workspace.resolve(cwd) : workspace.root;
        if (!fs.statSync(folder, { throwIfNoEntry: false })?.isDirectory()) throw new Error(`Folder not found: ${cwd}`);
        const [program, ...args] = splitCommand(command, buildChildEnv());
        const seconds = secondsOf(timeout);
        const started = Date.now();
        let result;
        try {
          result = await runProcess(program, args, {
            cwd: folder,
            timeoutMs: seconds * 1000,
            signal: context?.signal,
            maxOutput: outputOf(max_output_size),
          });
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code === 'ENOENT') throw new Error(`Program not found: ${program}`);
          throw error;
        }
        const { stdout, stderr, exitCode, stopped } = result;
        return {
          stdout,
          stderr,
          exit_code: exitCode,
          success: exitCode === 0 && !stopped,
          execution_time: (Date.now() - started) / 1000,
          ...(stopped && { error: stopped === 'timeout' ? `Stopped after ${seconds} seconds` : 'Stopped because the run was cancelled' }),
        };
      },
    }), { runOnPlace: commandOnPlace }),

    list_processes: tool({
      name: 'list_processes',
      category: 'system',
      restartSafe: true,
      description: 'The running processes, those that use the most memory first.',
      parameters: fields({}),
      execute: async (_: unknown, context) => {
        const run = { timeoutMs: 10_000, signal: context?.signal, maxOutput: 5_000_000 };
        const rows = process.platform === 'win32'
          ? (await runProcess('tasklist', ['/fo', 'csv', '/nh'], run)).stdout.split(/\r?\n/)
            .map((line) => line.split('","').map((cell) => cell.replace(/"/g, '')))
            .filter((cells) => cells.length >= 5)
            .map(([name, pid, , , memory]) => ({ pid: Number(pid), name, memory_kb: Number(memory.replace(/\D/g, '')) }))
          : (await runProcess('ps', ['-A', '-o', 'pid=,rss=,pcpu=,user=,comm='], run)).stdout.split('\n')
            .map((line) => line.trim().match(/^(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(.+)$/))
            .filter((found) => found !== null)
            .map(([, pid, rss, cpu, username, name]) =>
              ({ pid: Number(pid), name, username, memory_kb: Number(rss), cpu_percent: Number(cpu) }));
        return rows.sort((a, b) => b.memory_kb - a.memory_kb).slice(0, 200);
      },
    }),

    kill_process: tool({
      name: 'kill_process',
      category: 'system',
      approval: 'critical',
      parallel: false,
      description: 'Stop a process by its id.',
      parameters: fields({
        pid: ['integer', 'Process id'],
        'force?': ['boolean', 'Kill it at once instead of asking it to end'],
      }),
      execute: ({ pid, force }: { pid: number; force?: boolean }) => {
        // 0 and negative ids mean whole groups of processes, 1 is the system itself.
        if (!Number.isInteger(pid) || pid <= 1) throw new Error(`Invalid process id ${pid}`);
        if (pid === process.pid || pid === process.ppid) throw new Error('This is the process the agent runs in');
        try {
          process.kill(pid, force ? 'SIGKILL' : 'SIGTERM');
        } catch (error) {
          const code = (error as NodeJS.ErrnoException).code;
          throw new Error(code === 'ESRCH' ? `No process with id ${pid}` : code === 'EPERM' ? `Not allowed to stop process ${pid}` : String(error));
        }
        return { success: true, message: `Sent ${force ? 'SIGKILL' : 'SIGTERM'} to process ${pid}` };
      },
    }),

    get_system_info: tool({
      name: 'get_system_info',
      category: 'system',
      restartSafe: true,
      description: 'Platform, processors, memory and disk of this computer.',
      parameters: fields({}),
      execute: async () => {
        const disk = await fs.promises.statfs(workspace.root);
        const total = os.totalmem(), free = os.freemem();
        return {
          platform: process.platform,
          release: os.release(),
          architecture: os.arch(),
          cpu: { cores: os.cpus().length, load_average: os.loadavg() },
          memory: { total, available: free, percent: Math.round((1 - free / total) * 1000) / 10 },
          disk: { total: disk.blocks * disk.bsize, free: disk.bavail * disk.bsize },
          uptime_seconds: Math.round(os.uptime()),
        };
      },
    }),
  };
}
