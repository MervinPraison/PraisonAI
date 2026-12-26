/**
 * Code Mode Tool
 * 
 * Transform MCP tools and AI SDK tools into code-mode execution.
 * Allows writing code to a sandbox FS, importing tools, and running them.
 */

import { Worker } from 'node:worker_threads';
import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { timerDelay } from '../../utils/timers';

export const CODE_MODE_METADATA: ToolMetadata = {
  id: 'code-mode',
  displayName: 'Code Mode',
  description: 'Execute code that can import and use other tools in a sandboxed environment',
  tags: ['sandbox', 'code', 'mcp', 'tools'],
  requiredEnv: [],
  optionalEnv: [],
  install: {
    npm: '# Built-in, no installation required',
    pnpm: '# Built-in, no installation required',
    yarn: '# Built-in, no installation required',
    bun: '# Built-in, no installation required',
  },
  docsSlug: 'tools/code-mode',
  capabilities: {
    sandbox: true,
    code: true,
  },
  packageName: 'praisonai', // Built-in
  needsPackage: false,
};

export interface CodeModeConfig {
  /** Not used: the code can import nothing. */
  allowedTools?: string[];
  /** Blocked tools that cannot be imported */
  blockedTools?: string[];
  /** Enable network access (default: false) */
  allowNetwork?: boolean;
  /** Not used: the code sees no real files, only the `files` it is given. */
  allowedPaths?: string[];
  /** Execution timeout in ms (default: 30000) */
  timeoutMs?: number;
  /** Maximum memory in MB (default: 128) */
  maxMemoryMb?: number;
}

export interface CodeModeInput {
  /** Code to execute */
  code: string;
  /** Files to write to the sandbox before execution */
  files?: Record<string, string>;
  /** Environment variables for execution */
  env?: Record<string, string>;
}

export interface CodeModeResult {
  /** Execution output */
  output: string;
  /** Standard output */
  stdout: string;
  /** Standard error */
  stderr: string;
  /** Exit code */
  exitCode: number;
  /** Files created/modified during execution */
  files?: Record<string, string>;
  /** Execution success */
  success: boolean;
  /** Error message if failed */
  error?: string;
}

/**
 * Source run inside the context before user code. It captures intrinsics so
 * later tampering by user code cannot change how results are reported, and
 * returns a reporter that yields a JSON string.
 */
function buildSetupSource(envJson: string, filesJson: string): string {
  return `(function () {
  'use strict';
  var g = globalThis, toStr = String, parse = JSON.parse, stringify = JSON.stringify;
  var apply = Reflect.apply, then = Promise.prototype.then, define = Object.defineProperty, create = Object.create;
  var out = [], err = [], state = create(null);
  Object.setPrototypeOf(g, Object.prototype);
  state.done = false;
  function text(v) { try { return toStr(v); } catch (e) { return '[unprintable]'; } }
  function line(args) { var s = ''; for (var i = 0; i < args.length; i++) s += (i ? ' ' : '') + text(args[i]); return s; }
  function lines(list) { var s = ''; for (var i = 0; i < list.length; i++) s += (i ? '\\n' : '') + list[i]; return s; }
  g.console = {
    log: function () { out[out.length] = line(arguments); },
    error: function () { err[err.length] = line(arguments); },
    warn: function () { err[err.length] = line(arguments); }
  };
  g.__dirname = '/sandbox';
  g.__filename = '/sandbox/index.js';
  g.env = parse(${JSON.stringify(envJson)});
  g.files = parse(${JSON.stringify(filesJson)});
  define(g, '__praisonSettle', { value: function (p) {
    apply(then, p, [
      function (v) { state.done = true; state.ok = true; state.value = (v === undefined || v === null) ? '' : text(v); },
      function (e) {
        var m;
        try { m = e && typeof e === 'object' && 'message' in e ? e.message : e; } catch (x) { m = undefined; }
        state.done = true; state.ok = false; state.error = text(m);
      }
    ]);
  } });
  return function () {
    var r = create(null);
    r.done = state.done; r.ok = state.ok === true; r.value = state.value; r.error = state.error;
    r.stdout = lines(out); r.stderr = lines(err);
    return stringify(r);
  };
})()`;
}

const CODE_WORKER_SOURCE = `
const { parentPort, workerData } = require('node:worker_threads');
const { createContext, runInContext } = require('node:vm');
try {
  const context = createContext(Object.create(null), {
    codeGeneration: { strings: false, wasm: false },
    microtaskMode: 'afterEvaluate',
  });
  const report = runInContext(workerData.setup, context);
  runInContext(workerData.source, context);
  parentPort.postMessage(report());
} catch (error) {
  parentPort.postMessage(JSON.stringify({
    done: true, ok: false,
    error: error instanceof Error ? error.message : 'Code execution failed',
  }));
}`;

async function runCodeWorker(setup: string, source: string, timeoutMs: number, maxMemoryMb: number): Promise<unknown> {
  const worker = new Worker(CODE_WORKER_SOURCE, {
    eval: true,
    workerData: { setup, source },
    env: {},
    execArgv: [],
    resourceLimits: { maxOldGenerationSizeMb: maxMemoryMb },
  });
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await new Promise((resolve, reject) => {
      worker.once('message', resolve);
      worker.once('error', reject);
      worker.once('exit', () => reject(new Error('Code execution failed')));
      timer = setTimeout(() => reject(new Error('Execution timeout')), timerDelay(timeoutMs));
    });
  } finally {
    clearTimeout(timer);
    await worker.terminate();
  }
}

/**
 * Create a Code Mode tool.
 *
 * Runs code in a Node.js `vm` context. This is a guard rail that reduces
 * accidents, not an isolation boundary: use a `praisonai-sandbox` backend
 * for untrusted code.
 */
export function codeMode(config?: CodeModeConfig): PraisonTool<CodeModeInput, CodeModeResult> {
  const settings = {
    allowNetwork: false,
    timeoutMs: 30000,
    maxMemoryMb: 128,
    ...config,
  };

  return {
    name: 'codeMode',
    description: 'Execute code in a sandboxed environment with access to imported tools. Write files, run code, and get results.',
    parameters: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'The code to execute',
        },
        files: {
          type: 'object',
          description: 'Files to write to the sandbox before execution (path -> content)',
        },
        env: {
          type: 'object',
          description: 'Environment variables for execution',
        },
      },
      required: ['code'],
    },
    execute: async (input: CodeModeInput, context?: ToolExecutionContext): Promise<CodeModeResult> => {
      const { code, files, env } = input;

      // Validate code doesn't contain blocked patterns
      const blockedPatterns = [
        /require\s*\(\s*['"]child_process['"]\s*\)/,
        /require\s*\(\s*['"]fs['"]\s*\)/,
        /import\s+.*from\s+['"]child_process['"]/,
        /process\.exit/,
        /eval\s*\(/,
        /Function\s*\(/,
        /\.constructor/,
        /globalThis/,
        /\bprocess\b/,
      ];

      if (!settings.allowNetwork) {
        blockedPatterns.push(
          /require\s*\(\s*['"]http['"]\s*\)/,
          /require\s*\(\s*['"]https['"]\s*\)/,
          /require\s*\(\s*['"]net['"]\s*\)/,
          /fetch\s*\(/,
        );
      }

      for (const pattern of blockedPatterns) {
        if (pattern.test(code)) {
          return {
            output: '',
            stdout: '',
            stderr: `Blocked pattern detected: ${pattern.source}`,
            exitCode: 1,
            success: false,
            error: 'Code contains blocked patterns for security',
          };
        }
      }

      // Check for blocked tools
      if (settings.blockedTools && settings.blockedTools.length > 0) {
        for (const tool of settings.blockedTools) {
          if (code.includes(tool)) {
            return {
              output: '',
              stdout: '',
              stderr: `Blocked tool: ${tool}`,
              exitCode: 1,
              success: false,
              error: `Tool "${tool}" is not allowed`,
            };
          }
        }
      }

      // Guard rail, not isolation (see SECURITY.md). No host-realm function or
      // object enters the context: console, env and files are built inside it,
      // only strings cross the boundary, and microtasks run under the timeout.
      const fail = (message: string): CodeModeResult => ({
        output: '', stdout: '', stderr: message, exitCode: 1, success: false, error: message,
      });
      try {
        // Terminate the worker from the parent instead of interrupting the
        // VM's microtask handling on the host event loop.
        const raw = await runCodeWorker(
          buildSetupSource(JSON.stringify(env || {}), JSON.stringify(files || {})),
          `__praisonSettle((async function() { ${code} })());`,
          settings.timeoutMs,
          settings.maxMemoryMb,
        );
        const state = typeof raw === 'string' ? JSON.parse(raw) : null;
        if (!state || typeof state !== 'object') return fail('Code execution failed');
        const stdout = typeof state.stdout === 'string' ? state.stdout : '';
        const stderr = typeof state.stderr === 'string' ? state.stderr : '';
        if (!state.done) {
          return { ...fail('Execution did not complete: awaited a promise that never settles'), stdout };
        }
        if (!state.ok) {
          const message = typeof state.error === 'string' ? state.error : 'Code execution failed';
          return { ...fail(message), stdout, stderr: stderr ? `${stderr}\n${message}` : message };
        }
        return {
          output: typeof state.value === 'string' ? state.value : '',
          stdout,
          stderr,
          exitCode: 0,
          success: true,
        };
      } catch (error) {
        // Only trust messages from host-realm errors (compile errors, timeouts);
        // stringifying a value thrown from the context would run its code here.
        return fail(error instanceof Error ? error.message : 'Code execution failed');
      }
    },
  };
}

/**
 * Factory function for registry
 */
export function createCodeModeTool(config?: CodeModeConfig): PraisonTool<unknown, unknown> {
  return codeMode(config) as PraisonTool<unknown, unknown>;
}
