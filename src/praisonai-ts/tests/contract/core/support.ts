/**
 * Shared set-up for the contract suite: the real SDK, a real local socket, no
 * way out to the internet, and a list of cases that are known not to pass yet.
 */
// First: it turns off the automatic fake of the openai package.
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { inspect, types } from 'node:util';
import { knownFailures } from './known-failures';
import { blockOutsideNetwork, type NetworkGuard } from './network-guard';

// Before the SDK loads: no real key or address may be picked up from the shell.
for (const name of Object.keys(process.env)) {
  if (/API_KEY|BASE_URL|_TOKEN$|PROXY$/i.test(name)) delete process.env[name];
}
Object.assign(process.env, {
  OPENAI_API_KEY: 'contract-test',
  OPENAI_BASE_URL: 'http://127.0.0.1:9/v1',
  NVIDIA_API_KEY: 'contract-test',
  ANTHROPIC_API_KEY: 'contract-test',
  GOOGLE_API_KEY: 'contract-test',
  GOOGLE_GENERATIVE_AI_API_KEY: 'contract-test',
  PRAISONAI_PARITY_SILENT: '1',
  PRAISONAI_TELEMETRY: 'false',
  PRAISON_VERBOSE: 'false',
});
(globalThis as any).AI_SDK_LOG_WARNINGS = false;

// Jest gives a test file its own `Error`, so an error made by Node itself (an
// aborted fetch, a reset socket) is not `instanceof Error` here, though it is in
// a real program. Clients branch on exactly that, so put the real answer back.
const ordinaryInstance = Function.prototype[Symbol.hasInstance];
Object.defineProperty(Error, Symbol.hasInstance, {
  configurable: true,
  value(this: unknown, value: unknown) {
    if (ordinaryInstance.call(this as Function, value)) return true;
    return this === Error && (types.isNativeError(value) || value instanceof DOMException);
  },
});

// The SDK logs the failures these cases provoke. Quiet for the whole file, as a
// run that a case gave up on may still log after it.
for (const level of ['log', 'info', 'warn', 'error', 'debug'] as const) console[level] = () => undefined;

// eslint-disable-next-line @typescript-eslint/no-var-requires
export const sdk = require('../../../src') as typeof import('../../../src');
export type Agent = InstanceType<typeof sdk.Agent>;

/** The two ways the SDK reaches a model: its own OpenAI client, and the AI SDK. */
export const PATHS = [
  { path: 'openai', llm: 'gpt-4o-mini' },
  { path: 'other provider', llm: 'nvidia-nim/meta/llama-3' },
] as const;

export interface CaseContext {
  /** Start a model server that is closed when the case ends. */
  serve(script: ModelScript): Promise<ModelServer>;
  /** An agent that talks to `server`. */
  agent(server: ModelServer, config?: Record<string, unknown>): Agent;
  /** Everything written to stdout during the case. */
  stdout(): string;
}

let guard: NetworkGuard;
beforeAll(() => {
  guard = blockOutsideNetwork();
});
afterAll(() => guard.restore());

const CASE_LIMIT_MS = 8000;

/**
 * One line of the contract. A case on the known-failures list must fail, and
 * must fail on an `expect`: a crash, a hang or a broken script in the case
 * itself is always an error, so the list cannot hide a test that rotted.
 */
export function contractCase(name: string, run: (context: CaseContext) => Promise<void>): void {
  const known = knownFailures.includes(name);
  test(known ? `${name} (known failure)` : name, async () => {
    const failure = await runCase(run);
    if (!known) {
      if (failure) throw failure;
      return;
    }
    if (!failure) throw new Error(`"${name}" passes now. Delete its line from tests/contract/core/known-failures.ts.`);
    if (!isExpectFailure(failure)) throw failure;
  }, CASE_LIMIT_MS + 1000);
}

async function runCase(run: (context: CaseContext) => Promise<void>): Promise<Error | undefined> {
  const servers: ModelServer[] = [];
  const written: string[] = [];
  const stdout = jest.spyOn(process.stdout, 'write').mockImplementation(((text: unknown) => {
    written.push(String(text));
    return true;
  }) as any);
  const refusedBefore = guard.refused.length;
  let failure: Error | undefined;
  try {
    await within(CASE_LIMIT_MS, run({
      async serve(script) {
        const server = await startModelServer(script);
        servers.push(server);
        return server;
      },
      agent: (server, config = {}) =>
        new sdk.Agent({
          name: 'Agent',
          instructions: 'You are a test agent.',
          llm: 'gpt-4o-mini',
          apiKey: 'contract-test',
          baseURL: server.url,
          verbose: false,
          ...config,
        } as any),
      stdout: () => written.join(''),
    }));
  } catch (error) {
    failure = error as Error;
  } finally {
    stdout.mockRestore();
    await Promise.all(servers.map((server) => server.close()));
  }
  const refused = guard.refused.slice(refusedBefore);
  if (refused.length) return new LeftLocalhost(`The SDK tried to leave 127.0.0.1: ${refused.join(', ')}`);
  return failure;
}

/** The socket was refused before it opened; the case still fails, whatever else it saw. */
export class LeftLocalhost extends Error {}

/** What a known failure may fail on. `LeftLocalhost` is not here: leaving the machine is never expected. */
export const isExpectFailure = (error: any) =>
  error?.matcherResult !== undefined ||
  error?.constructor?.name === 'JestAssertionError';

// ------------------------------------------------------------ small helpers

export const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/** Rejects when `promise` takes longer than `ms`. */
export async function within<T>(ms: number, promise: Promise<T>): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Still waiting after ${ms} ms`)), ms);
  });
  try {
    return await Promise.race([promise, late]);
  } finally {
    clearTimeout(timer);
  }
}

export interface Outcome<T> {
  status: 'resolved' | 'rejected' | 'waiting';
  value?: T;
  error?: any;
  ms: number;
}

/** How a call ended, without throwing; `waiting` when it had not ended after `ms`. */
export async function outcome<T>(call: Promise<T>, ms = 4000): Promise<Outcome<T>> {
  const started = Date.now();
  let timer: NodeJS.Timeout | undefined;
  const result = await Promise.race([
    call.then(
      (value) => ({ status: 'resolved' as const, value }),
      (error) => ({ status: 'rejected' as const, error }),
    ),
    new Promise<{ status: 'waiting' }>((resolve) => {
      timer = setTimeout(() => resolve({ status: 'waiting' }), ms);
    }),
  ]);
  clearTimeout(timer);
  return { ...result, ms: Date.now() - started };
}

/** A promise with its resolver outside. */
export function gate(): { opened: Promise<void>; open: () => void } {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => (open = resolve));
  return { opened, open };
}

/** True when `text` appears anywhere in `value`, at any depth a caller could reach. */
export const mentions = (value: unknown, text: string): boolean =>
  inspect(value, { depth: 6, maxStringLength: null, maxArrayLength: null }).includes(text);

export const lastUserText = (body: any): string => {
  const content = (body.messages ?? []).filter((m: any) => m.role === 'user').at(-1)?.content;
  return typeof content === 'string' ? content : (content ?? []).map((part: any) => part.text ?? '').join('');
};

/** Roles and text of a request, without the system prompt. */
export const conversation = (body: any): string[] =>
  body.messages
    .filter((m: any) => m.role !== 'system')
    .map((m: any) => `${m.role}:${typeof m.content === 'string' ? m.content : lastText(m.content)}`);
const lastText = (content: any) => (content ?? []).map((part: any) => part.text ?? '').join('');

export async function readAll(stream: AsyncIterable<string>): Promise<string> {
  let text = '';
  for await (const piece of stream) text += piece;
  return text;
}

/** What a reader of streamEvents() has on screen at the end. */
export async function readScreen(events: AsyncIterable<any>): Promise<string> {
  let screen = '';
  for await (const event of events) {
    if (event.type === 'text') screen += event.delta;
    // An event that takes back what was shown clears the screen.
    else if (/retry|replace|reset|discard/.test(event.type)) screen = typeof event.text === 'string' ? event.text : '';
    else if (event.type === 'error') throw event.error;
  }
  return screen;
}
