/**
 * Says which options of `new Agent({...})`, or of one call, nothing reads. Loaded only when
 * there is a key that does not look like an option, so a normal agent does not pay for this list.
 */
import { suggest_similar } from '../../config';
import { connectionOf } from '../../llm/openaiClientOptions';
import { silenced } from '../../utils/parity-notice';
import type { AgentOptions } from '../options';
import { RUN_OPTIONS, type OnlySomeRead } from './chat-options';
import { MODEL_OPTIONS, OTHER_NAMES } from './model-settings';

const OPTIONS = Object.keys({
  apiKey: 1, approval: 1, attribution: 1, auth: 1, autoPersist: 1, autoRestore: 1, autonomy: 1, backend: 1, backstory: 1, baseURL: 1,
  cache: 1, cacheTTL: 1, context: 1, db: 1, durable: 1, fetch: 1, goal: 1, guardrails: 1, handoffs: 1, historyLimit: 1, hooks: 1,
  instructions: 1, journalPath: 1, knowledge: 1, learn: 1, llm: 1, markdown: 1, maxBudget: 1, maxExecutionTime: 1, maxGuardrailRetries: 1,
  maxIterations: 1, maxToolCallsPerTurn: 1, memory: 1, messageSteering: 1, model: 1, name: 1, onApproval: 1, onBudgetExceeded: 1,
  output: 1, outputContinuation: 1, outputSchema: 1, outputSchemaName: 1, planning: 1, pretty: 1, reasoningEffort: 1, reflection: 1, retry: 1,
  role: 1, rules: 1, runId: 1, runOn: 1, runtime: 1, sandbox: 1, selfImprove: 1, sessionId: 1, signal: 1, skills: 1,
  stream: 1, telemetry: 1, templates: 1, toolConfig: 1, toolFunctions: 1, toolSearch: 1, tools: 1, toolsRunOn: 1,
  toolsets: 1, verbose: 1, web: 1,
} satisfies Record<keyof AgentOptions, 1>);

/** Where to go from names that no spelling check would find. */
const INSTEAD: Record<string, string> = {
  security: 'approval, guardrails or sandbox',
  middleware: 'hooks',
  callbacks: 'hooks',
  system: 'instructions',
  prompt: 'instructions',
  systemprompt: 'instructions',
  description: 'instructions',
  messages: 'agent.setHistory()',
  history: 'agent.setHistory()',
  mcp: 'tools',
  mcpservers: 'tools',
  functions: 'tools',
  maxsteps: 'maxIterations',
  maxturns: 'maxIterations',
  timeout: 'maxExecutionTime (seconds)',
  maxretries: 'retry: { maxRetries }',
};

/** The same for one call. */
const INSTEAD_IN_CALL: Record<string, string> = {
  ontoken: 'agent.start(prompt, options, onToken) or agent.stream()',
  onevent: 'agent.streamEvents()',
  abortsignal: 'signal',
  canceltoken: 'signal',
  timeout: 'signal: AbortSignal.timeout(milliseconds)',
  images: 'attachments',
  files: 'attachments',
  schema: 'output',
  responseformat: 'output',
  verbose: 'output',
};

const plainly = (key: string) => key.replace(/_/g, '').toLowerCase();
const sameName = (key: string, options: Iterable<string>) => [...options].find((option) => option.toLowerCase() === plainly(key));
const own = (names: Record<string, string>, key: string) => (Object.prototype.hasOwnProperty.call(names, key) ? names[key] : undefined);

/** The option that `key` is a misspelling of. */
function similar(key: string, options: Iterable<string>): string | undefined {
  const plain = plainly(key);
  const difference = (option: string) => Math.abs(option.length - plain.length);
  return suggest_similar(plain, [...options], plain.length < 5 ? 1 : 2).sort((a, b) => difference(a) - difference(b))[0];
}

/** What to write instead of `key` in `new Agent({ ... })`. */
function forAgent(key: string): string | undefined {
  const option = sameName(key, OPTIONS);
  if (option) return option;
  const setting = sameName(key, MODEL_OPTIONS);
  if (setting) return `llm: { model, ${setting} }`;
  const instead = own(INSTEAD, plainly(key));
  if (instead) return instead;
  const ofCall = sameName(key, RUN_OPTIONS);
  return ofCall ? `agent.start(prompt, { ${ofCall} })` : similar(key, OPTIONS);
}

/** What to write instead of `key` in the options of one call. */
function forCall(key: string): string | undefined {
  const known = sameName(key, RUN_OPTIONS) ?? own(INSTEAD_IN_CALL, plainly(key));
  if (known) return known;
  const setting = sameName(key, MODEL_OPTIONS);
  if (setting) return `new Agent({ llm: { model, ${setting} } })`;
  const ofAgent = sameName(key, OPTIONS);
  if (ofAgent) return `new Agent({ ${ofAgent} })`;
  const misspelt = similar(key, RUN_OPTIONS);
  if (misspelt) return misspelt;
  const instead = own(INSTEAD, plainly(key)) ?? similar(key, OPTIONS);
  return instead && (instead.startsWith('agent.') ? instead : `new Agent({ ${instead} })`);
}

const said = new Set<string>();

/** Each is said once: a server makes an Agent, or a call, for every request. */
function say(where: string, key: string, text: string): void {
  if (said.has(where + key)) return;
  said.add(where + key);
  console.warn(`[praisonai] ${where}: ${text}`);
}

const hint = (option: string | undefined, options: Iterable<string>) =>
  option ? `Did you mean ${option}?` : `Options: ${[...options].join(', ')}`;

export function reportUnknownOptions(config: object): void {
  if (silenced()) return;
  for (const [key, value] of Object.entries(config)) {
    if (key === 'rules' && typeof value === 'string') {
      say('Agent', key, 'a text as rules has no effect. Put it in instructions, or pass true, Rule[] or a RulesManager.');
    }
    // `checkModelSettings` has spoken of its names; `connectionOf` reads other names of the key and the address.
    if (value === undefined || OPTIONS.includes(key) || MODEL_OPTIONS.includes(key) || key in OTHER_NAMES || Object.values(connectionOf({ [key]: '?' })).includes('?')) continue;
    say('Agent', key, `nothing reads the option "${key}". ${hint(forAgent(key), OPTIONS)}`);
  }
}

/** The same for what comes after the prompt in `agent.start('Hi', { ... })`. */
export function reportUnknownRunOptions(options: object, notHere: OnlySomeRead = []): void {
  if (silenced()) return;
  const where = 'Options of one call';
  if (typeof options === 'function') {
    return say(where, 'function', 'a function in their place has no effect. Write agent.start(prompt, options, onToken).');
  }
  for (const name of notHere) {
    if ((options as Record<string, unknown>)[name]) say(where, name, `${name} has no effect here. Use ${name === 'errorsAsNull' ? 'agent.chat()' : 'agent.run(), start() or chat()'}.`);
  }
  if ('aborted' in options) return say(where, 'signal', 'a signal in their place has no effect. Write { signal }.');
  for (const [key, value] of Object.entries(options)) {
    if (value === undefined || RUN_OPTIONS.has(key)) continue;
    say(where, key, `nothing reads "${key}". ${hint(forCall(key), RUN_OPTIONS)}`);
  }
}
