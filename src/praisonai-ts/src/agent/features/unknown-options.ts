/**
 * Says which options of `new Agent({...})` nothing reads. Loaded only when there is a key
 * that does not look like an option, so a normal agent does not pay for this list.
 */
import { suggest_similar } from '../../config';
import { connectionOf } from '../../llm/openaiClientOptions';
import { silenced } from '../../utils/parity-notice';
import type { SimpleAgentConfig } from '../simple';
import { MODEL_OPTIONS, OTHER_NAMES } from './model-settings';

const OPTIONS = Object.keys({
  apiKey: 1, approval: 1, attribution: 1, auth: 1, autoPersist: 1, autoRestore: 1, autonomy: 1, backend: 1, backstory: 1, baseURL: 1,
  cache: 1, cacheTTL: 1, context: 1, db: 1, fetch: 1, goal: 1, guardrails: 1, handoffs: 1, historyLimit: 1, hooks: 1,
  instructions: 1, knowledge: 1, learn: 1, llm: 1, markdown: 1, maxBudget: 1, maxExecutionTime: 1, maxGuardrailRetries: 1,
  maxIterations: 1, maxToolCallsPerTurn: 1, memory: 1, messageSteering: 1, model: 1, name: 1, onBudgetExceeded: 1,
  output: 1, outputSchema: 1, outputSchemaName: 1, planning: 1, pretty: 1, reasoningEffort: 1, reflection: 1, retry: 1,
  role: 1, rules: 1, runId: 1, runOn: 1, runtime: 1, sandbox: 1, selfImprove: 1, sessionId: 1, signal: 1, skills: 1,
  stream: 1, telemetry: 1, templates: 1, toolConfig: 1, toolFunctions: 1, toolSearch: 1, tools: 1, toolsRunOn: 1,
  toolsets: 1, verbose: 1, web: 1,
} satisfies Record<keyof SimpleAgentConfig, 1>);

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

function nearest(key: string): string | undefined {
  const plain = key.replace(/_/g, '').toLowerCase();
  const same = (option: string) => option.toLowerCase() === plain;
  const option = OPTIONS.find(same);
  if (option) return option;
  const setting = MODEL_OPTIONS.find(same);
  if (setting) return `llm: { model, ${setting} }`;
  if (Object.prototype.hasOwnProperty.call(INSTEAD, plain)) return INSTEAD[plain];
  const difference = (option: string) => Math.abs(option.length - plain.length);
  return suggest_similar(plain, OPTIONS, plain.length < 5 ? 1 : 2).sort((a, b) => difference(a) - difference(b))[0];
}

const said = new Set<string>();

/** Warn about each unknown option once: a server makes an Agent for every request. */
export function reportUnknownOptions(config: object): void {
  if (silenced()) return;
  const say = (key: string, text: string) => {
    if (said.has(key)) return;
    said.add(key);
    console.warn(`[praisonai] Agent: ${text}`);
  };
  for (const [key, value] of Object.entries(config)) {
    if (key === 'rules' && typeof value === 'string') {
      say(key, 'a text as rules has no effect. Put it in instructions, or pass true, Rule[] or a RulesManager.');
    }
    // `checkModelSettings` has spoken of its names; `connectionOf` reads other names of the key and the address.
    if (value === undefined || OPTIONS.includes(key) || MODEL_OPTIONS.includes(key) || key in OTHER_NAMES || Object.values(connectionOf({ [key]: '?' })).includes('?')) continue;
    const option = nearest(key);
    say(key, `nothing reads the option "${key}". ${option ? `Did you mean ${option}?` : `Options: ${OPTIONS.join(', ')}`}`);
  }
}
