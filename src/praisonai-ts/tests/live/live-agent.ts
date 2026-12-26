/** What the live tests ask with: agents with narrow limits, whose cost is added up. */
import { Agent, type AgentOptions } from '../../src';
import { Ledger, PROVIDERS, type ProviderId } from './spending';

/** What tests/jest.setup.ts puts in the place of a missing key. */
const NO_KEY = 'test-key-not-real';

/** Whether this run asks `id`: it was chosen, and its key is there. */
export function isReady(id: ProviderId): boolean {
  const chosen = process.env.LIVE_TEST_PROVIDER || 'all';
  if (chosen !== 'all' && !(chosen in PROVIDERS)) throw new Error('LIVE_TEST_PROVIDER has to be all, openai, anthropic or google.');
  return (chosen === 'all' || chosen === id) && PROVIDERS[id].keys.some((name) => process.env[name] && process.env[name] !== NO_KEY);
}

export const testName = (): string => expect.getState().currentTestName ?? '';

let ledger: Ledger | undefined;
export function runLedger(): Ledger {
  if (!process.env.LIVE_TEST_LEDGER) throw new Error('Run the live tests with: npm run test:live');
  return ledger ??= new Ledger(process.env.LIVE_TEST_LEDGER);
}

/**
 * Tokens for one answer. A model that thinks first needs room: with 200, Claude
 * and GPT can end before the first word of the answer.
 */
export const ANSWER_TOKENS = 1000;

let agents: Array<{ provider: ProviderId; agent: Agent }> = [];
/** Lines of the ledger when the test began. */
let linesBefore = 0;

/** An agent that cannot cost much: short answers, three rounds of tools, one cent. */
export function liveAgent(provider: ProviderId, options: AgentOptions): Agent {
  const agent = new Agent({ verbose: false, maxIterations: 3, maxBudget: 0.01, ...options });
  agents.push({ provider, agent });
  return agent;
}

export function beginTest(): void {
  agents = [];
  linesBefore = runLedger().lines().length;
  const provider = (Object.keys(PROVIDERS) as ProviderId[]).find((id) => testName().startsWith(`${PROVIDERS[id].label} `));
  const reason = runLedger().stopped(provider);
  // The reporter knows such a case by its first words.
  if (reason) throw brief(`Not run: ${reason}`);
}

/** An error without a stack, which would only name this file. */
const brief = (message: string): Error => Object.assign(new Error(message), { stack: message });

/** Adds what the SDK counted beyond the ledger, so that the higher of both counts, and fails the test after which no more is asked. */
export function endTest(): void {
  const own = runLedger();
  const lines = own.lines().slice(linesBefore);
  for (const id of Object.keys(PROVIDERS) as ProviderId[]) {
    const bySdk = agents.reduce((sum, { provider, agent }) => sum + (provider === id ? agent.costSummary.cost : 0), 0);
    const counted = own.total(lines.filter((line) => line.type === 'paid' || ('provider' in line && line.provider === id)));
    if (bySdk > counted) own.write({ type: 'more', provider: id, test: testName(), usd: bySdk - counted });
  }
  for (const line of lines) if (line.type === 'stopped') throw brief(line.reason);
}

/** Which clients sent the requests of this test: `own`, or `ai-sdk`. */
export function clientsAsked(): string[] {
  return [...new Set(runLedger().lines().slice(linesBefore).flatMap((line) => (line.type === 'asked' ? [line.client] : [])))];
}
