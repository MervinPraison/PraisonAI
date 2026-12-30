/**
 * One cost limit for all model calls of a team's run: `AgentTeam({ execution: { maxBudget } })`.
 * Loaded by the first run that has one; no other run pays for it.
 *
 * Which run a call belongs to is read from the async context, so runs that overlap in one
 * process, or use the same agents, each count only their own.
 */
import { MODEL_PRICING, pricingOf } from '../../cli/features/model-prices';
import { BudgetExceededError } from '../../tools/registry/types';
import { Logger } from '../../utils/logger';
import { nodeBuiltin } from '../../utils/node-builtin';
import { createAsyncStore, type AsyncStore } from '../run-scope';
import type { TeamExecutionSettings } from '../team-options';
import { watchModelCalls, type AgentCostSummary } from './budget';

interface Limit extends Required<Pick<TeamExecutionSettings, 'maxBudget' | 'onBudgetExceeded'>> {
  name: string;
  usage: AgentCostSummary;
  /** The run is over. What it left behind, such as a timer or an open connection, must not stop anybody else. */
  over?: boolean;
  /** Of the team that this one works for. */
  parent?: Limit;
}

let current: AsyncStore<Limit | undefined> | undefined;
let opening: Promise<void> | undefined;

async function openStore(): Promise<void> {
  // Node 18 and Node 20 before 20.16 give the class only to an import.
  current = createAsyncStore<Limit | undefined>()
    ?? await nodeBuiltin('async_hooks').then((hooks) => createAsyncStore<Limit | undefined>(hooks.AsyncLocalStorage as never), () => undefined);
  if (current) watchModelCalls({ beforeCall, afterCall });
}

/** The limits that a call made here counts toward, the innermost first. */
function limits(): Limit[] {
  const found: Limit[] = [];
  for (let one = current!.getStore(); one; one = one.parent) if (!one.over) found.push(one);
  return found;
}

/** Five calls of $0.0006 add up to $0.0029999999999999996, which is $0.003. */
const isSpent = (cost: number, maxBudget: number): boolean => cost >= maxBudget * (1 - 1e-9);

function beforeCall(): void {
  for (const { name, maxBudget, onBudgetExceeded, usage: { cost } } of limits()) {
    if (onBudgetExceeded !== 'stop' || !isSpent(cost, maxBudget)) continue;
    throw new BudgetExceededError(`Team '${name}' exceeded budget: $${cost.toFixed(4)} >= $${maxBudget.toFixed(4)}`,
      { budgetType: 'cost', limit: maxBudget, used: cost, agentId: name });
  }
}

function afterCall(model: string, tokensIn: number, tokensOut: number, cost: number): void {
  const counting = limits();
  if (counting.length === 0) return;
  if (tokensIn + tokensOut === 0) return sayOnce(`${model} did not report its tokens, so what it costs is not counted toward the maxBudget of a team.`);
  const price = pricingOf(model);
  if (price === MODEL_PRICING.default) {
    sayOnce(`The price of ${model} is not known. Toward the maxBudget of a team it counts at $${price.inputCostPer1k} for 1,000 input tokens and $${price.outputCostPer1k} for 1,000 output tokens.`);
  }
  for (const { usage } of counting) {
    usage.tokensIn += tokensIn;
    usage.tokensOut += tokensOut;
    usage.cost += cost;
    usage.llmCalls++;
  }
  for (const { name, maxBudget, onBudgetExceeded: action, usage } of counting) {
    if (action === 'stop' || !isSpent(usage.cost, maxBudget)) continue;
    if (action === 'warn') void Logger.warn(`[budget] team ${name}: $${usage.cost.toFixed(4)} exceeded $${maxBudget.toFixed(4)} budget`);
    // Like the other callbacks of a team: one that throws does not end the run. Outside of every limit, so that a model
    // call that it makes, such as to write a message, does not call it again.
    else void current!.run(undefined, async () => action(usage.cost, maxBudget)).catch((error) => Logger.error(`Error in onBudgetExceeded callback: ${error?.message ?? error}`));
  }
}

const said = new Set<string>();
function sayOnce(text: string): void {
  if (said.has(text)) return;
  said.add(text);
  void Logger.warnAlways(text);
}

export interface TeamBudget {
  /** `run`, whose model calls count, also those of handoffs and of teams inside this one. */
  spend<T>(run: () => Promise<T>): Promise<T>;
  /** The run is over. */
  close(): void;
}

/** What the run uses is added to `usage`. */
export async function openTeamBudget(
  name: string, { maxBudget = Infinity, onBudgetExceeded = 'stop' }: TeamExecutionSettings, usage: AgentCostSummary,
): Promise<TeamBudget> {
  await (opening ??= openStore());
  const store = current;
  if (!store) {
    throw new Error('execution.maxBudget of an AgentTeam needs AsyncLocalStorage, which this runtime does not have. Set maxBudget on each Agent instead.');
  }
  const limit: Limit = { name, maxBudget, onBudgetExceeded, usage, parent: store.getStore() };
  return { spend: (run) => store.run(limit, run), close: () => { limit.over = true; } };
}
