/** Token reports of an {@link AgentTeam}, added up from what its agents counted. */

import { priceOf, type AgentUsageDetails, type ModelCall } from './features/budget';

/** Python parity: the token metrics of `get_token_usage_summary`, with the cost. */
export interface TeamUsageMetrics {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  /** USD, at the price list of the SDK. */
  cost: number;
}

export interface TeamUsageSummary {
  /** Model calls whose provider reported usage. */
  totalInteractions: number;
  totalTokens: number;
  totalMetrics: TeamUsageMetrics;
  byModel: Record<string, TeamUsageMetrics>;
  byAgent: Record<string, TeamUsageMetrics>;
}

export interface TeamUsageReport {
  summary: TeamUsageSummary;
  /** The last 20 model calls, newest last. */
  recentInteractions: (ModelCall & { agent: string })[];
  /** USD, at the price list of the SDK. */
  costEstimate: { inputCost: number; outputCost: number; totalCost: number };
}

const RECENT = 20;

/** Usage by agent name and model. Agents with the same name are added up. */
export class UsageTotals {
  readonly rows: { agent: string; model: string; inputTokens: number; outputTokens: number; calls: number }[];
  recent: (ModelCall & { agent: string })[];

  constructor(from?: UsageTotals) {
    this.rows = from ? from.rows.map((row) => ({ ...row })) : [];
    this.recent = from ? [...from.recent] : [];
  }

  add(agent: string, usage: AgentUsageDetails): void {
    for (const [model, { inputTokens, outputTokens, calls }] of Object.entries(usage.models)) {
      let row = this.rows.find((known) => known.agent === agent && known.model === model);
      if (!row) this.rows.push(row = { agent, model, inputTokens: 0, outputTokens: 0, calls: 0 });
      row.inputTokens += inputTokens;
      row.outputTokens += outputTokens;
      row.calls += calls;
    }
    this.recent = [...this.recent, ...usage.recent.map((call) => ({ ...call, agent }))]
      .sort((a, b) => a.timestamp - b.timestamp)
      .slice(-RECENT);
  }
}

export function summariseTeamUsage({ rows }: UsageTotals): TeamUsageSummary {
  const none = (): TeamUsageMetrics => ({ inputTokens: 0, outputTokens: 0, totalTokens: 0, cost: 0 });
  const totalMetrics = none();
  const byModel = new Map<string, TeamUsageMetrics>();
  const byAgent = new Map<string, TeamUsageMetrics>();
  const bucket = (map: Map<string, TeamUsageMetrics>, key: string): TeamUsageMetrics => {
    if (!map.has(key)) map.set(key, none());
    return map.get(key)!;
  };
  for (const { agent, model, inputTokens, outputTokens } of rows) {
    for (const sum of [totalMetrics, bucket(byModel, model), bucket(byAgent, agent)]) {
      sum.inputTokens += inputTokens;
      sum.outputTokens += outputTokens;
      sum.totalTokens += inputTokens + outputTokens;
      sum.cost += priceOf(model, inputTokens, outputTokens);
    }
  }
  return {
    totalInteractions: rows.reduce((sum, row) => sum + row.calls, 0),
    totalTokens: totalMetrics.totalTokens,
    totalMetrics,
    byModel: Object.fromEntries(byModel),
    byAgent: Object.fromEntries(byAgent),
  };
}

export function reportTeamUsage(totals: UsageTotals): TeamUsageReport {
  const costOf = (price: (row: UsageTotals['rows'][number]) => number) => totals.rows.reduce((sum, row) => sum + price(row), 0);
  const inputCost = costOf((row) => priceOf(row.model, row.inputTokens, 0));
  const outputCost = costOf((row) => priceOf(row.model, 0, row.outputTokens));
  return {
    summary: summariseTeamUsage(totals),
    recentInteractions: totals.recent,
    costEstimate: { inputCost, outputCost, totalCost: inputCost + outputCost },
  };
}

export function renderTeamUsage(summary: TeamUsageSummary): string {
  const count = (value: number) => value.toLocaleString('en-US');
  const lines = (title: string, group: Record<string, TeamUsageMetrics>) => {
    const rows = Object.entries(group).map(([name, { totalTokens, cost }]) => `  ${name}: ${count(totalTokens)} tokens, $${cost.toFixed(4)}`);
    return rows.length > 0 ? [title, ...rows] : [];
  };
  const { inputTokens, outputTokens, cost } = summary.totalMetrics;
  return [
    'Token usage',
    `  Model calls: ${count(summary.totalInteractions)}`,
    `  Tokens: ${count(summary.totalTokens)} (input ${count(inputTokens)}, output ${count(outputTokens)})`,
    `  Cost: $${cost.toFixed(4)}`,
    ...lines('By model', summary.byModel),
    ...lines('By agent', summary.byAgent),
  ].join('\n');
}
