/**
 * Cost Tracker - Track token usage and costs across LLM requests
 */
import { costOf, pricingOf, type ModelPricing } from './model-prices';

export { MODEL_PRICING, type ModelPricing } from './model-prices';

export interface TokenUsage {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
}

export interface RequestStats {
  timestamp: number;
  model: string;
  usage: TokenUsage;
  cost: number;
  latencyMs?: number;
}

export interface SessionStats {
  totalInputTokens: number;
  totalOutputTokens: number;
  totalTokens: number;
  totalCost: number;
  requestCount: number;
  avgLatencyMs: number;
  startTime: number;
  requests: RequestStats[];
}

/**
 * Cost Tracker class
 */
export class CostTracker {
  private stats: SessionStats;
  private customPricing: Map<string, ModelPricing> = new Map();

  constructor() {
    this.stats = this.createEmptyStats();
  }

  private createEmptyStats(): SessionStats {
    return {
      totalInputTokens: 0,
      totalOutputTokens: 0,
      totalTokens: 0,
      totalCost: 0,
      requestCount: 0,
      avgLatencyMs: 0,
      startTime: Date.now(),
      requests: []
    };
  }

  /**
   * Add a request's token usage
   */
  addUsage(
    model: string,
    inputTokens: number,
    outputTokens: number,
    latencyMs?: number
  ): RequestStats {
    const totalTokens = inputTokens + outputTokens;
    const cost = this.calculateCost(model, inputTokens, outputTokens);

    const request: RequestStats = {
      timestamp: Date.now(),
      model,
      usage: { inputTokens, outputTokens, totalTokens },
      cost,
      latencyMs
    };

    this.stats.requests.push(request);
    this.stats.totalInputTokens += inputTokens;
    this.stats.totalOutputTokens += outputTokens;
    this.stats.totalTokens += totalTokens;
    this.stats.totalCost += cost;
    this.stats.requestCount++;

    if (latencyMs !== undefined) {
      const totalLatency = this.stats.avgLatencyMs * (this.stats.requestCount - 1) + latencyMs;
      this.stats.avgLatencyMs = totalLatency / this.stats.requestCount;
    }

    return request;
  }

  /**
   * Calculate cost for token usage
   */
  calculateCost(model: string, inputTokens: number, outputTokens: number): number {
    return costOf(inputTokens, outputTokens, this.getPricing(model));
  }

  /**
   * Get pricing for a model
   */
  getPricing(model: string): ModelPricing {
    // Check custom pricing first
    if (this.customPricing.has(model)) {
      return this.customPricing.get(model)!;
    }

    return pricingOf(model);
  }

  /**
   * Set custom pricing for a model
   */
  setCustomPricing(model: string, pricing: ModelPricing): void {
    this.customPricing.set(model, pricing);
  }

  /**
   * Get current session stats
   */
  getStats(): SessionStats {
    return { ...this.stats };
  }

  /**
   * Get summary string
   */
  getSummary(): string {
    const duration = (Date.now() - this.stats.startTime) / 1000;
    const lines = [
      '=== Cost Summary ===',
      `Requests: ${this.stats.requestCount}`,
      `Duration: ${duration.toFixed(1)}s`,
      '',
      'Tokens:',
      `  Input:  ${this.stats.totalInputTokens.toLocaleString()}`,
      `  Output: ${this.stats.totalOutputTokens.toLocaleString()}`,
      `  Total:  ${this.stats.totalTokens.toLocaleString()}`,
      '',
      `Total Cost: $${this.stats.totalCost.toFixed(6)}`,
    ];

    if (this.stats.avgLatencyMs > 0) {
      lines.push(`Avg Latency: ${this.stats.avgLatencyMs.toFixed(0)}ms`);
    }

    return lines.join('\n');
  }

  /**
   * Get detailed breakdown by model
   */
  getBreakdownByModel(): Record<string, { tokens: number; cost: number; requests: number }> {
    const breakdown: Record<string, { tokens: number; cost: number; requests: number }> = {};

    for (const request of this.stats.requests) {
      if (!breakdown[request.model]) {
        breakdown[request.model] = { tokens: 0, cost: 0, requests: 0 };
      }
      breakdown[request.model].tokens += request.usage.totalTokens;
      breakdown[request.model].cost += request.cost;
      breakdown[request.model].requests++;
    }

    return breakdown;
  }

  /**
   * Reset stats
   */
  reset(): void {
    this.stats = this.createEmptyStats();
  }

  /**
   * Export stats to JSON
   */
  toJSON(): SessionStats {
    return this.getStats();
  }

  /**
   * Import stats from JSON
   */
  fromJSON(data: SessionStats): void {
    this.stats = { ...data };
  }

  // Legacy interface compatibility
  get totalTokens(): number {
    return this.stats.totalTokens;
  }

  get totalCost(): number {
    return this.stats.totalCost;
  }

  get requests(): number {
    return this.stats.requestCount;
  }
}

/**
 * Create a cost tracker instance
 */
export function createCostTracker(): CostTracker {
  return new CostTracker();
}

/**
 * Estimate tokens from text (rough approximation)
 */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}

/**
 * Format cost as currency string
 */
export function formatCost(cost: number): string {
  if (cost < 0.01) {
    return `$${cost.toFixed(6)}`;
  }
  if (cost < 1) {
    return `$${cost.toFixed(4)}`;
  }
  return `$${cost.toFixed(2)}`;
}
