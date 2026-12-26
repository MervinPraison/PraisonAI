/**
 * Counters of the gateway, served at `GET /metrics` in the text format of
 * Prometheus.
 *
 * Python parity: praisonai_bot/bots/_metrics.py. Same names, and only those
 * that have a value here. Your own are added with `gateway.metrics.inc(...)`.
 */

export type MetricLabels = Record<string, string>;

const HELP: Record<string, string> = {
  messages_inbound_total: 'Total inbound messages received by the gateway.',
  messages_duplicate_total: 'Total inbound messages dropped as duplicates.',
  outbound_sent_total: 'Total outbound messages successfully delivered.',
  outbound_failed_total: 'Total outbound messages that failed delivery.',
  active_sessions: 'Current number of active gateway sessions.',
  connected_clients: 'Current number of connected clients.',
  channel_running: 'Whether the bot of a channel is running (1) or not (0).',
  gateway_turn_latency_seconds: 'Turn latency (inbound received -> reply delivered).',
};

/** Upper bounds in seconds. The first ones are Python's; an agent with tools often needs longer. */
const BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120];

type Series<T> = Map<string, { labels: MetricLabels; value: T }>;
interface Durations { counts: number[]; sum: number; count: number }

const escape = (value: string) => value.replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\n/g, '\\n');

function labelText(labels: MetricLabels): string {
  const parts = Object.keys(labels).sort().map((name) => `${name}="${escape(String(labels[name]))}"`);
  return parts.length ? `{${parts.join(',')}}` : '';
}

export class GatewayMetrics {
  private readonly counters = new Map<string, Series<number>>();
  private readonly gauges = new Map<string, Series<number>>();
  private readonly durations = new Map<string, Series<Durations>>();

  private entry<T>(all: Map<string, Series<T>>, name: string, labels: MetricLabels, start: () => T) {
    if (!/^[a-zA-Z_:][\w:]*$/.test(name)) throw new Error(`'${name}' is not a metric name: use letters, digits and _.`);
    let series = all.get(name);
    if (!series) all.set(name, (series = new Map()));
    const key = labelText(labels);
    let found = series.get(key);
    if (!found) series.set(key, (found = { labels: { ...labels }, value: start() }));
    return found;
  }

  /** Add to a counter, which only grows. */
  inc(name: string, amount = 1, labels: MetricLabels = {}): void {
    this.entry(this.counters, name, labels, () => 0).value += amount;
  }

  /** Set a value that goes up and down. */
  setGauge(name: string, value: number, labels: MetricLabels = {}): void {
    this.entry(this.gauges, name, labels, () => 0).value = value;
  }

  /** Forget a value with all its labels, before it is set again for what is still there. */
  clearGauge(name: string): void {
    this.gauges.delete(name);
  }

  /** Record how long something took. */
  observe(name: string, seconds: number, labels: MetricLabels = {}): void {
    const { value } = this.entry(this.durations, name, labels, () => ({ counts: BUCKETS.map(() => 0), sum: 0, count: 0 }));
    BUCKETS.forEach((bound, i) => { if (seconds <= bound) value.counts[i]++; });
    value.sum += seconds;
    value.count++;
  }

  /** The text that Prometheus reads. */
  render(): string {
    const lines: string[] = [];
    const add = <T>(all: Map<string, Series<T>>, type: string, print: (name: string, labels: MetricLabels, value: T) => void) => {
      for (const name of [...all.keys()].sort()) {
        lines.push(`# HELP ${name} ${HELP[name] ?? name}`, `# TYPE ${name} ${type}`);
        for (const { labels, value } of all.get(name)!.values()) print(name, labels, value);
      }
    };
    const plain = (name: string, labels: MetricLabels, value: number) => lines.push(`${name}${labelText(labels)} ${value}`);
    add(this.counters, 'counter', plain);
    add(this.gauges, 'gauge', plain);
    add(this.durations, 'histogram', (name, labels, { counts, sum, count }) => {
      BUCKETS.forEach((bound, i) => plain(`${name}_bucket`, { ...labels, le: String(bound) }, counts[i]));
      plain(`${name}_bucket`, { ...labels, le: '+Inf' }, count);
      plain(`${name}_sum`, labels, sum);
      plain(`${name}_count`, labels, count);
    });
    return `${lines.join('\n')}\n`;
  }
}
