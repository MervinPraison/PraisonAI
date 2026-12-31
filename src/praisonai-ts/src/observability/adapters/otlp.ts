/**
 * The adapter for every vendor that takes OpenTelemetry traces by OTLP over HTTP.
 * A vendor is an address and its headers, in {@link OTLP_VENDORS}; the rest is
 * the same for all of them. The last traces stay readable in this process too.
 */

import {
  OBSERVABILITY_TOOLS,
  type AttributionContext, type ObservabilityAdapter, type ObservabilityToolConfig, type ObservabilityToolName, type SpanContext, type SpanKind,
  type SpanStatus, type TraceContext, type TraceData,
} from '../types';
import { MemoryObservabilityAdapter } from './memory';
import { openTelemetryTarget, type OwnNames } from './opentelemetry';
import { refusedEndpoint } from '../otlp/endpoint';
import { OtlpExporter, type OtlpDestination } from '../otlp/exporter';
import { LANGFUSE_BASE, LANGFUSE_NOT_FOUND, LANGFUSE_TRACES_PATH, langfuseHeaders, langfuseNames } from '../otlp/langfuse';
import type { TraceTarget } from '../tracer';
import { setHidden } from '../../utils/hidden';

interface Vendor {
  /** Where traces go: a base address, which `baseUrl` replaces, and the path below it. */
  base?: string;
  path: string;
  /** Environment variables, in order of preference. */
  key: string[];
  baseEnv?: string[];
  format?: 'json';
  /** Attribute names that only this vendor reads. */
  names?: OwnNames;
  /** What a status of 404 means here. */
  notFound?: string;
  /** People run it inside their own network, where an address often has no certificate. Warns, and sends. */
  plainHttp?: boolean;
  /** `project` is `projectId`. A variable that `need` asks for and that is not set keeps the adapter off. */
  connect(settings: {
    key: string; project?: string; base: string; env: (name: string) => string | undefined; need: (what: string, value: string | undefined) => string;
  }): Pick<OtlpDestination, 'headers' | 'resource'>;
}

const bearer = (key: string) => ({ headers: { Authorization: `Bearer ${key}` } });

/** From each vendor's documentation, December 2026. */
const OTLP_VENDORS = {
  // https://langfuse.com/integrations/native/opentelemetry (US: https://us.cloud.langfuse.com)
  langfuse: {
    base: LANGFUSE_BASE, path: LANGFUSE_TRACES_PATH, key: ['LANGFUSE_SECRET_KEY'], baseEnv: ['LANGFUSE_HOST', 'LANGFUSE_BASE_URL'],
    names: langfuseNames, notFound: LANGFUSE_NOT_FOUND, plainHttp: true,
    connect: ({ key, env, need }) => ({ headers: langfuseHeaders(need('LANGFUSE_PUBLIC_KEY', env('LANGFUSE_PUBLIC_KEY')), key) }),
  },
  // https://langwatch.ai/docs/integration/opentelemetry/guide
  langwatch: { base: 'https://app.langwatch.ai', path: '/api/otel/v1/traces', key: ['LANGWATCH_API_KEY'], connect: ({ key }) => bearer(key) },
  // https://arize.com/docs/ax/integrations/llm-providers/vllm/vllm-tracing (EU: https://otlp.eu-west-1a.arize.com)
  arize: {
    base: 'https://otlp.arize.com', path: '/v1/traces', key: ['ARIZE_API_KEY'],
    connect: ({ key, project, env, need }) => ({
      headers: { authorization: key, 'arize-space-id': need('ARIZE_SPACE_ID', env('ARIZE_SPACE_ID')) },
      resource: { 'openinference.project.name': project ?? env('ARIZE_PROJECT_NAME') ?? 'praisonai' },
    }),
  },
  // https://axiom.co/docs/send-data/opentelemetry
  axiom: {
    base: 'https://api.axiom.co', path: '/v1/traces', key: ['AXIOM_TOKEN'],
    connect: ({ key, project, env, need }) => ({
      headers: { ...bearer(key).headers, 'X-Axiom-Dataset': need('AXIOM_DATASET', project ?? env('AXIOM_DATASET')) },
    }),
  },
  // https://docs.braintrust.dev/integrations/sdk-integrations/opentelemetry (EU: https://api-eu.braintrust.dev)
  braintrust: {
    base: 'https://api.braintrust.dev', path: '/otel/v1/traces', key: ['BRAINTRUST_API_KEY'], baseEnv: ['BRAINTRUST_API_URL'],
    connect: ({ key, project, env }) => ({
      headers: {
        ...bearer(key).headers,
        'x-bt-parent': project ? (project.includes(':') ? project : `project_id:${project}`) : env('BRAINTRUST_PARENT') ?? 'project_name:praisonai',
      },
    }),
  },
  // https://docs.helicone.ai/rest/trace/post-v1tracelog (EU: https://eu.api.helicone.ai)
  helicone: { base: 'https://api.helicone.ai', path: '/v1/trace/log', key: ['HELICONE_API_KEY'], format: 'json', connect: ({ key }) => bearer(key) },
  // https://laminar.sh/docs/tracing/otel
  laminar: { base: 'https://api.lmnr.ai', path: '/v1/traces', key: ['LMNR_PROJECT_API_KEY'], connect: ({ key }) => bearer(key) },
  // https://www.getmaxim.ai/docs/tracing/opentelemetry/ingesting-via-otlp
  maxim: {
    base: 'https://api.getmaxim.ai', path: '/v1/otel', key: ['MAXIM_API_KEY'],
    connect: ({ key, project, env, need }) => ({
      headers: { 'x-maxim-api-key': key, 'x-maxim-repo-id': need('MAXIM_LOG_REPO_ID', project ?? env('MAXIM_LOG_REPO_ID')) },
    }),
  },
  // https://docs.scorecard.io/features/tracing, whose example for TypeScript sends JSON
  scorecard: {
    base: 'https://tracing.scorecard.io', path: '/otel/v1/traces', key: ['SCORECARD_API_KEY'], format: 'json',
    connect: ({ key, project, env }) => ({ ...bearer(key), resource: { 'scorecard.project_id': project ?? env('SCORECARD_PROJECT_ID') } }),
  },
  // https://signoz.io/docs/ingestion/signoz-cloud/overview: https://ingest.<region>.signoz.cloud:443, or your own server
  signoz: {
    path: '/v1/traces', key: ['SIGNOZ_INGESTION_KEY', 'SIGNOZ_ACCESS_TOKEN'], baseEnv: ['SIGNOZ_ENDPOINT'],
    connect: ({ key }) => (key ? { headers: { 'signoz-ingestion-key': key } } : {}),
  },
  // https://docs.traceloop.com/docs/openllmetry/integrations/traceloop
  traceloop: {
    base: 'https://api.traceloop.com', path: '/v1/traces', key: ['TRACELOOP_API_KEY'], baseEnv: ['TRACELOOP_BASE_URL'],
    connect: ({ key }) => bearer(key),
  },
  // https://docs.wandb.ai/weave/guides/tracking/otel
  weave: {
    base: 'https://trace.wandb.ai', path: '/otel/v1/traces', key: ['WANDB_API_KEY'],
    connect: ({ key, project, env, need }) => {
      const [team, name] = project?.includes('/') ? project.split('/') : [env('WANDB_ENTITY'), project ?? env('WANDB_PROJECT')];
      return {
        headers: { 'wandb-api-key': key },
        resource: { 'wandb.entity': need('WANDB_ENTITY', team), 'wandb.project': need('WANDB_PROJECT', name) },
      };
    },
  },
} satisfies Partial<Record<ObservabilityToolName, Vendor>>;

export type OtlpVendorName = keyof typeof OTLP_VENDORS;

export abstract class OtlpObservabilityAdapter implements ObservabilityAdapter {
  /** This adapter can deliver, unlike the ones in ./external/undelivered.ts. */
  readonly delivers: boolean = true;
  protected config!: ObservabilityToolConfig;
  private readonly memory = new MemoryObservabilityAdapter({ maxTraces: 100 });
  private exporter?: OtlpExporter;
  private target?: TraceTarget;
  private readonly traces = new Map<string, { out: TraceContext; ids: Map<string, string> }>();
  private readonly spans = new Map<string, SpanContext>();

  constructor(readonly name: OtlpVendorName, config?: ObservabilityToolConfig) {
    setHidden(this, { config: config ?? { name } });
  }

  /** True once there is a key and an address to send to. */
  get isEnabled(): boolean {
    return this.exporter !== undefined;
  }

  /** Spans that did not arrive, so far. */
  get failedDeliveries(): number {
    return this.exporter?.failedDeliveries ?? 0;
  }

  async initialize(): Promise<void> {
    if (this.exporter || this.config.enabled === false) return;
    const vendor: Vendor = OTLP_VENDORS[this.name];
    const env = (name: string) => process.env[name] || undefined;
    const first = (names: string[] = []) => names.map(env).find(Boolean);
    const missing: string[] = [];
    const need = (what: string, value: string | undefined) => value ?? (missing.push(what), '');

    const base = need(vendor.baseEnv?.[0] ?? 'baseUrl', this.config.baseUrl || first(vendor.baseEnv) || vendor.base).replace(/\/+$/, '');
    // Langfuse's own package reads a blank key as not given. For the others it says: send none.
    const given = this.name === 'langfuse' ? this.config.apiKey || undefined : this.config.apiKey;
    const key = given ?? first(vendor.key) ?? (OBSERVABILITY_TOOLS[this.name].keyOptional?.(base) ? '' : need(vendor.key[0], undefined));
    const { headers, resource } = vendor.connect({ key, project: this.config.projectId, base, env, need });
    if (missing.length > 0) {
      return this.warn(`The "${this.name}" adapter sends nothing yet: set ${missing.join(' and ')}. Traces are held in memory only.`);
    }
    const url = base.endsWith(vendor.path) ? base : base + vendor.path;
    const refused = refusedEndpoint(url);
    if (refused && vendor.plainHttp && /^http:\/\/[^/]/i.test(url)) {
      this.warn(`Keys and traces go to ${this.name} at "${base}" without encryption. Use https unless that network is your own.`);
    } else if (refused) {
      return this.warn(`Refusing the ${this.name} endpoint "${url}": ${refused}. Delivery is disabled; traces are recorded in memory only.`);
    }
    this.exporter = new OtlpExporter({
      name: this.name, url, format: vendor.format, notFound: vendor.notFound,
      headers: { ...headers, ...this.config.headers },
      resource: {
        'service.name': env('OTEL_SERVICE_NAME'),
        'deployment.environment.name': this.config.environment,
        ...resource,
      },
      batchSize: this.config.batchSize,
      flushInterval: this.config.flushInterval,
    });
    this.target = openTelemetryTarget(this.exporter, undefined, { forVendors: true, names: vendor.names });
  }

  startTrace(name: string, metadata?: Record<string, unknown>, attribution?: AttributionContext): TraceContext {
    const { traceId } = this.memory.startTrace(name, metadata, attribution);
    if (this.target) this.traces.set(traceId, { out: this.target.startTrace(name, { traceName: name, ...metadata }, attribution), ids: new Map() });
    return {
      traceId,
      startSpan: (spanName, kind, parentId) => this.startSpan(traceId, spanName, kind, parentId),
      end: (status) => this.endTrace(traceId, status),
    };
  }

  endTrace(traceId: string, status?: SpanStatus): void {
    this.memory.endTrace(traceId, status);
    this.traces.get(traceId)?.out.end(status);
    this.traces.delete(traceId);
  }

  startSpan(traceId: string, name: string, kind: SpanKind, parentId?: string): SpanContext {
    const kept = this.memory.startSpan(traceId, name, kind, parentId);
    const { spanId } = kept;
    const trace = this.traces.get(traceId);
    if (trace) {
      const out = trace.out.startSpan(name, kind, parentId === undefined ? undefined : trace.ids.get(parentId));
      trace.ids.set(spanId, out.spanId);
      this.spans.set(spanId, out);
    }
    return {
      spanId,
      traceId,
      addEvent: (event, attributes) => this.addEvent(spanId, event, attributes),
      setAttributes: (attributes) => {
        kept.setAttributes(attributes);
        this.spans.get(spanId)?.setAttributes(attributes);
      },
      setProviderMetadata: (metadata) => {
        kept.setProviderMetadata(metadata);
        this.spans.get(spanId)?.setProviderMetadata(metadata);
      },
      recordError: (error) => this.recordError(spanId, error),
      end: (status) => this.endSpan(spanId, status),
    };
  }

  endSpan(spanId: string, status?: SpanStatus, attributes?: Record<string, unknown>): void {
    this.memory.endSpan(spanId, status, attributes);
    const out = this.spans.get(spanId);
    if (!out) return;
    if (attributes) out.setAttributes(attributes);
    out.end(status);
    this.spans.delete(spanId);
  }

  addEvent(spanId: string, name: string, attributes?: Record<string, unknown>): void {
    this.memory.addEvent(spanId, name, attributes);
    this.spans.get(spanId)?.addEvent(name, attributes);
  }

  recordError(spanId: string, error: Error): void {
    this.memory.recordError(spanId, error);
    this.spans.get(spanId)?.recordError(error);
  }

  /** The last traces recorded, to read or send yourself. */
  getAllTraces(): TraceData[] {
    return this.memory.getAllTraces();
  }

  /** Send every span that has ended. Warns when some did not arrive. */
  async flush(): Promise<void> {
    if (this.exporter) return this.exporter.flush();
    this.warn(`flush() on the "${this.name}" adapter delivered nothing: it is not connected. createObservabilityAdapter('${this.name}') says what is missing.`);
  }

  async shutdown(): Promise<void> {
    const { exporter } = this;
    this.exporter = this.target = undefined;
    this.traces.clear();
    this.spans.clear();
    await exporter?.shutdown();
    await this.memory.shutdown();
  }

  private warn(message: string): void {
    console.warn(`[OBSERVABILITY] ${message}`);
  }
}
