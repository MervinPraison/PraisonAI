/**
 * Run commands in a Daytona sandbox, over Daytona's REST API. No package needed.
 *
 * ```ts
 * const agent = new Agent({ instructions: '...', sandbox: 'daytona' });   // DAYTONA_API_KEY
 * ```
 *
 * Python parity: `praisonai_sandbox.compute.daytona.DaytonaCompute`.
 */
import { callJson } from '../utils/call-json';
import { setHidden } from '../utils/hidden';
import { RemoteCommand, RemoteCompute, RemoteExit } from './remote';
import { ComputeConfig, ComputeError } from './types';

export interface DaytonaComputeOptions {
  /** Default: DAYTONA_API_KEY. */
  apiKey?: string;
  /** Default: DAYTONA_API_URL, else `https://app.daytona.io/api`. */
  apiUrl?: string;
  /** Region. Default: DAYTONA_TARGET, else the organisation's own default. */
  target?: string;
}

interface DaytonaSandbox { id: string; toolbox: string }

/** Resources can only be set on a sandbox built from an image, so asking for them needs one. */
const DEFAULT_IMAGE = 'python:3.12-slim';
/** The first use of an image builds it, which takes minutes. */
const READY_WITHIN_MS = 300_000;

export class DaytonaCompute extends RemoteCompute<DaytonaSandbox> {
  readonly name = 'daytona';
  private readonly apiKey!: string;
  private readonly apiUrl: string;
  private readonly target?: string;

  constructor(options: DaytonaComputeOptions = {}) {
    super();
    setHidden(this, { apiKey: options.apiKey ?? process.env.DAYTONA_API_KEY ?? '' });
    this.apiUrl = (options.apiUrl ?? process.env.DAYTONA_API_URL ?? 'https://app.daytona.io/api').replace(/\/+$/, '');
    this.target = options.target ?? process.env.DAYTONA_TARGET;
  }

  async isAvailable(): Promise<boolean> {
    return this.apiKey !== '';
  }

  private async call(method: string, url: string, json?: unknown, timeoutMs = 60_000): Promise<{ status: number; body: any }> {
    if (!this.apiKey) throw new ComputeError('Daytona needs an API key: set DAYTONA_API_KEY or pass apiKey.', this.name);
    const answer = await callJson(url, { method, json, timeoutMs, headers: { authorization: `Bearer ${this.apiKey}` } });
    if (answer.status < 400 || answer.status === 408 || answer.status === 504) return answer;
    const said = answer.body?.message ?? answer.body?.error;
    throw new ComputeError(`Daytona answered ${answer.status}${said ? `: ${[said].flat().join('; ')}` : ''}`, this.name);
  }

  protected async create(config: ComputeConfig, lifetimeSeconds: number): Promise<{ id: string; handle: DaytonaSandbox }> {
    const image = config.image ?? (config.cpu || config.memoryMb ? DEFAULT_IMAGE : undefined);
    const { body: created } = await this.call('POST', `${this.apiUrl}/sandbox`, {
      ...(image ? { buildInfo: { dockerfileContent: `FROM ${image}\n` } } : {}),
      env: config.env ?? {},
      target: this.target,
      cpu: config.cpu,
      // Daytona counts memory in GiB.
      memory: config.memoryMb ? Math.max(1, Math.round(config.memoryMb / 1024)) : undefined,
      networkBlockAll: config.networking?.type === 'none' ? true : undefined,
      autoStopInterval: Math.max(1, Math.floor(lifetimeSeconds / 60)),
      // Deleted as soon as it stops: nothing here can find it again.
      autoDeleteInterval: 0,
      ...config.options,
    }, 120_000);
    const id = String(created?.id ?? '');
    if (!id) throw new ComputeError('Daytona did not return a sandbox.', this.name);
    try {
      const sandbox = await this.untilStarted(created);
      const proxy = sandbox.toolboxProxyUrl
        ?? (await this.call('GET', `${this.apiUrl}/sandbox/${encodeURIComponent(id)}/toolbox-proxy-url`)).body?.url;
      return { id, handle: { id, toolbox: `${this.checkedProxy(proxy)}/${encodeURIComponent(id)}` } };
    } catch (error) {
      await this.call('DELETE', `${this.apiUrl}/sandbox/${encodeURIComponent(id)}`).catch(() => undefined);
      throw error;
    }
  }

  private async untilStarted(sandbox: any): Promise<any> {
    const deadline = Date.now() + READY_WITHIN_MS;
    for (let wait = 100; sandbox.state !== 'started'; wait = Math.min(wait * 1.5, 2000)) {
      if (['error', 'build_failed', 'destroyed'].includes(sandbox.state)) {
        throw new ComputeError(`The Daytona sandbox did not start (${sandbox.state}): ${sandbox.errorReason ?? 'no reason given'}`, this.name);
      }
      if (Date.now() > deadline) throw new ComputeError(`The Daytona sandbox was still "${sandbox.state}" after 5 minutes.`, this.name);
      await new Promise((resolve) => setTimeout(resolve, wait));
      sandbox = (await this.call('GET', `${this.apiUrl}/sandbox/${encodeURIComponent(sandbox.id)}`)).body;
    }
    return sandbox;
  }

  /** The key goes to this address too, so it must be https, unless the API itself is plain http. */
  private checkedProxy(url: unknown): string {
    const text = String(url ?? '').replace(/\/+$/, '');
    if (text.startsWith('https://') || (this.apiUrl.startsWith('http://') && text.startsWith('http://'))) return text;
    throw new ComputeError('Daytona returned a toolbox address that is not https.', this.name);
  }

  /** Daytona returns one stream, so errors a command prints are in `stdout`. */
  protected async run(sandbox: DaytonaSandbox, command: string, options: RemoteCommand): Promise<RemoteExit> {
    const { status, body } = await this.call('POST', `${sandbox.toolbox}/process/execute`, {
      command, cwd: options.cwd, timeout: options.timeoutSeconds,
      envs: Object.keys(options.env).length ? options.env : undefined,
    }, options.timeoutSeconds * 1000 + 30_000);
    if (status >= 400) return { stdout: '', stderr: '', exitCode: null, timedOut: true };
    return { stdout: String(body.result ?? ''), stderr: '', exitCode: Number(body.exitCode ?? body.code ?? 0) };
  }

  protected async destroy(sandbox: DaytonaSandbox): Promise<void> {
    await this.call('DELETE', `${this.apiUrl}/sandbox/${encodeURIComponent(sandbox.id)}`);
  }
}
