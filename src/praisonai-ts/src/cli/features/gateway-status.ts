/** `gateway status`: what the gateway of an address says about itself, from `GET /health` and `GET /info`. */
import { get, type RequestOptions } from 'http';
import { readRawBody } from '../../bots/http';
import { addressOf, findGateway, written, type Address } from './gateway-process';

const TIMEOUT_MS = 3000;
/** Python parity: the connection has no encryption, so the token stays on this machine. */
const THIS_MACHINE = ['127.0.0.1', '::1', 'localhost'];

type Fields = Record<string, any>;
interface Answer { status?: number; body?: Fields; error?: string }

export function statusRequest({ host, port }: Address, path: string): RequestOptions {
  const token = process.env.GATEWAY_AUTH_TOKEN;
  return { host, port, path, headers: token && THIS_MACHINE.includes(host.toLowerCase()) ? { authorization: `Bearer ${token}` } : {} };
}

/** Not `fetch`: it refuses some ports, and follows an answer to other servers. */
function ask(address: Address, path: string): Promise<Answer> {
  return new Promise((resolve) => {
    const signal = AbortSignal.timeout(TIMEOUT_MS);
    const failed = (error: Error) => resolve({ error: signal.aborted ? `no answer within ${TIMEOUT_MS / 1000} seconds` : (error as NodeJS.ErrnoException).code ?? error.message });
    try {
      get({ ...statusRequest(address, path), agent: false, signal }, async (response) => {
        try {
          const body: unknown = JSON.parse((await readRawBody(response)) ?? '');
          resolve({ status: response.statusCode, body: body !== null && typeof body === 'object' ? body : undefined });
        } catch (error) {
          if (signal.aborted) failed(error as Error);
          else resolve({ status: response.statusCode }); // Not JSON, so not a gateway.
        } finally {
          response.destroy();
        }
      }).on('error', failed);
    } catch (error) {
      failed(error as Error); // A token that no header can carry.
    }
  });
}

/** `2h 14m`: the two largest units. */
export function duration(seconds: number): string {
  const s = Math.floor(seconds);
  const parts = [[Math.floor(s / 86400), 'd'], [Math.floor(s / 3600) % 24, 'h'], [Math.floor(s / 60) % 60, 'm'], [s % 60, 's']] as const;
  const from = parts.findIndex(([count]) => count > 0);
  return from < 0 ? '0s' : parts.slice(from, from + 2).filter(([count]) => count > 0).map(([count, unit]) => `${count}${unit}`).join(' ');
}

export async function gatewayStatus(options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const address = addressOf(options);
  // A gateway that listens on every address of this machine is asked at the one that does not leave it.
  const asked = { ...address, host: { '0.0.0.0': '127.0.0.1', '::': '::1' }[address.host] ?? address.host };
  const [health, info, found] = await Promise.all([
    ask(asked, '/health'),
    ask(asked, '/info'),
    findGateway(address).catch(() => undefined),
  ]);
  const pid = found?.info.isRunning ? found.info.pid : null;
  const said: Fields = health.status === 200 && typeof health.body?.status === 'string' ? health.body : {};
  const about: Fields = info.status === 200 ? info.body ?? {} : {};
  const reachable = said.status !== undefined;
  if (said.status !== 'healthy') process.exitCode = 1;

  if (isJson) {
    console.log(JSON.stringify({
      ...address,
      reachable,
      status: said.status ?? null,
      protocol_version: about.protocol_version ?? about.protocol ?? null, // Python's name, and ours.
      uptime_s: said.uptime ?? null,
      active_sessions: said.sessions ?? null,
      clients: said.clients ?? null,
      agents: said.agents ?? null,
      channels: said.channels ?? null,
      pid,
    }));
    return;
  }

  const url = `http://${written(address)}`;
  // Names come from another process: nothing in them may steer the terminal.
  const print = (line: string) => console.log(line.replace(/[\u0000-\u001f\u007f-\u009f]/g, ''));
  if (!reachable) {
    const alive = pid ? ` Its process runs (PID ${pid}).` : '';
    return print(health.error ? `No gateway answers at ${url} (${health.error}).${alive}` : `What answers at ${url} is not a gateway.`);
  }
  const details = [said.status, typeof said.uptime === 'number' && `up ${duration(said.uptime)}`, pid && `PID ${pid}`].filter(Boolean);
  print(`Gateway ${url} is running (${details.join(', ')})`);
  if (said.uptime === undefined) {
    print(!THIS_MACHINE.includes(asked.host.toLowerCase()) ? 'Run this command on the machine of the gateway to see more.'
      : !process.env.GATEWAY_AUTH_TOKEN ? 'Set GATEWAY_AUTH_TOKEN to see more.'
        : info.status === 200 ? 'GATEWAY_AUTH_TOKEN may not read more.' : 'The gateway does not accept GATEWAY_AUTH_TOKEN.');
    return;
  }
  print(`  Agents: ${Array.isArray(about.agents) ? about.agents.join(', ') : said.agents}`);
  print(`  Sessions: ${said.sessions}, clients: ${said.clients}`);
  for (const [name, channel] of Object.entries<Fields>(said.channels ?? {})) print(channel?.running ? `  ✓ ${name}` : `  ✗ ${name} is not running`);
}
