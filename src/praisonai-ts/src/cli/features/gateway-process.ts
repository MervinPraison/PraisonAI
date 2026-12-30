/** The running gateway of an address, seen from another process: `gateway stop`, and the lock that `gateway start` holds. */
import type { GatewayLockInfo, GatewayPIDLock } from '../../gateway/pid-lock';
import type { WebSocketGateway } from '../../gateway/server';

export interface Address { host: string; port: number }

/** `--host` and `--port`, or what a gateway has without settings. */
export function addressOf(options: Record<string, unknown>): Address {
  const [name, given] = options.port === undefined ? ['GATEWAY_PORT', process.env.GATEWAY_PORT || 8765] : ['--port', options.port];
  const port = Number(given);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error(`${name} must be a number from 1 to 65535`);
  return { host: String(options.host ?? '127.0.0.1').replace(/^\[(.*)\]$/, '$1'), port };
}

export const written = ({ host, port }: Address): string => `${host.includes(':') ? `[${host}]` : host}:${port}`;

const stopCommand = ({ host, port }: Address): string =>
  `praisonai-ts gateway stop${host === '127.0.0.1' ? '' : ` --host ${host}`}${port === 8765 && !process.env.GATEWAY_PORT ? '' : ` --port ${port}`}`;

/**
 * The lock of the gateway that answers at an address, and what it says. One that
 * listens on every address, as in a container, answers at 127.0.0.1 too, unless it
 * has only IPv6 addresses.
 */
export async function findGateway({ host, port }: Address): Promise<{ lock: GatewayPIDLock; info: GatewayLockInfo } | undefined> {
  const { GatewayPIDLock } = await import('../../gateway/pid-lock');
  let ended: { lock: GatewayPIDLock; info: GatewayLockInfo } | undefined;
  for (const name of new Set([host, ...(['127.0.0.1', 'localhost'].includes(host) ? ['127.0.0.1', 'localhost', '0.0.0.0', '::'] : [])])) {
    const lock = new GatewayPIDLock({ host: name, port });
    const info = await lock.getLockInfo();
    if (info?.isRunning && ([host, '0.0.0.0'].includes(name) || await listensAt(host, port))) return { lock, info };
    if (info && !info.isRunning) ended ??= { lock, info };
  }
  return ended;
}

/** Whether anything takes a connection there. */
async function listensAt(host: string, port: number): Promise<boolean> {
  const { connect } = await import('net');
  return new Promise((resolve) => {
    const socket = connect({ host, port, timeout: 2000 });
    const end = (answers: boolean) => { socket.destroy(); resolve(answers); };
    socket.once('connect', () => end(true)).once('error', () => end(false)).once('timeout', () => end(false));
  });
}

/**
 * Start the gateway as the only one of its address. Returns what releases the
 * address again; if the start fails that is already done.
 */
export async function startAlone(gateway: WebSocketGateway): Promise<() => void> {
  const { GatewayPIDLock } = await import('../../gateway/pid-lock');
  const { host } = gateway;
  let lock: GatewayPIDLock | undefined;
  const note = (reason: string) => console.error(`Note: "gateway stop" will not find this gateway. ${reason}`);
  /** False when another gateway has the address. */
  const claim = async (): Promise<boolean> => {
    lock = new GatewayPIDLock({ host, port: gateway.port });
    try {
      return await lock.acquireLock();
    } catch (error) {
      note((error as Error).message); // It can run without the file: two gateways cannot listen on one address.
      return true;
    }
  };
  const anyPort = gateway.port === 0;
  const at = { host, port: gateway.port };
  const taken = (pid?: number) => new Error(`A gateway is already running on ${written(at)}${pid ? ` (PID ${pid})` : ''}. Stop it with: ${stopCommand(at)}`);
  if (!anyPort) {
    // macOS lets a second program listen on 127.0.0.1 beside one that has the port on every address.
    const other = (await findGateway(at).catch(() => undefined))?.info;
    if (other?.isRunning && other.pid !== process.pid) throw taken(other.pid);
    if (!(await claim())) throw taken((await lock!.getLockInfo())?.pid);
  }
  try {
    await gateway.start();
  } catch (error) {
    lock?.releaseLock();
    // One that listens on every address has the port, and another file.
    const other = (error as NodeJS.ErrnoException).code === 'EADDRINUSE' ? (await findGateway(at).catch(() => undefined))?.info : undefined;
    throw other?.isRunning ? taken(other.pid) : error;
  }
  if (anyPort && !(await claim())) note(`${lock!.lockFile} belongs to another process.`);
  return () => lock?.releaseLock();
}

/** `gateway stop`. `waitMs` is the time the gateway gets to end by itself. */
export async function stopGateway(options: Record<string, unknown>, isJson: boolean, waitMs = 10_000): Promise<void> {
  const { isProcessRunning, isSameProcess, isStillRunning } = await import('../../gateway/pid-lock');
  const address = addressOf(options);
  const found = await findGateway(address);
  if (!found) throw new Error(`No gateway PID lock found. Gateway may not be running on ${written(address)}`);
  const { lock, info } = found;
  const { pid } = info;
  const say = (text: string, result: Record<string, unknown>) =>
    console.log(isJson ? JSON.stringify({ success: true, ...result, pid, host: info.host, port: info.port }) : text);
  // This process is no gateway, so the number was given out again.
  if (!info.isRunning || pid === process.pid) {
    const removed = await lock.clearStale();
    return say(`The gateway on ${written(address)} is not running any more (${removed ? 'stale lock removed' : `its lock ${lock.lockFile} could not be removed`}).`, { stopped: false });
  }

  if (!options.force && await isSameProcess(info) === undefined) {
    throw new Error(`The system does not say since when process ${pid} runs, so it may be another program than the gateway of ${lock.lockFile}. Look at it, and end it with: ${stopCommand(address)} --force`);
  }

  /** Whether the process ended, after a signal and the time it gets. */
  const end = async (signal: NodeJS.Signals, ms: number): Promise<boolean> => {
    try {
      process.kill(pid, signal);
    } catch (error) {
      const { code } = error as NodeJS.ErrnoException;
      if (code === 'ESRCH') return true;
      if (code === 'EPERM') throw new Error(`The gateway (PID ${pid}) belongs to another user, who has to stop it.`);
      throw error;
    }
    for (const until = Date.now() + ms; Date.now() < until;) {
      if (!isProcessRunning(pid)) return true;
      await new Promise((resolve) => setTimeout(resolve, Math.min(100, ms)));
    }
    // By now another program may have its id, which must not get the next signal.
    return !(await isStillRunning(info));
  };
  if (!(await end('SIGTERM', waitMs)) && !(options.force && await end('SIGKILL', 5000))) {
    throw new Error(`The gateway (PID ${pid}) did not end within ${waitMs / 1000} seconds. ${options.force ? 'The system does not end it either.' : `End it at once with: ${stopCommand(address)} --force`}`);
  }
  await lock.clearStale(); // A gateway that was ended at once leaves its file.
  say(`Gateway stopped (PID ${pid})`, { stopped: true });
}
