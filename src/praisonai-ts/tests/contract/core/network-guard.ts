/**
 * Refuses every socket that is not to 127.0.0.1, whichever client opens it
 * (fetch, node:http, node:https, a database driver), before any DNS lookup.
 */
import net from 'node:net';

export interface NetworkGuard {
  /** Addresses that were refused, as host:port. */
  readonly refused: string[];
  restore(): void;
}

export function blockOutsideNetwork(): NetworkGuard {
  const refused: string[] = [];
  const original = net.Socket.prototype.connect;
  net.Socket.prototype.connect = function (this: net.Socket, ...args: any[]) {
    // net.connect() passes its arguments on as one already-normalised array.
    const [first, second] = Array.isArray(args[0]) ? args[0] : args;
    const target =
      first !== null && typeof first === 'object'
        ? first
        : typeof first === 'string' && Number.isNaN(Number(first))
          ? { path: first }
          : { port: first, host: typeof second === 'string' ? second : undefined };
    if (target.path || target.host === '127.0.0.1') return (original as any).apply(this, args);
    const address = `${target.host ?? 'localhost'}:${target.port}`;
    refused.push(address);
    process.nextTick(() => this.destroy(new Error(`Contract suite: connection to ${address} refused`)));
    return this;
  } as typeof original;
  return {
    refused,
    restore: () => {
      net.Socket.prototype.connect = original;
    },
  };
}
