/**
 * The one bind guard every TS network server calls before `listen()`.
 * Mirrors Python's `praisonaiagents.agent.launch_security.require_bind_token`.
 */
import { createHash, timingSafeEqual } from 'crypto';
import type { IncomingMessage } from 'http';

/** True for localhost, ::1 and the whole 127.0.0.0/8 range. */
export function isLoopbackHost(host: string): boolean {
    const h = host.trim().toLowerCase().replace(/^\[|\]$/g, '');
    if (h === 'localhost' || h === '::1' || h === '0:0:0:0:0:0:0:1') return true;
    const v4 = h.startsWith('::ffff:') ? h.slice(7) : h;
    return /^127(\.(25[0-5]|2[0-4]\d|1?\d?\d)){3}$/.test(v4);
}

/** Loopback may run keyless; a non-loopback host without a token throws. */
export function requireBindToken(
    host: string,
    token: string | undefined | null,
    opts: { server: string; hint: string },
): void {
    if (token || isLoopbackHost(host)) return;
    throw new Error(
        `${opts.server} refuses to bind non-loopback host '${host}' without an auth token. ` +
        `${opts.hint}, or bind to 127.0.0.1.`,
    );
}

/** A name that can only mean this machine. */
export const isLocalName = (hostname: string): boolean => isLoopbackHost(hostname) || hostname.toLowerCase().endsWith('.localhost');

/**
 * Whether a web page of another site sends this request to a server that only
 * this machine should reach: a browser names the page (`Origin`), and the page's
 * own name was made to point here, with this server's port. Programs, and
 * requests that a proxy passes on, are not meant.
 */
export function isFromForeignPage(req: IncomingMessage): boolean {
    const { host = '', origin } = req.headers;
    if (origin === undefined) return false;
    const [, hostname, port = '80'] = /^(\[[^\]]*\]|[^:]*)(?::(\d+))?$/.exec(host) ?? [];
    return hostname === undefined || (!isLocalName(hostname) && Number(port) === req.socket.localPort);
}

export const FOREIGN_PAGE = 'Refused: this address belongs to a web page of another site. '
    + 'Open the server as localhost, or give it a token or `corsOrigins`.';

/** The host name in an address, or '' when it is none. */
function hostnameOf(url: string): string {
    try {
        return new URL(url).hostname;
    } catch {
        return '';
    }
}

/**
 * Whether `Host` names this machine (or a host of `allowedOrigins`), and `Origin`,
 * when there is one, a page of this machine. For a server without a token.
 * Python: `is_loopback_request` in `origin_guard.py`.
 */
export function isLoopbackRequest(req: IncomingMessage, allowedOrigins?: string[]): boolean {
    const { host = '', origin } = req.headers;
    const hostname = hostnameOf(`http://${host}`);
    if (!isLocalName(hostname) && !allowedOrigins?.some((allowed) => hostnameOf(allowed) === hostname)) return false;
    return origin === undefined || isLocalName(hostnameOf(origin));
}

/** Constant-time token check; a missing or empty value never matches. */
export function tokenMatches(supplied: unknown, expected: string | undefined | null): boolean {
    if (typeof supplied !== 'string' || !supplied || !expected) return false;
    const digest = (v: string) => createHash('sha256').update(v, 'utf8').digest();
    return timingSafeEqual(digest(supplied), digest(expected));
}
