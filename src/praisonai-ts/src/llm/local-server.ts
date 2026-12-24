/**
 * Local model servers (`ollama/<model>`, `lm-studio/<model>`).
 *
 * Both speak the OpenAI chat API under `/v1`, so the built-in client can talk
 * to them without an extra package or a key. This file only works out where
 * the server is; it opens no connection.
 */

import { getEnv } from './openaiClientOptions';

interface LocalServer {
  port: number;
  /** Address variables, first one set wins. */
  urlEnv: readonly string[];
  keyEnv: string;
  /** Sent when no key is configured; these servers ignore it. */
  placeholderKey: string;
}

const LOCAL_SERVERS: Record<string, LocalServer> = {
  ollama: {
    port: 11434,
    urlEnv: ['OLLAMA_BASE_URL', 'OLLAMA_API_BASE', 'OLLAMA_HOST'],
    keyEnv: 'OLLAMA_API_KEY',
    placeholderKey: 'ollama',
  },
  'lm-studio': {
    port: 1234,
    urlEnv: ['LM_STUDIO_BASE_URL', 'LM_STUDIO_API_BASE'],
    keyEnv: 'LM_STUDIO_API_KEY',
    placeholderKey: 'lm-studio',
  },
};

/** True for providers that run on the user's own machine and need no key. */
export function isLocalServerProvider(providerId: string): boolean {
  return Object.prototype.hasOwnProperty.call(LOCAL_SERVERS, providerId);
}

/**
 * Base URL (ending in `/v1`) and key for a local server.
 * Address order: `baseURL`, the provider's own variables, then its usual port
 * on this machine. `OPENAI_API_KEY` is never used.
 *
 * @param providerId - Canonical id: `ollama` or `lm-studio`.
 * @example
 * // OLLAMA_HOST=gpu-box
 * resolveLocalServer('ollama'); // { baseURL: 'http://gpu-box:11434/v1', apiKey: 'ollama' }
 */
export function resolveLocalServer(
  providerId: string,
  options: { apiKey?: string; baseURL?: string } = {}
): { baseURL: string; apiKey: string } {
  const server = LOCAL_SERVERS[providerId];
  const root = [options.baseURL, ...server.urlEnv.map(getEnv)]
    .map(value => parseServerAddress(value, server.port))
    .find(Boolean) ?? `http://127.0.0.1:${server.port}`;
  // `/api` is Ollama's own protocol; the OpenAI one sits beside it.
  const base = root.replace(/\/api$/, '');
  return {
    baseURL: /\/v\d+$/.test(base) ? base : `${base}/v1`,
    apiKey: options.apiKey || getEnv(server.keyEnv) || server.placeholderKey,
  };
}

/**
 * `OLLAMA_HOST` rules, as in Python's `parse_ollama_host`: a bare host gets the
 * default port, while a full URL keeps the port of its scheme. A server's
 * "listen everywhere" address is reached through loopback.
 */
function parseServerAddress(value: string | undefined, defaultPort: number): string | undefined {
  const raw = value?.trim().replace(/\/+$/, '');
  if (!raw) return undefined;
  let url = raw;
  if (!raw.includes('://')) {
    const match = /^(\[[^\]]+\]|[^:/]*)(?::(\d+))?(\/.*)?$/.exec(raw);
    if (!match) return undefined;
    const [, host, port, path = ''] = match;
    url = /^\d+$/.test(host) && !port
      ? `http://127.0.0.1:${host}${path}`
      : `http://${host || '127.0.0.1'}:${port ?? defaultPort}${path}`;
  }
  return url.replace(/^(https?:\/\/)(?:0\.0\.0\.0|\[::\])(?=[:/]|$)/i, '$1127.0.0.1');
}
