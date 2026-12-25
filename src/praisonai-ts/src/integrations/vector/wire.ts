/** What the vector databases differ in, translated in one place: ids, metadata and request size. */
import { nodeBuiltin } from '../../utils/node-builtin';

/** Holds the metadata a database cannot store as it is (objects, mixed lists), as JSON. */
const REST_KEY = '_praisonai_metadata';

const isPlain = (value: unknown): boolean =>
  typeof value === 'string' || typeof value === 'boolean' || (typeof value === 'number' && Number.isFinite(value));

/**
 * Metadata for a database that takes only texts, numbers, booleans and lists of
 * texts. Everything else goes into one JSON field; null and undefined are left out.
 */
export function packMetadata(metadata: Record<string, any> = {}, lists = true): Record<string, any> {
  const packed: Record<string, any> = {};
  const rest: Record<string, any> = {};
  for (const [key, value] of Object.entries(metadata)) {
    if (value === null || value === undefined) continue;
    const stored = isPlain(value) ||
      (lists && Array.isArray(value) && value.length > 0 && value.every((entry) => typeof entry === 'string'));
    (stored ? packed : rest)[key] = value;
  }
  if (Object.keys(rest).length > 0) packed[REST_KEY] = JSON.stringify(rest);
  return packed;
}

/** The metadata that was given to `packMetadata`. */
export function unpackMetadata(stored: Record<string, any>): Record<string, any> {
  const { [REST_KEY]: rest, ...metadata } = stored;
  return typeof rest === 'string' ? { ...metadata, ...JSON.parse(rest) } : metadata;
}

const UUID = /^[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}$/i;

/** `id` when it is a UUID, else a UUID that is always the same for this id. */
export async function uuidFor(id: string): Promise<string> {
  if (UUID.test(id)) return id;
  const { createHash } = await nodeBuiltin('crypto');
  const hash = createHash('sha1').update(`praisonai:${id}`).digest('hex');
  const variant = ((parseInt(hash[16], 16) & 3) | 8).toString(16);
  return `${hash.slice(0, 8)}-${hash.slice(8, 12)}-5${hash.slice(13, 16)}-${variant}${hash.slice(17, 20)}-${hash.slice(20, 32)}`;
}

/** Cut a list into requests of at most `count` entries and about `bytes` bytes of JSON. */
export function batches<T>(items: T[], count = 100, bytes = 1_500_000): T[][] {
  const result: T[][] = [];
  let size = 0;
  for (const item of items) {
    const length = JSON.stringify(item).length;
    const last = result[result.length - 1];
    if (last && last.length < count && size + length <= bytes) {
      last.push(item);
      size += length;
    } else {
      result.push([item]);
      size = length;
    }
  }
  return result;
}

/** A database that takes a request and never answers is given up after this long. */
const TIMEOUT_MS = 60_000;

/** Send one request and read the JSON answer; a failure names the service and what it said. */
export async function requestJson(
  service: string, url: string, init: RequestInit, headers: Record<string, string | undefined>,
  fetchImpl: typeof fetch = fetch,
): Promise<any> {
  const sent: Record<string, string> = { 'Content-Type': 'application/json' };
  for (const [name, value] of Object.entries(headers)) if (value) sent[name] = value;
  let response: Response;
  let text: string;
  try {
    response = await fetchImpl(url, { signal: AbortSignal.timeout(TIMEOUT_MS), ...init, headers: { ...sent, ...(init.headers as Record<string, string>) } });
    text = await response.text();
  } catch (error) {
    const cause = (error as { cause?: { code?: string; message?: string } }).cause;
    throw Object.assign(
      new Error(`${service} cannot be reached at ${new URL(url).origin}: ${cause?.code ?? cause?.message ?? (error as Error).message}`),
      { cause: error },
    );
  }
  if (!response.ok) {
    throw Object.assign(new Error(`${service} API error: ${response.status} - ${text}`), { status: response.status });
  }
  return text ? JSON.parse(text) : {};
}
