/**
 * What the media agents share: turning the image a caller names (URL, data URI
 * or local file) into something a model can be sent, and writing files. Loads
 * `fs` only for a file.
 */
import type { LLMConfig } from '../../llm';
import { nodeBuiltin } from '../../utils/node-builtin';

/** How closely a model looks at a picture. */
export type ImageDetail = 'low' | 'high' | 'auto';

/** Where the models of a media agent are, when not where the environment says. */
export interface MediaConnection {
  /** API key (default: the provider's environment variable) */
  apiKey?: string;
  /** Address of the API (default: `OPENAI_BASE_URL`, or the provider's own) */
  baseURL?: string;
}

/** The `llm` option of an Agent for `model`, with the settings that were given. */
export function mediaModel(
  model: string,
  { apiKey, baseURL }: MediaConnection,
  limits: Pick<LLMConfig, 'maxTokens'> = {}
): string | LLMConfig {
  const given = Object.entries({ apiKey, baseURL, ...limits }).filter(([, value]) => value !== undefined);
  return given.length > 0 ? { model, ...Object.fromEntries(given) } : model;
}

const IMAGE_TYPES: ReadonlyMap<string, string> = new Map([
  ['png', 'image/png'],
  ['jpg', 'image/jpeg'],
  ['jpeg', 'image/jpeg'],
  ['gif', 'image/gif'],
  ['webp', 'image/webp'],
]);

/**
 * An `http(s)://` or `data:` image is returned as it is; a local file is read
 * and returned as a base64 data URI (an unknown extension is sent as PNG, as in
 * Python's VisionAgent). A file that cannot be read throws: skipping it would
 * leave the model to describe a picture it never received.
 */
export async function toImageUrl(image: string): Promise<string> {
  if (typeof image !== 'string' || image.length === 0) {
    throw new Error('An image is required: pass a URL, a data URI or a file path.');
  }
  if (/^(https?:\/\/|data:)/i.test(image)) return image;

  const fs = await nodeBuiltin('fs');
  let bytes: Buffer;
  try {
    bytes = await fs.promises.readFile(image);
  } catch (error) {
    throw new Error(`Cannot read the image "${image}": ${(error as Error).message}`);
  }
  const extension = /\.([a-z0-9]+)$/i.exec(image)?.[1].toLowerCase() ?? '';
  return `data:${IMAGE_TYPES.get(extension) ?? 'image/png'};base64,${bytes.toString('base64')}`;
}

/** An image as part of a message. */
export async function toImagePart(image: string, detail?: ImageDetail) {
  return { type: 'image_url' as const, image_url: { url: await toImageUrl(image), ...(detail ? { detail } : {}) } };
}

/** The bytes and type of an image named by URL, data URI or path. */
export async function readImageBytes(image: string): Promise<{ bytes: Uint8Array; mediaType: string }> {
  const url = await toImageUrl(image);
  // Both kinds: `fetch` reads data URIs too.
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot download the image ${url}: the server answered ${response.status}.`);
  const mediaType = response.headers.get('content-type')?.split(';')[0] || 'image/png';
  if (!mediaType.startsWith('image/')) throw new Error(`Cannot use ${url.slice(0, 200)}: it is ${mediaType}, not an image.`);
  return { bytes: new Uint8Array(await response.arrayBuffer()), mediaType };
}

/** Write a file the caller asked for. */
export async function saveFile(file: string, bytes: Uint8Array): Promise<void> {
  await (await nodeBuiltin('fs')).promises.writeFile(file, bytes);
}
