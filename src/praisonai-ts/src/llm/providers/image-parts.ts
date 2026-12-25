/**
 * Reads the pictures of a message. The SDK keeps them in OpenAI's `image_url`
 * form; the parts of `createImagePart()` and of the AI SDK are read as well.
 */

export type ImageSource = { mediaType: string; data: string } | { mediaType: string; url: string };

const MEDIA_TYPES: Record<string, string> = { png: 'image/png', gif: 'image/gif', webp: 'image/webp' };

/** How each format begins when written as base64. */
const BASE64_STARTS: Array<[string, string]> = [
  ['iVBOR', 'image/png'], ['/9j/', 'image/jpeg'], ['R0lGOD', 'image/gif'], ['UklGR', 'image/webp'],
];

/** A picture as OpenAI writes it: a link or a data URI, with an optional `detail`. */
export interface PictureLink { url: string; detail?: string }

/** The picture in a content part, however it was written, or undefined when the part is something else. */
export function pictureOf(part: any): PictureLink | undefined {
  if (part?.type === 'image_url') {
    return typeof part.image_url === 'string' ? { url: part.image_url } : part.image_url;
  }
  const mediaType: string | undefined = part?.mimeType ?? part?.mediaType;
  const given = part?.type === 'image' ? part.image ?? part.url
    : part?.type === 'file' && mediaType?.startsWith('image') ? part.data : undefined;
  return given === undefined || given === null ? undefined : { url: toLink(given, mediaType) };
}

function toLink(image: unknown, mediaType?: string): string {
  if (image instanceof URL) return image.href;
  if (typeof image === 'string' && /^(https?:|data:)/i.test(image)) return image;
  const base64 = typeof image === 'string' ? image : toBase64(image);
  if (!base64 || !/^[A-Za-z0-9+/\s]+={0,2}\s*$/.test(base64)) {
    throw new TypeError(
      `Cannot read the picture ${typeof image === 'string' ? JSON.stringify(image.slice(0, 80)) : `(${typeof image})`}. ` +
      'Give an http(s) link, a data URI, base64 text, bytes, or the path of an existing file to createImagePart().'
    );
  }
  const known = BASE64_STARTS.find(([start]) => base64.startsWith(start))?.[1];
  return `data:${mediaType?.includes('/') ? mediaType : known ?? 'image/jpeg'};base64,${base64}`;
}

function toBase64(value: unknown): string | undefined {
  const bytes = value instanceof ArrayBuffer ? new Uint8Array(value)
    : ArrayBuffer.isView(value) ? new Uint8Array(value.buffer, value.byteOffset, value.byteLength) : undefined;
  if (!bytes) return undefined;
  if (typeof Buffer !== 'undefined') return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

/** Message content for an OpenAI-compatible API; anything but a picture stays as it is. */
export function toOpenAIContent<T>(content: T): T {
  if (!Array.isArray(content)) return content;
  return content.map((part) => {
    const picture = part?.type === 'image_url' && typeof part.image_url !== 'string' ? undefined : pictureOf(part);
    return picture ? { type: 'image_url', image_url: picture } : part;
  }) as T;
}

/** Claude refuses an empty text part, which a picture without a question comes with. */
export function withoutEmptyText(content: any[]): any[] {
  const parts = content.filter((part) => part?.type !== 'text' || part.text?.trim());
  return parts.length > 0 ? parts : content;
}

/**
 * Turn message content into a provider's own parts. Text stays text, and each
 * picture goes through `toImagePart`.
 */
export function convertContent<T>(
  content: unknown,
  toTextPart: (text: string) => T,
  toImagePart: (image: ImageSource, detail?: string) => T,
): T[] {
  if (!Array.isArray(content)) return [toTextPart((content as string) || '')];
  return withoutEmptyText(content).map((part) => {
    if (part?.type === 'text') return toTextPart(part.text);
    const picture = pictureOf(part);
    return picture ? toImagePart(readImage(picture.url), picture.detail) : part;
  });
}

export function readImage(url: string): ImageSource {
  if (!url.startsWith('data:')) {
    const extension = /\.(\w+)(?:[?#]|$)/.exec(url)?.[1].toLowerCase() ?? '';
    return { mediaType: MEDIA_TYPES[extension] ?? 'image/jpeg', url };
  }
  const comma = url.indexOf(',');
  const [mediaType, ...flags] = url.slice(5, comma).split(';');
  if (comma < 0 || flags[flags.length - 1] !== 'base64') {
    throw new Error('A picture given as a data URI must be base64: data:image/png;base64,...');
  }
  return { mediaType, data: url.slice(comma + 1) };
}
