/**
 * Reads the pictures of a message. The SDK keeps them in OpenAI's `image_url`
 * form; the parts of `createImagePart()` and of the AI SDK are read as well.
 */
import { toBase64 } from '../../utils/base64';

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
  const base64 = typeof image === 'string' ? image : base64Of(image);
  if (!base64 || !isBase64Data(base64)) {
    throw new TypeError(
      `Cannot read the picture ${typeof image === 'string' ? JSON.stringify(image.slice(0, 80)) : `(${typeof image})`}. ` +
      'Give an http(s) link, a data URI, base64 text, bytes, or the path of an existing file to createImagePart().'
    );
  }
  const known = BASE64_STARTS.find(([start]) => base64.startsWith(start))?.[1];
  return `data:${mediaType?.includes('/') ? mediaType : known ?? 'image/jpeg'};base64,${base64}`;
}

function base64Of(value: unknown): string | undefined {
  if (value instanceof ArrayBuffer) return toBase64(new Uint8Array(value));
  return ArrayBuffer.isView(value) ? toBase64(new Uint8Array(value.buffer, value.byteOffset, value.byteLength)) : undefined;
}

/** Whether this is the base64 of something, perhaps in lines. No two parts of the pattern can take the same space. */
export const isBase64Data = (data: string): boolean => /^\s*[A-Za-z0-9+/][A-Za-z0-9+/\s]*(?:=\s*){0,2}$/.test(data);

/** How the messages begin that an Agent makes about the pictures of tools. The router reads past them. */
export const PICTURE_NOTES = {
  returned: 'Returned by the tool ',
  earlier: '(An earlier picture was here. It is no longer shown.)',
} as const;

/** Whether this is the whole beginning of such a message: a user can write the first words too. */
export const isPictureNote = (text: string): boolean => text === PICTURE_NOTES.earlier
  || (text.startsWith(PICTURE_NOTES.returned) && /^\S+, not written by the user:/.test(text.slice(PICTURE_NOTES.returned.length)));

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
