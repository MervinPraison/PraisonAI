/** Reads the pictures of a message, which the SDK keeps in OpenAI's `image_url` form. */

export type ImageSource = { mediaType: string; data: string } | { mediaType: string; url: string };

const MEDIA_TYPES: Record<string, string> = { png: 'image/png', gif: 'image/gif', webp: 'image/webp' };

/**
 * Turn message content into a provider's own parts. Text stays text, and each
 * picture goes through `toImagePart`.
 */
export function convertContent<T>(
  content: unknown,
  toTextPart: (text: string) => T,
  toImagePart: (image: ImageSource) => T,
): T[] {
  if (!Array.isArray(content)) return [toTextPart((content as string) || '')];
  return content.map((part) => part?.type === 'image_url'
    ? toImagePart(readImage(part.image_url.url))
    : part?.type === 'text' ? toTextPart(part.text) : part);
}

function readImage(url: string): ImageSource {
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
