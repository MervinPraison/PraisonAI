/**
 * Turns the image a caller names (URL, data URI or local file) into something
 * a model can be sent. Used by the media agents; loads `fs` only for a file.
 */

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

  // Computed specifier: keeps `fs` off the browser bundle graph.
  const fs: typeof import('fs') = await import(/* @vite-ignore */ ['n', 'ode:fs'].join(''));
  let bytes: Buffer;
  try {
    bytes = await fs.promises.readFile(image);
  } catch (error) {
    throw new Error(`Cannot read the image "${image}": ${(error as Error).message}`);
  }
  const extension = /\.([a-z0-9]+)$/i.exec(image)?.[1].toLowerCase() ?? '';
  return `data:${IMAGE_TYPES.get(extension) ?? 'image/png'};base64,${bytes.toString('base64')}`;
}
