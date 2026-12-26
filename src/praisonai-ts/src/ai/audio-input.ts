/** Reads a recording, however the caller gives it, for the transcription functions. */
import { base64Bytes } from '../utils/base64';
import { nodeBuiltin } from '../utils/node-builtin';

/** Bytes, a stream, an http(s) link, a data URI, base64 text or the path of a file. */
export type AudioInput = Uint8Array | ArrayBuffer | ReadableStream | AsyncIterable<Uint8Array> | string;

export async function audioBytes(audio: AudioInput): Promise<Uint8Array> {
  if (typeof audio !== 'string') {
    if (ArrayBuffer.isView(audio)) return new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength);
    if (typeof (audio as any)?.getReader === 'function') return readAll(new Response(audio as ReadableStream));
    if (typeof (audio as any)?.[Symbol.asyncIterator] === 'function') return joinChunks(audio as AsyncIterable<Uint8Array>);
    return new Uint8Array(audio as ArrayBuffer);
  }
  if (/^https?:\/\//i.test(audio)) {
    const response = await fetch(audio);
    // The page that says "not found" must not be sent off as a recording.
    if (!response.ok) throw new Error(`Cannot download the audio ${audio}: the server answered ${response.status}.`);
    return readAll(response);
  }
  const base64 = audio.startsWith('data:') ? audio.slice(audio.indexOf(',') + 1) : audio;
  // Base64 has no dot, and a file name with an extension does.
  return base64 !== audio || !audio.includes('.') ? base64Bytes(base64) : readAudioFile(audio);
}

/** The bytes of a local file. */
export async function readAudioFile(file: string): Promise<Uint8Array> {
  const fs = await nodeBuiltin('fs');
  try {
    return await fs.promises.readFile(file);
  } catch (error) {
    throw new Error(`Cannot read the audio "${file}": ${(error as Error).message}`);
  }
}

/** A name that says what the recording is: servers read the type from the extension. */
export function audioFileName(bytes: Uint8Array): string {
  const start = String.fromCharCode(...bytes.subarray(0, 12));
  const type = start.startsWith('RIFF') ? 'wav'
    : start.startsWith('OggS') ? 'ogg'
    : start.startsWith('fLaC') ? 'flac'
    : start.startsWith('\x1aE\xdf\xa3') ? 'webm'
    : start.slice(4, 8) === 'ftyp' ? 'm4a'
    : 'mp3';
  return `audio.${type}`;
}

async function readAll(response: Response): Promise<Uint8Array> {
  return new Uint8Array(await response.arrayBuffer());
}

async function joinChunks(chunks: AsyncIterable<Uint8Array>): Promise<Uint8Array> {
  const parts: Uint8Array[] = [];
  for await (const chunk of chunks) parts.push(chunk);
  const joined = new Uint8Array(parts.reduce((length, part) => length + part.length, 0));
  let at = 0;
  for (const part of parts) {
    joined.set(part, at);
    at += part.length;
  }
  return joined;
}
