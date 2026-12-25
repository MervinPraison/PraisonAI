/** The parts of a message that a client sent, and what the agent is asked because of them. */

export interface Part {
  text?: string;
  data?: unknown;
  url?: string;
  /** Base64 */
  raw?: string;
  filename?: string;
  mediaType?: string;
  metadata?: Record<string, unknown>;
}

/** The message holds a kind of file that the agent cannot be shown. */
export class UnreadablePartError extends Error {}

/** @param looks The agent takes pictures. Else they are only named. */
export function promptOf(parts: Part[], looks: boolean): { text: string; attachments: string[] } {
  const attachments: string[] = [];
  const lines = parts.map(({ text, data, url, raw, mediaType = '', filename }) => {
    if (text !== undefined) return text;
    if (data !== undefined) return JSON.stringify(data);
    const picture = looks && /^image\/[\w.+-]+$/.test(mediaType);
    if (url !== undefined) {
      // Only an address on the web: an attachment of any other form is read from this machine.
      if (!picture || !/^https?:\/\//i.test(url)) return `[file: ${url}]`;
      attachments.push(url);
      return '';
    }
    if (picture) {
      attachments.push(`data:${mediaType};base64,${raw}`);
      return '';
    }
    if (/^(text\/|application\/json\b)/.test(mediaType)) {
      return `${filename ? `${filename}:\n` : ''}${Buffer.from(raw ?? '', 'base64').toString('utf8')}`;
    }
    throw new UnreadablePartError(`Cannot read a file of type ${mediaType || 'unknown'}`);
  });
  return { text: lines.filter(Boolean).join('\n'), attachments };
}
