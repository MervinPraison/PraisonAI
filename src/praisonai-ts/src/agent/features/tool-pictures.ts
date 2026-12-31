/**
 * Pictures that tools return (Python parity: `build_tool_result_message_pair()` in
 * `agent/tool_execution.py`).
 *
 * Most providers take no picture in a `tool` message. So that message says
 * `[image: image/png]`, and one `user` message with the pictures follows after all
 * results of the round, which have to stay together. The pictures belong to the turn:
 * the conversation that is kept and saved has the short text only.
 */
import { PICTURE_NOTES, pictureOf, type PictureLink } from '../../llm/providers/image-parts';
import type { Message, TurnTranscript } from './turn-transcript';
import type { ModelPort } from '../loop/types';

/** The formats that every provider reads. */
const FORMATS = /^data:image\/(png|jpeg|gif|webp);base64,/;
/** Claude takes no picture above 5 MB, measured as base64. */
const MAX_LENGTH = 5_000_000;
/** Pictures that stay in the request. All of the latest round do, also when there are more. */
const MAX_PICTURES = 3;

const picturesOf = new WeakMap<object, PictureLink[]>();
const pictureMessages = new WeakSet<object>();

/** What a content part says, or undefined when it is neither text nor a picture with its data. */
function readPart(part: any): { text: string; picture?: PictureLink } | undefined {
  if (part?.type === 'text' && typeof part.text === 'string') return { text: part.text };
  let picture: PictureLink | undefined;
  try {
    // MCP writes the data of a picture into `data`.
    picture = pictureOf(part?.type === 'image' && typeof part.data === 'string' ? { ...part, image: part.data } : part);
    // A common wrong name, which providers refuse.
    if (picture) picture = { ...picture, url: picture.url.replace(/^data:image\/jpg([;,])/, 'data:image/jpeg$1') };
  } catch {
    return undefined;
  }
  // A link stays text: a result that comes from outside must not make anything fetch an address.
  const type = /^data:([^;,]+)[;,]/.exec(picture?.url ?? '')?.[1];
  if (!picture || !type) return undefined;
  if (!FORMATS.test(picture.url)) return { text: `[image: ${type}, not shown: use PNG, JPEG, GIF or WebP]` };
  if (picture.url.length > MAX_LENGTH) return { text: `[image: ${type}, not shown: larger than 5 MB as base64]` };
  return { text: `[image: ${type}]`, picture };
}

/** What stands for a part that cannot be read, beside parts that can. */
const asNote = (part: any): string => {
  // A type of data says it is media, such as audio; a plain object with a `data` field says nothing of the kind.
  const media = /^(image|file|audio|video)$/.test(part?.type) || typeof (part?.mimeType ?? part?.mediaType) === 'string';
  if (media && typeof (part.data ?? part.image) === 'string') return '[image: not shown]';
  try {
    return JSON.stringify(part) ?? '';
  } catch {
    return '[not shown]'; // a bigint, or an object that contains itself: the result and its picture stay
  }
};

/** The text and the pictures of a tool result made of content parts, or undefined when it is to stay as it is. */
export function splitToolResult(result: unknown): { text: string; pictures: PictureLink[] } | undefined {
  if (typeof result !== 'object' || result === null) return undefined;
  const given = Array.isArray(result) ? result : [result];
  if (!given.some((part) => part?.type && part.type !== 'text')) return undefined;
  const parts = given.map(readPart);
  const pictures = parts.flatMap((part) => part?.picture ?? []);
  // Something else that happens to have a `type`, such as search results.
  if (!pictures.length && parts.includes(undefined)) return undefined;
  return { text: parts.map((part, i) => part?.text ?? asNote(given[i])).join('\n'), pictures };
}

/** The pictures that a tool handed to `ToolContext.addPicture`, and what to say about those that cannot be shown. */
export function readPictures(added: readonly unknown[]): { pictures: PictureLink[]; notes: string[] } {
  const parts = added.map(readPart);
  return {
    pictures: parts.flatMap((part) => part?.picture ?? []),
    notes: parts.flatMap((part, i) => (part?.picture ? [] : part?.text ?? asNote(added[i]))),
  };
}

/** Remember the pictures that belong to the `tool` message `answer`. */
export function keepPictures(answer: object, pictures: PictureLink[] | undefined): void {
  if (pictures?.length) picturesOf.set(answer, pictures);
}

/** Whether `message` brings pictures of tools, and is not something the user wrote. */
export const isPictureMessage = (message: object): boolean => pictureMessages.has(message);

/** The results of a round for the guard against repeated calls: another picture is another result. */
export function comparable<T extends { content: string }>(answers: readonly T[]): Array<{ content: string }> {
  return answers.map((answer) => {
    const pictures = picturesOf.get(answer);
    return pictures ? { content: [answer.content, ...pictures.map(({ url }) => url)].join('\n') } : answer;
  });
}

function pictureMessage(content: unknown): Message {
  const message: Message = { role: 'user', content };
  pictureMessages.add(message);
  return message;
}

const count = (message: Message): number =>
  (Array.isArray(message.content) ? message.content.filter((part) => part.type === 'image_url').length : 0);

/** Add the results of one round to the request, then their pictures. Older pictures make room. */
export function addToolResults(messages: Message[], answers: ReadonlyArray<Message & { name: string }>): void {
  messages.push(...answers);
  const content = answers.flatMap((answer) => {
    const pictures = picturesOf.get(answer);
    picturesOf.delete(answer); // The answer stays in the history; its pictures must not stay with it
    return pictures ? [
      { type: 'text', text: `${PICTURE_NOTES.returned}${answer.name}, not written by the user:` },
      ...pictures.map((picture) => ({ type: 'image_url', image_url: picture })),
    ] : [];
  });
  if (!content.length) return;
  const added = pictureMessage(content);
  let room = MAX_PICTURES - count(added);
  for (let i = messages.length - 1; i >= 0; i--) {
    if (!pictureMessages.has(messages[i])) continue;
    room -= count(messages[i]);
    if (room < 0) messages[i] = pictureMessage(PICTURE_NOTES.earlier);
  }
  messages.push(added);
}

/** Whether the provider refused the request itself, as one that cannot read pictures does. */
function isRefused(error: any): boolean {
  for (let at = error, depth = 0; at && typeof at === 'object' && depth < 4; at = at.cause, depth++) {
    if ([400, 404, 413, 415, 422].includes(at.status ?? at.statusCode) || at.name === 'AI_UnsupportedFunctionalityError') return true;
    // llama.cpp without a vision part answers with 500.
    if (/image input is not supported/i.test(at.message)) return true;
  }
  return false;
}

/** What the model is told when pictures are left out: the names of them in the results say so too. */
const notShown = <M extends { role: string; content?: unknown }>(message: M): M => (message.role === 'tool' && typeof message.content === 'string'
  ? { ...message, content: message.content.replace(/\[image: (image\/[\w.+-]+)\]/g, '[image: $1, not shown]') } : message);

/**
 * `port`, without the messages with pictures once the provider has refused them: the request is
 * then the one a tool round without pictures makes, which every provider takes.
 */
export function leavingOutPictures(port: ModelPort, transcript: TurnTranscript, model: () => string): ModelPort {
  return {
    ...port,
    ask: async (request) => {
      if (transcript.withoutPictures !== model()) return port.ask(request);
      const reply = await port.ask({ ...request, messages: request.messages.filter((message) => !isPictureMessage(message)).map(notShown) });
      transcript.answeredWithout = true;
      return reply;
    },
  };
}

/**
 * Run one attempt of a turn. When the provider refuses a request with pictures of
 * tools, ask again without them: no list says which models can see.
 */
export async function withPictures<T>(
  run: () => Promise<T>, transcript: TurnTranscript, model: () => string, mayRepeat: () => boolean, onRefused: (error: unknown) => unknown,
): Promise<T> {
  try {
    return await run();
  } catch (error) {
    const shown = () => transcript.sent.some((message) => isPictureMessage(message) && count(message));
    // The model of now: a tool may have switched it.
    const refused = model();
    if (transcript.withoutPictures === refused || !isRefused(error) || !shown() || !mayRepeat()) throw error;
    transcript.withoutPictures = refused;
    transcript.answeredWithout = false;
    try {
      const answer = await run();
      await onRefused(error);
      return answer;
    } catch (again) {
      // A model that answered without them could not take them. Otherwise it was something
      // else, and a retry or another model gets them.
      if (transcript.answeredWithout) await onRefused(error);
      else transcript.withoutPictures = undefined;
      throw again;
    }
  }
}
