/**
 * Per-call options of `Agent.chat` (Python parity: `agent/chat_mixin.py`
 * `chat()` / `_chat_impl()`).
 *
 * Four behaviours live here, each a direct port of what Python does with the
 * keyword argument of the same name:
 *
 * - `attachments`: images for THIS turn only. Python's
 *   `_build_multimodal_prompt` turns the text prompt plus a list of paths,
 *   URLs or data URIs into an OpenAI multimodal `content` array. The text
 *   still goes into history on its own; the attachment never does.
 * - `reasoningSteps`: Python forces a single NON-streaming completion for the
 *   turn (`llm/llm.py`: "If reasoning_steps is True, do a single
 *   non-streaming call"), because a reasoning response is only readable whole.
 * - `taskName` / `taskDescription` / `taskId`: metadata that Python threads
 *   through the whole turn into `display_interaction` and the interaction
 *   callbacks. Here the equivalent observer channel is the hooks manager, so
 *   the three travel on the `agent_start` / `agent_complete` hook contexts and
 *   are readable afterwards via `Agent.getTaskContext()`.
 * - `config`: Python only forwards it, unchanged, to a managed backend's
 *   `execute()` (`execution_mixin.py::_delegate_to_backend`). So does this.
 */

import { pictureOf } from '../../llm/providers/image-parts';
import { nodeBuiltin } from '../../utils/node-builtin';
import type { AgentChatCallOptions } from '../options';
import type { TypedOutput } from '../loop/typed-output';
import type { TemplateConfig } from './templates';
import { runStepOf } from '../run-scope';

/** A text part of a multimodal prompt (OpenAI `content` array). */
export interface PromptTextPart {
  type: 'text';
  text: string;
}

/** An image part of a multimodal prompt (OpenAI `content` array). */
export interface PromptImagePart {
  type: 'image_url';
  image_url: { url: string; detail?: string };
}

export type PromptPart = PromptTextPart | PromptImagePart;

/**
 * A prompt with pictures: content parts such as `{ type: 'text', text }` and
 * `createImagePart(...)`, or a message that holds them, such as the one from
 * `createMultimodalMessage(...)`.
 */
export type AgentPromptParts = readonly object[] | { content: string | readonly object[] };

/**
 * Split a prompt given as content parts into its text and, as `attachments`,
 * its pictures. The conversation then keeps the text only, as it does for
 * `attachments`. A plain prompt and its options pass through untouched.
 */
export function readPromptParts<T extends object>(
  prompt: string | AgentPromptParts,
  options: T | undefined
): [prompt: string, options: T | undefined] {
  if (typeof prompt !== 'object' || prompt === null) return [prompt, options];
  // `[{ role: 'user', content: [...] }]` is one message, given as a list.
  const [only, second] = Array.isArray(prompt) ? prompt : [prompt];
  const message = second === undefined && typeof only === 'object' && only !== null && 'content' in only ? only : prompt;
  const content = 'content' in message ? message.content as string | readonly object[] : message;
  if (typeof content === 'string') return [content, options];
  if (!Array.isArray(content)) return [prompt as unknown as string, options];
  const texts: string[] = [];
  const pictures: PromptImagePart[] = [];
  for (const part of content) {
    if (typeof part === 'string' || part?.type === 'text') {
      texts.push(typeof part === 'string' ? part : part.text);
      continue;
    }
    const picture = pictureOf(part);
    if (!picture) {
      throw new TypeError(`An Agent prompt cannot hold a part of type '${String(part?.type)}'. Use text and image parts.`);
    }
    pictures.push({ type: 'image_url', image_url: picture });
  }
  const attachments = [...((options as { attachments?: unknown[] } | undefined)?.attachments ?? []), ...pictures];
  return [texts.join('\n'), { ...options, attachments } as unknown as T];
}

/** What a call reads. A new option of `RunOptions` does not compile until it is here. */
export const RUN_OPTIONS: ReadonlySet<string> = new Set(Object.keys({
  temperature: 1, tools: 1, signal: 1, output: 1, stream: 1, attachments: 1, toolChoice: 1, seed: 1, outputJson: 1, outputPydantic: 1,
  previousResult: 1, skipRetrieval: 1, forceRetrieval: 1, reasoningSteps: 1, taskName: 1, taskDescription: 1, taskId: 1, config: 1,
  returnOutcome: 1, errorsAsNull: 1, resumeRunId: 1,
} satisfies Record<keyof AgentChatCallOptions, 1>));

/** Options that only some of the methods read. */
export type OnlySomeRead = ReadonlyArray<'errorsAsNull' | 'returnOutcome'>;

/** Warn once about each option of a call that nothing reads, those in `notHere` included. What it says is only loaded then. */
export function checkRunOptions(options: unknown, notHere: OnlySomeRead = []): void {
  let wrong = typeof options === 'function' || notHere.some((name) => (options as Record<string, unknown> | undefined)?.[name]);
  if (typeof options === 'object') for (const key in options) wrong ||= !RUN_OPTIONS.has(key) && (options as Record<string, unknown>)[key] !== undefined;
  if (wrong) void import('./unknown-options').then(({ reportUnknownRunOptions }) => reportUnknownRunOptions(options as object, notHere), () => undefined);
}

/**
 * Options right after the prompt, `agent.chat('Hi', { seed: 7, signal })`, or in
 * their own places. `signal` and `previousResult` are taken out of them, so that
 * the cache does not see them as options.
 */
export function readRunOptions<T extends { previousResult?: string; signal?: AbortSignal }>(
  given: string | T | undefined,
  signal: AbortSignal | undefined,
  options: T | undefined,
  notHere?: OnlySomeRead
): [previousResult: string | undefined, signal: AbortSignal | undefined, options: T | undefined] {
  const placed = typeof given !== 'object' || given === null;
  const all = placed ? options : given;
  checkRunOptions(typeof given === 'function' ? given : all, notHere);
  if (all?.signal === undefined && all?.previousResult === undefined) return [placed ? given : undefined, signal, all];
  const { previousResult, signal: own, ...rest } = all;
  return [placed ? given ?? previousResult : previousResult, own ?? signal, rest as unknown as T];
}

/** Whether `output` of a call is a schema, or an object that the caller takes for one. Any other `output` says what is printed. */
export function givesSchema(options: { output?: unknown } | undefined): boolean {
  const output = options?.output;
  return (typeof output === 'object' && output !== null) || typeof output === 'function';
}

/** `options` with a {@link TypedOutput} in the place of the schema in `output`. */
export async function readOutputSchema<T extends object>(options: T, templates?: TemplateConfig): Promise<T> {
  return (await import('../loop/typed-output')).withTypedOutput(options, templates);
}

/** What {@link readOutputSchema} made of `output`, unless this turn is only a step on the way to the answer. */
export function typedOutputOf(options: { output?: unknown } | undefined): TypedOutput | undefined {
  return givesSchema(options) && !runStepOf(options)?.draft ? options!.output as TypedOutput : undefined;
}

/**
 * Task metadata for one turn (Python's `task_name` / `task_description` /
 * `task_id` triple). `undefined` when the caller named none of the three.
 */
export interface TaskContext {
  name?: string;
  description?: string;
  id?: string;
}

/** Python's `_build_multimodal_prompt` extension → media-type table. */
const IMAGE_MEDIA_TYPES: Readonly<Record<string, string>> = Object.freeze({
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
});

/** Build the {@link TaskContext} for a turn, or `undefined` when unused. */
export function resolveTaskContext(opts: {
  taskName?: string;
  taskDescription?: string;
  taskId?: string;
}): TaskContext | undefined {
  const { taskName, taskDescription, taskId } = opts;
  if (taskName === undefined && taskDescription === undefined && taskId === undefined) return undefined;
  const context: TaskContext = {};
  if (taskName !== undefined) context.name = taskName;
  if (taskDescription !== undefined) context.description = taskDescription;
  if (taskId !== undefined) context.id = taskId;
  return context;
}

/**
 * Merge a {@link TaskContext} into a hook/observer payload. Absent fields are
 * not written, so a hook can tell "no task metadata" from "an empty name".
 */
export function withTaskContext<T extends Record<string, unknown>>(
  payload: T,
  task: TaskContext | undefined
): T {
  if (!task) return payload;
  const merged = { ...payload } as Record<string, unknown>;
  if (task.name !== undefined) merged.taskName = task.name;
  if (task.description !== undefined) merged.taskDescription = task.description;
  if (task.id !== undefined) merged.taskId = task.id;
  return merged as T;
}

/**
 * Python `_build_multimodal_prompt`: a string when there is nothing to
 * attach, otherwise the OpenAI multimodal `content` array with the text first.
 *
 * A local image file is read and inlined as a base64 data URI; an
 * `http(s)://` or `data:` attachment is passed through as a URL. Anything
 * else (a missing file, a non-image extension, an unreadable file) is
 * reported through `onWarning` and skipped -- exactly Python's behaviour,
 * which logs and continues rather than failing the turn.
 *
 * `readFile` is injectable so a test need not touch the filesystem.
 */
export async function buildMultimodalPrompt(
  prompt: string,
  attachments: ReadonlyArray<string | PromptImagePart> | undefined,
  options: {
    onWarning?: (message: string) => void;
    readFile?: (file: string) => Buffer | null | Promise<Buffer | null>;
  } = {}
): Promise<string | PromptPart[]> {
  if (!attachments || attachments.length === 0) return prompt;

  const warn = options.onWarning ?? (() => {});
  const read = options.readFile ?? defaultReadFile;
  const content: PromptPart[] = [{ type: 'text', text: prompt }];

  for (const attachment of attachments) {
    if (typeof attachment === 'object' && attachment?.type === 'image_url') {
      content.push(attachment);
      continue;
    }
    if (typeof attachment !== 'string' || attachment.length === 0) {
      warn(`Ignoring an attachment that is not a path, URL or data URI: ${String(attachment)}`);
      continue;
    }
    if (/^(https?:\/\/|data:)/.test(attachment)) {
      content.push({ type: 'image_url', image_url: { url: attachment } });
      continue;
    }
    const ext = extensionOf(attachment);
    const mediaType = IMAGE_MEDIA_TYPES[ext];
    if (!mediaType) {
      warn(`Ignoring attachment "${attachment}": only ${Object.keys(IMAGE_MEDIA_TYPES).join(', ')} images are supported.`);
      continue;
    }
    const bytes = await read(attachment);
    if (bytes === null) {
      warn(`Failed to load attachment "${attachment}"; it is not readable.`);
      continue;
    }
    content.push({
      type: 'image_url',
      image_url: { url: `data:${mediaType};base64,${bytes.toString('base64')}` },
    });
  }

  return content;
}

function extensionOf(file: string): string {
  const dot = file.lastIndexOf('.');
  const slash = Math.max(file.lastIndexOf('/'), file.lastIndexOf('\\'));
  return dot > slash ? file.slice(dot).toLowerCase() : '';
}

async function defaultReadFile(file: string): Promise<Buffer | null> {
  try {
    const fs = await nodeBuiltin('fs');
    if (!fs.existsSync(file) || !fs.statSync(file).isFile()) return null;
    return fs.readFileSync(file);
  } catch {
    return null;
  }
}
