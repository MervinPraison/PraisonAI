/**
 * Runs an Agent for one web request (`createRouteHandler({ agent })`).
 *
 * The agent given to a route is a module-level object that answers every
 * visitor, and an Agent remembers its conversation. So each request talks to
 * its own copy, which starts with the conversation the request itself brings.
 * Tools, knowledge, the model client and a memory file stay shared.
 */
import { Memory } from '../memory/memory';

/** What a route needs from an agent. */
export interface RouteAgent {
  chat(prompt: string): Promise<unknown>;
  stream?(prompt: string): AsyncIterable<string>;
}

/** The request does not say what to ask: answered with 400. */
export class BadRequestError extends Error {
  readonly name = 'BadRequestError';
}

interface Turn { role: 'user' | 'assistant'; content: string }

/** Text of a chat message: a string, content parts, or an AI SDK UI message. */
function textOf(message: any): string {
  const content = message?.content ?? message?.parts;
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content.filter(part => part?.type === 'text' && typeof part.text === 'string').map(part => part.text).join('');
}

/** The prompt, and the earlier turns when the body carries a `messages` list. */
function readBody(body: any): { prompt: string; history: Turn[] } {
  const turns: Turn[] = (Array.isArray(body?.messages) ? body.messages : [])
    // Only what was said: a visitor must not set the agent's instructions.
    .filter((message: any) => message?.role === 'user' || message?.role === 'assistant')
    .map((message: any) => ({ role: message.role, content: textOf(message) }))
    .filter((turn: Turn) => turn.content !== '');

  const direct = [body?.message, body?.prompt, body?.input].find(value => typeof value === 'string' && value !== '');
  if (direct !== undefined) return { prompt: direct, history: turns };
  const last = turns.pop();
  if (last?.role !== 'user') {
    throw new BadRequestError('Send { "message": "..." }, or { "messages": [...] } ending with a user message.');
  }
  return { prompt: last.content, history: turns };
}

/** Same class and field values, with its own arrays, maps, sets and plain records. */
function copyInstance(source: any): any {
  const copy = Object.create(Object.getPrototypeOf(source), Object.getOwnPropertyDescriptors(source));
  for (const key of Object.keys(copy)) {
    const value = copy[key];
    if (Array.isArray(value)) copy[key] = [...value];
    else if (value instanceof Map) copy[key] = new Map(value);
    else if (value instanceof Set) copy[key] = new Set(value);
    else if (value && Object.getPrototypeOf(value) === Object.prototype) copy[key] = { ...value };
  }
  return copy;
}

const prepared = new WeakMap<object, Promise<void>>();

/** Load credentials, skills, tools and knowledge once, not once per request. */
function prepare(agent: any): Promise<void> {
  let ready = prepared.get(agent);
  if (!ready) {
    ready = (async () => {
      for (const step of [
        'ensureAuthCredentials', 'ensureSkillsPrompt', 'ensureWebTool',
        'ensureToolsetTools', 'ensureKnowledgeLoaded', 'ensureLearnManager',
      ]) {
        if (typeof agent[step] === 'function') await agent[step]();
      }
    })();
    prepared.set(agent, ready);
    ready.catch(() => prepared.delete(agent));
  }
  return ready;
}

/** A copy with its own conversation. Anything but an SDK Agent is used as it is. */
async function forRequest(agent: any, history: Turn[]): Promise<RouteAgent> {
  if (typeof agent.getHistory !== 'function' || typeof agent.setHistory !== 'function') return agent;
  await prepare(agent);
  const copy = copyInstance(agent);
  for (const key of ['memory', 'contextManager', '_doomLoop']) {
    if (copy[key] && (key !== 'memory' || copy[key] instanceof Memory)) copy[key] = copyInstance(copy[key]);
  }
  copy.setHistory(history);
  copy.sessionId = globalThis.crypto.randomUUID();
  copy.dbInitialized = true; // nothing saved under this new id
  // Handoff tools are bound to the agent that registered them.
  if (typeof copy.executeHandoff === 'function') {
    for (const handoff of copy.handoffs ?? []) {
      copy.registerToolFunction(handoff.getToolDefinition().name, (args: unknown) => copy.executeHandoff(handoff, args));
    }
  }
  return copy;
}

/** Answer one request body: the whole text, or a stream of it. */
export async function runAgentRequest(
  agent: RouteAgent,
  body: unknown,
  streaming: boolean
): Promise<{ text: string } | { textStream: AsyncIterable<string> }> {
  const { prompt, history } = readBody(body);
  const own = await forRequest(agent, history);
  if (streaming && typeof own.stream === 'function') return { textStream: own.stream(prompt) };
  const reply: any = await own.chat(prompt);
  return { text: typeof reply === 'string' ? reply : reply?.text ?? JSON.stringify(reply) };
}
