/**
 * Runs an Agent for one web request (`createRouteHandler({ agent })`).
 *
 * The agent given to a route is a module-level object that answers every
 * visitor, and an Agent remembers its conversation. So each request talks to
 * its own copy, which starts with the conversation the request itself brings.
 * Tools, knowledge, the model client and a memory file stay shared.
 */
import { forkAgent, isSdkAgent, isSdkTeam, prepareAgent, sharesMemory } from '../agent/fork';
import type { Agent } from '../agent/simple';
import { linkAbortSignal } from '../utils/abort-link';
import { markServesOthers } from '../utils/serves-others';

/** What a route needs from an agent. */
export interface RouteAgent {
  chat(prompt: string): Promise<unknown>;
  stream?(prompt: string, options?: { signal?: AbortSignal }): AsyncIterable<string>;
  streamEvents?(prompt: string, options?: { signal?: AbortSignal }): AsyncIterable<unknown>;
}

/** The agent of a route, or a function that makes one for each request. */
export type RouteAgentSource = RouteAgent | (() => RouteAgent | Promise<RouteAgent>);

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

const prepared = new WeakMap<object, Promise<void>>();

/** Load credentials, skills, tools and knowledge once, not once per request. */
function prepare(agent: any): Promise<void> {
  let ready = prepared.get(agent);
  if (!ready) {
    if (sharesMemory(agent)) {
      console.warn(
        `The agent "${agent.name}" of this route has a memory file or custom memory store, which all visitors share. ` +
        'Use `memory: true` to keep what one visitor said out of the answers to others.'
      );
    }
    ready = prepareAgent(agent);
    prepared.set(agent, ready);
    ready.catch(() => prepared.delete(agent));
  }
  return ready;
}

const warned = new WeakSet<object>();

/** The same object with some members replaced, for one request. */
const variant = <T extends object>(source: T, members: Record<string, unknown>): T =>
  Object.create(source, Object.fromEntries(Object.entries(members).map(([key, value]) => [key, { value }])));

/** An agent for one request, with the conversation that the request brings. */
async function forRequest(agent: any, history: Turn[], shared: boolean): Promise<RouteAgent> {
  if (isSdkAgent(agent)) {
    if (!shared) {
      if (history.length > 0) agent.setHistory(history);
      return agent;
    }
    await prepare(agent);
    const copy = forkAgent(agent);
    copy.setHistory(history);
    return copy;
  }
  const own = (inner: any) => forRequest(inner, history, shared);
  // `Router`, and the `RouterAgent` in it: the agents they choose from hold the conversations.
  if (agent.routerAgent) return variant(agent, { routerAgent: await own(agent.routerAgent) });
  if (typeof agent.getRoutes === 'function') {
    const routes = agent.getRoutes().map(async (route: any) => ({ ...route, agent: await own(route.agent) }));
    return variant(agent, {
      routes: await Promise.all(routes),
      defaultAgent: agent.defaultAgent && await own(agent.defaultAgent),
    });
  }

  if (shared && !warned.has(agent)) {
    warned.add(agent);
    console.warn(
      'This route has one agent object for every visitor. If it remembers what was said, visitors share that memory. ' +
      'Pass a function that makes the agent instead: createRouteHandler({ agent: () => new MyAgent() }).'
    );
  }
  if (history.length === 0) return agent;
  // `chat(prompt)` is all that is known about it, so the conversation goes into the prompt.
  const earlier = history.map(turn => `${turn.role}: ${turn.content}`).join('\n');
  const withHistory = (prompt: string) => `The conversation so far:\n${earlier}\n\nThe new message:\n${prompt}`;
  return variant(agent, Object.fromEntries((['chat', 'stream', 'streamEvents'] as const)
    .filter(name => typeof agent[name] === 'function')
    .map(name => [name, (prompt: string, ...rest: unknown[]) => agent[name](withHistory(prompt), ...rest)])));
}

async function startRequest(source: RouteAgentSource, body: unknown): Promise<{ own: RouteAgent; prompt: string }> {
  const { prompt, history } = readBody(body);
  markServesOthers();
  const made = typeof source === 'function' && !('chat' in source);
  return { own: await forRequest(made ? await source() : source, history, !made), prompt };
}

/** The answer in pieces, until `visitor` aborts or the agent's own `signal` does. */
async function* streamUntilGone(
  own: RouteAgent,
  kind: 'stream' | 'streamEvents',
  prompt: string,
  visitor?: AbortSignal,
  deadline?: AbortSignal
): AsyncGenerator<any, void> {
  // A signal given to stream() replaces the agent's own, so follow both.
  const link = linkAbortSignal(isSdkAgent(own) ? own['signal'] : undefined, deadline);
  const leave = () => link.abort(visitor?.reason);
  if (visitor?.aborted) leave();
  else visitor?.addEventListener('abort', leave, { once: true });
  try {
    yield* own[kind]!(prompt, { signal: link.signal });
  } finally {
    link.unlink();
  }
}

/** Answer one request body: the whole text, or a stream of it. The agent stops at the `deadline`, and when the visitor leaves (`signal`). */
export async function runAgentRequest(
  agent: RouteAgentSource,
  body: unknown,
  streaming: boolean,
  signal?: AbortSignal,
  deadline?: AbortSignal
): Promise<{ text: string } | { textStream: AsyncIterable<string> }> {
  const { own, prompt } = await startRequest(agent, body);
  if (streaming && typeof own.stream === 'function') {
    return { textStream: streamUntilGone(own, 'stream', prompt, signal, deadline) };
  }
  return { text: await replyText(own, prompt, deadline, signal) };
}

async function replyText(own: RouteAgent, prompt: string, deadline?: AbortSignal, visitor?: AbortSignal): Promise<string> {
  const agent = isSdkAgent(own);
  const link = (deadline ?? visitor) && (agent || isSdkTeam(own)) ? linkAbortSignal(agent ? own['signal'] : undefined, deadline, visitor) : undefined;
  try {
    const reply: any = await (link ? (own as Agent).chat(prompt, { signal: link.signal }) : own.chat(prompt));
    return typeof reply === 'string' ? reply : reply?.text ?? JSON.stringify(reply);
  } finally {
    link?.unlink();
  }
}

/** Answer one request body as a stream of agent events, or of text when that is all the agent has. */
export async function streamAgentRequest(
  agent: RouteAgentSource,
  body: unknown,
  visitor: AbortController,
  deadline?: AbortSignal
): Promise<AsyncIterable<unknown>> {
  const { own, prompt } = await startRequest(agent, body);
  const kind = (['streamEvents', 'stream'] as const).find(name => typeof own[name] === 'function');
  const pieces = kind
    ? streamUntilGone(own, kind, prompt, visitor.signal, deadline)
    : (async function* () { yield await replyText(own, prompt, deadline, visitor.signal); })();
  const next = () => pieces.next();
  // Nobody reads on: stop the model at once, not at its next piece.
  const leave = () => {
    visitor.abort();
    return pieces.return(undefined);
  };
  return { [Symbol.asyncIterator]: () => ({ next, return: leave }) };
}
