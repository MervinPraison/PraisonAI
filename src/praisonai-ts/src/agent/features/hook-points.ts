/** What happens at each hook of an agent. Loaded by `agent-hooks.ts` when there is one. */
import type { HookEvent } from '../../hooks/manager';
import { MCP_TOOL } from '../../utils/mcp-pagination';
import { isSuspended } from '../run-suspended';
import { hasAnyHook, runHooks, type HookedAgent, type HookedCall, type HookedChunk } from './agent-hooks';

type Context = Record<string, any>;

function blocked(agent: HookedAgent, what: string, event: HookEvent): Error {
  // Two of these events come before the turn that would set it.
  agent.lastStopReason = 'error';
  return new Error(`Agent ${agent.name}: ${what} blocked by ${event === 'agent_start' ? 'an' : 'a'} ${event} hook`);
}

/** What every context says about the agent. */
function about(agent: HookedAgent): Context {
  return { agent: agent.name, agentName: agent.name, agentId: agent.name, sessionId: agent.getSessionId() };
}

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

// --------------------------------------------------------------------- a run

/**
 * `run_started`, `pre_user_prompt`, the run, `post_user_prompt`, `run_completed`.
 * `run` gets the prompt as the hooks left it, and that is the one the agent remembers.
 */
export async function hookRun(
  agent: HookedAgent,
  prompt: string,
  signal: AbortSignal | undefined,
  run: (prompt: string) => Promise<string>,
): Promise<string> {
  const own = agent.getHooks();
  const base = about(agent);
  const began = Date.now();
  if (!(await runHooks(own, 'run_started', { ...base, prompt }))) throw blocked(agent, 'run', 'run_started');
  let response: string;
  try {
    const asked = await runHooks(own, 'pre_user_prompt', { ...base, prompt });
    if (!asked) throw blocked(agent, 'prompt', 'pre_user_prompt');
    if (typeof asked.prompt === 'string') prompt = asked.prompt;
    response = await run(prompt);
  } catch (error) {
    const status = signal?.aborted ? 'cancelled' : isSuspended(error) ? 'suspended' : 'error';
    await runHooks(own, 'run_completed', { ...base, prompt, status, error: messageOf(error), durationMs: Date.now() - began });
    throw error;
  }
  await runHooks(own, 'post_user_prompt', { ...base, prompt, response });
  await runHooks(own, 'run_completed', { ...base, prompt, status: 'completed', response, durationMs: Date.now() - began });
  return response;
}

/** `agent_start`: the prompt to go on with. Throws when a hook blocks the run. */
export async function hookStart(agent: HookedAgent, prompt: string, extra: Context = {}): Promise<string> {
  const own = agent.getHooks();
  const started = await runHooks(own, 'agent_start', { ...about(agent), prompt, ...extra });
  if (started === null) throw blocked(agent, 'run', 'agent_start');
  return typeof started.prompt === 'string' ? started.prompt : prompt;
}

/** `agent_complete`: the answer to go on with. */
export async function hookComplete(agent: HookedAgent, prompt: string, response: string, extra: Context = {}): Promise<string> {
  const own = agent.getHooks();
  const completed = await runHooks(own, 'agent_complete', { ...about(agent), prompt, response, ...extra });
  return typeof completed?.response === 'string' ? completed.response : response;
}

// -------------------------------------------------------------------- a tool

/** A more specific pair of events for some tools, and the arguments it names. */
interface ToolKind {
  pre: HookEvent;
  post: HookEvent;
  /** Context field -> the argument names it stands for. */
  fields: Record<string, string[]>;
  matches(name: string, tool: any): boolean;
}

const PATHS = ['file_path', 'filepath', 'filePath', 'path', 'filename', 'file'];
const named = (...names: string[]) => (name: string) =>
  names.includes(name.replace(/([a-z])([A-Z])/g, '$1_$2').toLowerCase().replace(/^acp_/, ''));

const TOOL_KINDS: ToolKind[] = [
  { pre: 'pre_mcp_tool_use', post: 'post_mcp_tool_use', fields: {}, matches: (_, tool) => tool?.[MCP_TOOL] === true },
  {
    pre: 'pre_run_command', post: 'post_run_command', fields: { command: ['command', 'cmd'] },
    matches: named('execute_command', 'run_command', 'execute_shell', 'run_shell', 'shell', 'bash'),
  },
  {
    pre: 'pre_read_code', post: 'post_read_code', fields: { filePath: PATHS },
    matches: named('read_file', 'read_code'),
  },
  {
    pre: 'pre_write_code', post: 'post_write_code',
    fields: { filePath: PATHS, content: ['content', 'new_string', 'new_text', 'patch'] },
    matches: named('write_file', 'write_code', 'edit_file', 'create_file', 'apply_patch'),
  },
];

function callContext(agent: HookedAgent, { name, args, callId }: HookedCall): Context {
  return { ...about(agent), name, toolName: name, args, callId };
}

/** The arguments a kind of tool gives a name of its own: `[field, argument]`. */
function fieldsOf(kind: ToolKind, args: Record<string, unknown>): Array<[string, string]> {
  return Object.entries(kind.fields).flatMap(([field, names]): Array<[string, string]> => {
    const key = names.find((candidate) => typeof args[candidate] === 'string');
    return key ? [[field, key]] : [];
  });
}

const withFields = (kind: ToolKind, args: Record<string, unknown>): Context =>
  Object.fromEntries(fieldsOf(kind, args).map(([field, key]) => [field, args[key]]));

/** The `pre_` hooks of a tool call: the arguments to go on with, or the event whose hook blocked it. */
export async function hookBeforeTool(agent: HookedAgent, call: HookedCall): Promise<{ args: Record<string, unknown>; blockedBy?: HookEvent }> {
  const own = agent.getHooks();
  const first = await runHooks(own, 'pre_tool_call', callContext(agent, call));
  if (first === null) return { args: call.args, blockedBy: 'pre_tool_call' };
  let args: Record<string, unknown> = first.args ?? call.args;
  for (const kind of TOOL_KINDS) {
    if (!hasAnyHook(own, kind.pre) || !kind.matches(call.name, call.tool)) continue;
    const before = withFields(kind, args);
    const context = await runHooks(own, kind.pre, { ...callContext(agent, { ...call, args }), ...before });
    if (context === null) return { args, blockedBy: kind.pre };
    const fields = fieldsOf(kind, args);
    args = context.args ?? args;
    // `context.command = ...` changes the argument it was read from.
    for (const [field, key] of fields) {
      if (field in context && context[field] !== before[field]) args = { ...args, [key]: context[field] };
    }
  }
  return { args };
}

/** Run a tool and then its `post_` hooks, which also hear of a failure. A hook may replace the result. */
export async function hookTool(agent: HookedAgent, call: HookedCall, signal: AbortSignal | undefined, run: () => Promise<unknown>): Promise<unknown> {
  const own = agent.getHooks();
  const began = Date.now();
  let outcome: { result: unknown } | { error: string };
  let failure: unknown;
  try {
    outcome = { result: await run() };
  } catch (error) {
    if (signal?.aborted) throw error;
    failure = error;
    outcome = { error: messageOf(error) };
  }
  const durationMs = Date.now() - began;
  const post = async (event: HookEvent, extra?: Context) => {
    const after = await runHooks(own, event, { ...callContext(agent, call), ...extra, ...outcome, durationMs });
    if ('result' in outcome && after && 'result' in after) outcome = { result: after.result };
  };
  for (const kind of TOOL_KINDS) {
    if (hasAnyHook(own, kind.post) && kind.matches(call.name, call.tool)) await post(kind.post, withFields(kind, call.args));
  }
  await post('post_tool_call');
  if ('error' in outcome) throw failure;
  return outcome.result;
}

// ------------------------------------------------------------ a model request

interface Reply {
  response: string;
  toolCalls?: unknown;
  usage?: unknown;
  finishReason?: string;
}

/** The text of the newest user message: what `context.prompt` shows and changes. */
function promptIn(messages: any[]): { text: string; replace: (text: string) => any[] } {
  const at = messages.map((message) => message.role).lastIndexOf('user');
  const content = messages[at]?.content;
  const isText = (part: any) => typeof part?.text === 'string';
  const text = typeof content === 'string' ? content
    : Array.isArray(content) ? content.filter(isText).map((part) => part.text).join('\n') : '';
  return {
    text,
    replace: (next) => {
      if (at === -1) return [...messages, { role: 'user', content: next }];
      const changed = Array.isArray(content) ? [{ type: 'text', text: next }, ...content.filter((part) => !isText(part))] : next;
      return messages.map((message, i) => (i === at ? { ...message, content: changed } : message));
    },
  };
}

/** One request with its hooks. `reply` ends it and returns the answer text to use. */
async function openRequest(agent: HookedAgent, model: string, messages: any[], temperature: number | undefined, tools: unknown) {
  const own = agent.getHooks();
  // Copies: a hook changes what this request sends, not what the agent remembers.
  const copies = messages.map((message) => ({
    ...message, ...(Array.isArray(message.content) ? { content: message.content.map((part: any) => (part && typeof part === 'object' ? { ...part } : part)) } : {}),
  }));
  const prompt = promptIn(copies).text;
  const base = { ...about(agent), model, prompt, messages: copies, temperature, tools };
  const context = await runHooks(own, 'pre_llm_call', base);
  if (context === null) throw blocked(agent, 'model call', 'pre_llm_call');
  let sent: any[] = Array.isArray(context.messages) ? context.messages : copies;
  if (typeof context.prompt === 'string' && context.prompt !== prompt) sent = promptIn(sent).replace(context.prompt);

  const began = Date.now();
  const finish = (outcome: Partial<Reply> | { error: string }) => runHooks(own, 'post_llm_call', {
    ...base, prompt: context.prompt ?? prompt, messages: sent, ...outcome, durationMs: Date.now() - began,
  });
  return {
    messages: sent,
    temperature: typeof context.temperature === 'number' ? context.temperature : temperature,
    reply: async (reply: Reply): Promise<string> => {
      const after: Context | null = await finish(reply);
      return typeof after?.response === 'string' ? after.response : reply.response;
    },
    /** Tell the hooks that the request failed, and fail. */
    fail: async (error: unknown): Promise<never> => {
      await finish({ error: messageOf(error) });
      throw error;
    },
  };
}

type Caller = (agent: HookedAgent, model: string, target: any, args: any[]) => Promise<unknown>;

/** The calls of `OpenAIService` that an agent makes. */
const SERVICE_CALLS: Record<string, Caller> = {
  async generateText(agent, model, service, [prompt, system, temperature, tools, choice, format, signal, onFinish]) {
    const messages = [...(system ? [{ role: 'system', content: system }] : []), { role: 'user', content: prompt }];
    const answer = await SERVICE_CALLS.generateChat(agent, model, service, [messages, temperature, tools, choice, format, signal]) as any;
    if (answer.finishReason) onFinish?.(answer.finishReason);
    return answer.content;
  },
  async generateChat(agent, model, service, [messages, temperature, tools, ...rest]) {
    const request = await openRequest(agent, model, messages, temperature, tools);
    const answer = await service.generateChat(request.messages, request.temperature, tools, ...rest).catch(request.fail);
    return withReply(answer, request);
  },
  async streamChatWithTools(agent, model, service, [messages, temperature, tools, ...rest]) {
    const request = await openRequest(agent, model, messages, temperature, tools);
    const answer = await service.streamChatWithTools(request.messages, request.temperature, tools, ...rest).catch(request.fail);
    return withReply(answer, request);
  },
  async streamChat(agent, model, service, [messages, temperature, onToken, signal, onFinish]) {
    const request = await openRequest(agent, model, messages, temperature, undefined);
    let finishReason: string | undefined;
    let usage: unknown;
    const response = await service.streamChat(
      request.messages, request.temperature, onToken, signal,
      (reason: string) => { finishReason = reason; onFinish?.(reason); },
      (used: unknown) => { usage = used; },
    ).catch(request.fail);
    return request.reply({ response, usage, finishReason });
  },
};

async function withReply(answer: any, request: Awaited<ReturnType<typeof openRequest>>): Promise<any> {
  const { content, tool_calls: toolCalls, usage, finishReason } = answer;
  return { ...answer, content: await request.reply({ response: content, toolCalls, usage, finishReason }) };
}

/** The calls of an `LLMProvider`. */
const PROVIDER_CALLS: Record<string, Caller> = {
  async generateText(agent, model, provider, [options]) {
    const request = await openRequest(agent, model, options.messages, options.temperature, options.tools);
    const result = await provider.generateText({ ...options, messages: request.messages, temperature: request.temperature }).catch(request.fail);
    const { text, toolCalls, usage, finishReason } = result;
    return { ...result, text: await request.reply({ response: text ?? '', toolCalls, usage, finishReason }) };
  },
  async generateObject(agent, model, provider, [options]) {
    const request = await openRequest(agent, model, options.messages, options.temperature, undefined);
    const result = await provider.generateObject({ ...options, messages: request.messages, temperature: request.temperature }).catch(request.fail);
    const before = typeof result.object === 'string' ? result.object : JSON.stringify(result.object);
    const after = await request.reply({ response: before, usage: result.usage });
    if (after === before) return result;
    try {
      return { ...result, object: JSON.parse(after) };
    } catch {
      return { ...result, object: after };
    }
  },
  async streamText(agent, model, provider, [options]) {
    const request = await openRequest(agent, model, options.messages, options.temperature, options.tools);
    const stream = await Promise.resolve(provider.streamText({ ...options, messages: request.messages, temperature: request.temperature }))
      .catch(request.fail);
    return hookedStream(stream, request);
  },
};

async function* hookedStream(stream: AsyncIterable<any>, request: Awaited<ReturnType<typeof openRequest>>): AsyncGenerator<any> {
  const reply: Reply = { response: '' };
  const toolCalls: unknown[] = [];
  try {
    for await (const chunk of stream) {
      if (chunk.text) reply.response += chunk.text;
      if (chunk.toolCalls) toolCalls.push(...chunk.toolCalls);
      reply.usage = chunk.usage ?? reply.usage;
      reply.finishReason = chunk.finishReason ?? reply.finishReason;
      yield chunk;
    }
  } catch (error) {
    await request.fail(error);
  }
  const text = await request.reply({ ...reply, ...(toolCalls.length > 0 ? { toolCalls } : {}) });
  if (text !== reply.response) yield { replacesText: text } satisfies HookedChunk;
}

export function hookModelCall(agent: HookedAgent, model: string, target: object, method: string, args: any[]): Promise<unknown> {
  // Only OpenAIService has it. An LLMProvider names its two shared methods the same.
  const calls = 'streamChat' in target ? SERVICE_CALLS : PROVIDER_CALLS;
  return calls[method](agent, model, target, args);
}
