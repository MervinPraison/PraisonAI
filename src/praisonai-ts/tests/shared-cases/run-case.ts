/** Runs one shared case with this package and writes down what the model server saw and what came back. */
// First: it turns off the automatic fake of the openai package.
import { sdk, type Agent, type CaseContext } from '../contract/core/support';
import type { ModelServer, RecordedRequest, ScriptedReply } from '../helpers/http-model-server';

type Failed = { failed: string };
/** What is not named here is not compared. "…" in a text stands for any text. */
export interface Expected {
  requests?: Record<string, unknown>[];
  order?: string[];
  results?: (unknown | Failed)[];
  stopReasons?: (string | null)[];
  system?: string[];
}
type Question = string | { prompt: string; [option: string]: unknown };
type AgentOptions = Record<string, any>;
export interface SharedCase {
  name: string;
  agent?: AgentOptions;
  team?: { process: 'sequential' | 'parallel' | 'hierarchical'; agents: AgentOptions[] };
  ask: Question[];
  server: (ScriptedReply & { when?: string; together?: boolean })[];
  expect: Expected;
  /** Why a text holds "…". */
  wording?: string;
  differs?: Partial<Record<'javascript' | 'python', { why: string; expect: Expected }>>;
}

/** The tools a case can name. Each writes its call into the trace. */
function toolsOf(trace: string[]) {
  const tool = (name: string, properties: Record<string, string>, work: (args: any) => unknown) => ({
    name,
    description: `The tool ${name}.`,
    parameters: {
      type: 'object',
      properties: Object.fromEntries(Object.entries(properties).map(([key, type]) => [key, { type }])),
      required: Object.keys(properties),
    },
    execute: async (args: any) => {
      trace.push([name, ...Object.values(args)].join(' '));
      return work(args);
    },
  });
  return {
    weather: tool('weather', { city: 'string' }, ({ city }) => `sunny in ${city}`),
    add: tool('add', { a: 'integer', b: 'integer' }, ({ a, b }) => a + b),
    person: tool('person', { name: 'string' }, ({ name }) => ({ name, age: 30 })),
    broken: tool('broken', { city: 'string' }, () => {
      throw new Error('no such city');
    }),
    nothing: tool('nothing', { city: 'string' }, () => null),
  } as Record<string, unknown>;
}

function makeAgent(context: CaseContext, baseURL: string, trace: string[], options: AgentOptions): Agent {
  const { model = 'gpt-4o-mini', fallbackModels, tools = [], mustSay, retries, parallelTools, handoffs, ...rest } = options;
  const known = toolsOf(trace);
  return new sdk.Agent({
    name: 'Agent',
    apiKey: 'shared-case',
    baseURL,
    verbose: false,
    llm: fallbackModels ? { model, fallbackModels } : model,
    tools: tools.map((name: string) => known[name]),
    ...(mustSay && {
      guardrails: (text: string) => (text.includes(mustSay) ? [true, text] : [false, `say ${mustSay}`]),
    }),
    ...(retries !== undefined && { retry: { maxRetries: retries, baseDelay: 1, maxDelay: 1 } }),
    ...(parallelTools !== undefined && { toolConfig: { parallel: parallelTools } }),
    ...(handoffs && { handoffs: handoffs.map((other: AgentOptions) => makeAgent(context, baseURL, trace, other)) }),
    ...rest,
  } as any);
}

/** A message as one line for each thing it says. */
function words(message: any): string[] {
  const { role, content } = message;
  const text = Array.isArray(content) ? content.map((part: any) => part.text ?? `[${part.type}]`).join(' ') : content;
  const lines = text ? [`${role}: ${text}`] : [];
  for (const call of message.tool_calls ?? []) lines.push(`calls ${call.function.name} ${compact(call.function.arguments)}`);
  return lines.length ? lines : [`${role}:`];
}

/** JSON without optional spaces; other text as it is. */
function compact(text: string): string {
  try {
    const value = JSON.parse(text);
    return typeof value === 'string' ? value : JSON.stringify(value);
  } catch {
    return text;
  }
}

const NOT_SHOWN = ['messages', 'tools', 'model', 'stream', 'stream_options'];

function shown({ body }: RecordedRequest): Record<string, unknown> {
  const conversation: string[] = [];
  const waiting: string[] = [];
  for (const message of body.messages) {
    if (message.role === 'system') continue;
    if (message.role === 'tool' && message.tool_call_id !== waiting.shift()) throw new Error('answers must stand in the order of the calls');
    conversation.push(...words(message.role === 'tool' ? { ...message, content: compact(message.content) } : message));
    waiting.push(...(message.tool_calls ?? []).map((call: any) => call.id));
  }
  if (waiting.length) throw new Error('every call must have its answer');
  const settings = Object.fromEntries(Object.entries(body).filter(([key, value]) => !NOT_SHOWN.includes(key) && value != null));
  if (body.response_format) settings.response_format = body.response_format.type;
  return {
    messages: conversation,
    ...(body.model !== 'gpt-4o-mini' && { model: body.model }),
    ...(body.tools?.length && { tools: body.tools.map((tool: any) => tool.function.name) }),
    ...settings,
  };
}

const messageOf = (error: any): Failed => ({ failed: String(error?.message ?? error) });

export async function runCase(shared: SharedCase, context: CaseContext): Promise<{ seen: Expected; system: string[] }> {
  const trace: string[] = [];
  const left = [...shared.server];
  const together = left.filter((reply) => reply.together).length;
  const server: ModelServer = await context.serve((request) => {
    trace.push('request');
    const last = JSON.stringify(request.messages.at(-1));
    const at = left.findIndex((reply) => last.includes(reply.when ?? ''));
    if (at < 0) return { status: 400, error: { message: 'No scripted reply left' } };
    const [reply] = left.splice(at, 1);
    return reply.together ? { ...reply, waitFor: server.waitForRequests(together) } : reply;
  });
  const seen: Expected = { results: [] };

  if (shared.team) {
    const agents = shared.team.agents.map((options) => makeAgent(context, server.url, trace, options));
    const team = new sdk.AgentTeam({ agents, tasks: shared.ask as string[], process: shared.team.process, verbose: false } as any);
    try {
      seen.results = (await team.start()) as unknown[];
    } catch (error) {
      seen.results = [messageOf(error)];
    }
  } else {
    const agent = makeAgent(context, server.url, trace, shared.agent ?? {});
    seen.stopReasons = [];
    for (const question of shared.ask) {
      const { prompt, ...options } = typeof question === 'string' ? { prompt: question } : question;
      const answer: unknown = await agent.chat(prompt, options as any).catch(messageOf);
      seen.results!.push(shared.agent?.outputSchema && typeof answer === 'string' ? JSON.parse(answer) : answer);
      seen.stopReasons.push((agent as any).lastStopReason ?? null);
    }
  }
  // Tasks at the same time may arrive in any order.
  const place = ({ rawBody }: RecordedRequest) => shared.ask.findIndex((task) => rawBody.includes(task as string));
  const requests = shared.team?.process === 'parallel' ? [...server.requests].sort((a, b) => place(a) - place(b)) : server.requests;
  seen.requests = requests.map(shown);
  seen.order = trace;
  const system = server.requests.flatMap(({ body }) => body.messages.filter((m: any) => m.role === 'system').map((m: any) => m.content));
  return { seen, system };
}
