/** What an `MCPServer` publishes: its own tools, the tools an Agent takes, an agent's tools, or whole agents. */
import type { ChatAgent } from '../os/agent-sessions';
import { checkArguments } from '../schema/check-arguments';
import { toToolParameters } from '../schema/to-json-schema';
import { normalizeTools, type AgentTool, type AgentTools } from '../tools/agent-tools';
import type { Agent } from '../agent/simple';
import { visitorText } from '../llm/model-error';
import { redactError } from '../observability/redact';
import { randomUUID } from '../utils/uuid';
import { isToolCallResult } from './result';
import type { MCPServerTool, MCPToolContext } from './server';

/** Conversations with published agents kept in memory; the least recently used one goes first. */
const MAX_CONVERSATIONS = 1000;

/** `{ name, handler }` tools as they are, and everything that an Agent takes in `tools`. */
export function publishedTools(tools: AgentTools | Iterable<MCPServerTool | AgentTool>): MCPServerTool[] {
  if (!(Symbol.iterator in Object(tools))) return fromAgentTools(tools as AgentTools);
  const list = [...(tools as Iterable<any>)];
  // Normalised together, so that an error names the place in the user's own list.
  if (!list.some(isServerTool)) return fromAgentTools(tools as AgentTools);
  return list.flatMap(tool => (isServerTool(tool) ? [tool] : fromAgentTools([tool])));
}

const isServerTool = (tool: any): tool is MCPServerTool =>
  typeof tool?.handler === 'function' && typeof tool.execute !== 'function' && Boolean(tool.name);

function fromAgentTools(tools: AgentTools): MCPServerTool[] {
  return normalizeTools(tools).map(({ name, definition, run, tool }) => {
    if (!run) throw new TypeError(`Tool '${name}' has no function to run, so an MCP server cannot offer it.`);
    return {
      name,
      ...describe(definition),
      // The same hint that MCP clients use to ask their user first.
      ...(tool?.annotations ? { annotations: tool.annotations }
        : tool?.needsApproval ? { annotations: { destructiveHint: true } } : {}),
      handler: (args, context) => run(args, { ...context, abortSignal: context?.signal }),
      checksArguments: true,
    };
  });
}

function describe(definition: any): Pick<MCPServerTool, 'description' | 'inputSchema'> {
  const { description, parameters } = definition.function ?? definition;
  return { description: description ?? 'No description', inputSchema: parameters ?? { type: 'object', properties: {} } };
}

/**
 * The tools of an Agent of this SDK. They run as they do in the agent: its hooks,
 * its approval, `toolsRunOn` and `toolConfig` apply.
 */
export function publishedAgentTools(agent: any): MCPServerTool[] {
  const own = agent as Agent | undefined;
  if (typeof own?.['hostOfToolCalls'] !== 'function') return publishedTools(agent?.tools ?? agent?.config?.tools ?? []);
  return (own['tools'] ?? []).flatMap(definition => {
    const name: string | undefined = definition.function?.name ?? definition.name;
    // A definition alone, such as a tool that the model provider runs itself.
    if (!name || !own['toolFunctions']?.[name]) return [];
    return [{
      name,
      ...describe(definition),
      handler: (args, context) => runAsAgent(own, name, args, context?.signal),
      checksArguments: true,
    } satisfies MCPServerTool];
  });
}

async function runAsAgent(agent: Agent, name: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<unknown> {
  const [{ beforeTool, runToolWithHooks }, { approveCall, hookedCall, invokeTool }] = await Promise.all([
    import('../agent/features/agent-hooks'), import('../agent/loop/tool-calls'),
  ]);
  const host = agent['hostOfToolCalls']();
  const id = randomUUID();
  const call = hookedCall(host, name, args, id);
  let { args: input, blockedBy } = await beforeTool(agent, call);
  if (blockedBy) throw new Error(`Tool call "${name}" was blocked by a ${blockedBy} hook.`);
  if (host.approval) {
    const decision = await approveCall(host, { id, name, args: input }, signal);
    if ('refusal' in decision) throw new Error(decision.refusal);
    input = decision.args;
  }
  return runToolWithHooks(agent, { ...call, args: input }, signal, () => invokeTool(host, name, input, undefined, signal));
}

/** Python `agent_adapter.py`: one `ask_<name>` tool for each agent, and `list_agents`. */
export function askTools(agents: ChatAgent[]): MCPServerTool[] {
  const catalog: Array<{ name: string; description: string }> = [];
  const taken = new Set<string>();
  const loadSessions = onceOk(async () => new (await import('../os/agent-sessions')).AgentSessions(MAX_CONVERSATIONS));

  const tools = agents.map((agent): MCPServerTool => {
    if (typeof agent?.chat !== 'function') throw new TypeError('An agent to publish needs a `chat()` method.');
    const name = agent.name || 'agent';
    const base = name.trim().replace(/[^a-zA-Z0-9_]/g, '_').replace(/^_+|_+$/g, '').toLowerCase() || 'agent';
    let suffix = base;
    for (let n = 2; taken.has(suffix); n++) suffix = `${base}_${n}`;
    taken.add(suffix);
    const { role, instructions } = agent as { role?: unknown; instructions?: unknown };
    // "Assistant" is what an agent without a role gets.
    const about = [role === 'Assistant' ? undefined : role, instructions].find(text => typeof text === 'string' && text) as string | undefined;
    catalog.push({ name, description: about?.split('\n')[0] ?? `Ask the ${name} agent.` });

    return {
      name: `ask_${suffix}`,
      description: `Ask the ${name} agent.`,
      inputSchema: {
        type: 'object',
        properties: {
          message: { type: 'string', description: 'Message for the agent.' },
          session_id: {
            type: 'string',
            description: 'Opaque session id for conversation continuity. Omit to start a new session.',
          },
          user_id: { type: 'string', description: 'Optional caller id.' },
        },
        required: ['message'],
      },
      handler: async ({ message, session_id }, context) => {
        // Never a shared conversation: without an id the caller gets a new one.
        const id = session_id || randomUUID();
        const text = await (await loadSessions()).chat(agent, message, id, context?.signal);
        return { content: [{ type: 'text', text: String(text) }], structuredContent: { session_id: id, status: 'ok' } };
      },
    };
  });
  return [...tools, {
    name: 'list_agents',
    description: 'List the agents available on this MCP server.',
    inputSchema: { type: 'object', properties: {} },
    handler: async () => ({ agents: catalog }),
  }];
}

function onceOk<T>(load: () => Promise<T>): () => Promise<T> {
  let loading: Promise<T> | undefined;
  return () => (loading ??= load().catch(error => { loading = undefined; throw error; }));
}

/** What `tools/list` says about a tool. */
export function describeTool(tool: MCPServerTool): Record<string, unknown> {
  const { name, title, description, annotations, outputSchema } = tool;
  return { name, title, description, inputSchema: toToolParameters(tool.inputSchema, `Tool '${name}'`), annotations, outputSchema };
}

/** Run a tool. What goes wrong inside it is a result with `isError`, so that the model on the other side can read it. */
export async function callTool(tool: MCPServerTool, args: Record<string, unknown>, context: MCPToolContext): Promise<any> {
  try {
    const input = tool.checksArguments ? args : await checkArguments(tool.inputSchema, args, tool.name);
    const value = await tool.handler(input, context);
    if (isToolCallResult(value) || (Array.isArray(value?.content) && ('isError' in value || 'structuredContent' in value))) return value;
    const text = typeof value === 'string' ? value : JSON.stringify(value) ?? '';
    return {
      content: [{ type: 'text', text }],
      ...(tool.outputSchema && value && typeof value === 'object' ? { structuredContent: value } : {}),
    };
  } catch (error: any) {
    if (error?.name === 'McpError') throw error; // meant for the client itself
    const said = String(error?.message || error);
    const text = visitorText(error, said);
    // stderr, so also with stdio. An error that is shown whole needs no second place.
    if (text !== said) console.error(`[MCPServer] ${tool.name} failed:`, redactError(error));
    return { content: [{ type: 'text', text }], isError: true };
  }
}
