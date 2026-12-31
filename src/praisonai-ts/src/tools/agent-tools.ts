/**
 * Reads what a user puts in `tools`: plain functions, tools of this SDK, AI SDK
 * tools, MCP tools and OpenAI tool definitions, alone or as `{ name: tool }`.
 */
import { checkArguments } from '../schema/check-arguments';
import { toToolParameters } from '../schema/to-json-schema';
import { isToolCallResult, toolCallOutput } from '../mcp/result';
import { MCP_TOOL } from '../utils/mcp-pagination';
import { askWhenNeeded } from '../agent/features/approval-gate';
import { sameAgent } from '../agent/loop/tool-objects';
import { describeFunction, takesValues } from './from-function';
import { nestedDefinition } from './tool-definition';

/** One entry of an Agent's `tools`: a function, a tool object, or a named set of tool objects. */
export type AgentTool = ((...args: any[]) => any) | object;

/** An Agent's `tools`: a list, an `MCP` connection, or a named set as the AI SDK and `createMCP()` give it. */
export type AgentTools = Iterable<AgentTool> | Record<string, object>;

/** Tools of enabled plugins, offered to every agent made while they are here. */
export const pluginTools: Array<{ name: string; description?: string; parameters?: any; execute: (args: any) => Promise<unknown> }> = [];

export interface NormalizedTool {
  name: string;
  /** What the model is told, in OpenAI's format. */
  definition: any;
  /** Absent on a bare definition, whose function is registered separately. */
  run?: (args: any, context?: any) => any;
  /** The object behind `run`, which may say that it runs alone or needs approval. */
  tool?: Record<string, any>;
}

const isObject = (value: unknown): value is Record<string, any> => typeof value === 'object' && value !== null;
const isExecutable = (value: unknown): boolean =>
  isObject(value) && (typeof value.execute === 'function' || typeof value.run === 'function');

/** Every tool in `tools`, ready to offer and to run. Throws on anything that is not a tool. */
export function normalizeTools(tools: AgentTools): NormalizedTool[] {
  if (!isObject(tools)) throw notATool(tools, '`tools`');
  if (!(Symbol.iterator in tools)) return namedSet(tools) ?? [normalizeTool(tools, '`tools`')];
  if ('isConnected' in tools && tools.isConnected === false) {
    throw new Error('The MCP server in `tools` is not connected. Call `await mcp.initialize()` first.');
  }
  return [...(tools as Iterable<AgentTool>)].flatMap((tool, i) => {
    const place = `tools[${i}]`;
    if (typeof tool === 'function') return functionTool(tool.name.trim() ? tool.name : `function_${i}`, tool);
    if (!isObject(tool)) throw notATool(tool, place);
    if (Symbol.iterator in tool) return normalizeTools(tool); // such as an MCP connection
    return namedSet(tool) ?? normalizeTool(tool, place);
  });
}

/** The arguments a model sent. Some models send nothing at all for a tool that takes none. */
export function parseToolArguments(text: string | undefined): unknown {
  return text?.trim() ? JSON.parse(text) : {};
}

/** A plain function as a tool of an Agent. */
export function functionTool(name: string, fn: Function): NormalizedTool {
  const { parameters, call } = describeFunction(fn, name);
  return {
    name,
    definition: { type: 'function', function: { name, description: `Auto-generated function for ${name}`, parameters } },
    run: sameAgent(fn, call),
  };
}

/**
 * A function of `toolFunctions` that has no definition. It gets one object with
 * all arguments, unless it plainly takes the values themselves: `(city) => ...`.
 */
export function namedFunctionTool(name: string, fn: Function): NormalizedTool & { run: Function } {
  const { definition, run } = functionTool(name, fn);
  return { name, definition, run: sameAgent(fn, (args: any) => (takesValues(fn, args) ? run!(args) : fn(args))) };
}

/** `{ weather: tool, search: tool }`; an entry's key is its name. */
function namedSet(tools: Record<string, any>): NormalizedTool[] | undefined {
  if (isExecutable(tools)) return undefined;
  const entries = Object.entries(tools);
  if (!entries.every(([, tool]) => isExecutable(tool))) return undefined;
  return entries.map(([name, tool]) => normalizeTool(tool, `tools.${name}`, name));
}

/** Tool search holds the tools of an MCP server back, whatever their names. Not enumerable: it is not for the provider. */
const deferrable = (definition: object) => Object.defineProperty(definition, '__praisonai_deferrable__', { value: true });

function normalizeTool(given: Record<string, any>, place: string, key?: string): NormalizedTool {
  // An Agent has an execute() too, but that takes a task and not the arguments of a call.
  const tool: Record<string, any> = isExecutable(given) && typeof given.asTool === 'function' ? given.asTool() : given;
  const name: string | undefined = key ?? (tool.name || tool.function?.name);
  if (!isExecutable(tool)) {
    // The list a server gave: it says what the tool takes, and nothing here could call it.
    if (name && isObject(tool.inputSchema) && tool.type === undefined && !tool.function) {
      throw new TypeError(`${place} only describes the tool "${name}": it has no execute(). For an MCP client, pass \`await client.getToolsAsAISDK()\` instead of \`listTools()\`.`);
    }
    // Already a definition: OpenAI's, or a tool the provider runs itself.
    if (name || typeof tool.type === 'string') return { name: name ?? tool.type, definition: nestedDefinition(tool) };
    throw notATool(tool, place);
  }
  if (!name) {
    throw new TypeError(`${place} has no name. Give it one, or pass it as { my_tool: tool }.`);
  }
  const execute = typeof tool.execute === 'function' ? 'execute' : 'run';
  // Tools of this SDK describe themselves and check their own arguments.
  if (typeof tool.toOpenAITool === 'function') {
    const own = tool.toOpenAITool();
    const definition = key && key !== tool.name ? { ...own, function: { ...own.function, name } } : own;
    return {
      name,
      definition: MCP_TOOL in tool ? deferrable(definition) : definition,
      run: async (args, context) => tool[execute](args, context),
      tool,
    };
  }
  // MCP and the AI SDK name the schema `inputSchema`.
  const schema = tool.parameters ?? tool.inputSchema ?? tool.function?.parameters;
  const definition = {
    type: 'function',
    function: {
      name,
      description: tool.description || tool.function?.description || `Function ${name}`,
      parameters: toToolParameters(schema, `Tool '${name}'`),
    },
  };
  return {
    name,
    definition: MCP_TOOL in tool ? deferrable(definition) : definition,
    run: async (args, context) => {
      const checked = await checkArguments(schema, args, name);
      const agreed = await askWhenNeeded(name, tool, checked, context);
      const result = await tool[execute](
        agreed === checked ? checked : await checkArguments(schema, agreed, name),
        // AI SDK tools read `{ toolCallId, messages, abortSignal }` from it.
        tool.inputSchema ? { messages: [], ...context } : context,
      );
      // An AI SDK tool may yield what it has so far; the last value is its answer.
      if (tool.inputSchema && isObject(result) && Symbol.asyncIterator in result) {
        return lastOf(result as AsyncIterable<unknown>, context?.signal);
      }
      // Tools of `createMCP()` and `@ai-sdk/mcp` give the answer as MCP sends it.
      return (tool.inputSchema || MCP_TOOL in tool) && isToolCallResult(result) ? toolCallOutput(name, result, context?.addPicture) : result;
    },
    tool,
  };
}

async function lastOf(values: AsyncIterable<unknown>, signal?: AbortSignal): Promise<unknown> {
  let last: unknown;
  for await (last of values) signal?.throwIfAborted(); // leaving the loop also ends the generator
  return last;
}

function notATool(value: unknown, place: string): TypeError {
  let hint = '';
  if (isObject(value) && typeof value.getToolsAsAISDK === 'function') hint = ' For an MCP client, pass `await client.getToolsAsAISDK()`.';
  else if (isObject(value) && typeof value.tools === 'function') hint = ' For an MCP client, pass `await client.tools()`.';
  else if (typeof value === 'string') hint = ' For built-in tools by name, use the `toolsets` option.';
  const shown = isObject(value) ? `an object with ${Object.keys(value).slice(0, 5).join(', ') || 'no fields'}` : String(JSON.stringify(value));
  return new TypeError(`${place} is not a tool: expected a function or a tool object, got ${shown}.${hint}`);
}
