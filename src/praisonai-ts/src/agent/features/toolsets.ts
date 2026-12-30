/**
 * Named toolset groups on an Agent (Python parity: `Agent(toolsets=[...])`,
 * `agent/agent.py` lines 2358-2392, over `toolsets.py`).
 *
 * `toolsets: ['web']` resolves the named group to its tool names, drops the
 * ones the agent already has, and attaches the rest. Resolution and
 * attachment are deliberately split:
 *
 * - {@link resolveToolsetToolNames} runs in the CONSTRUCTOR and throws on an
 *   unknown toolset name, exactly as Python does — a typo must not survive
 *   until the first model turn.
 * - {@link loadToolsetTools} runs on first use, because each builtin lives
 *   behind a dynamic import and pulling four provider SDKs into the module
 *   graph for an agent that never calls one is a cost nobody asked for.
 *
 * The file, shell, coding, code, scraping and keyless search tools live in
 * `src/tools/local`, are named as in Python, and load only when a toolset names
 * them. A name nobody provides is reported and skipped.
 */

import { getToolsetRegistry, resolveToolsetsForModel, toolsetToolId } from '../../toolsets';
import type { SkillsInput } from '../../skills';
import { loadNodeOnly } from './node-only';

/** The modules of `src/tools/local`: the function that makes their tools, and the names it makes. */
const LOCAL_TOOLS: ReadonlyArray<{ module: string; entry: string; names: readonly string[] }> = [
  { module: 'files', entry: 'fileTools', names: ['read_file', 'write_file', 'list_files', 'get_file_info', 'copy_file', 'move_file', 'delete_file'] },
  { module: 'coding', entry: 'codingTools', names: ['edit_file', 'apply_patch', 'grep', 'glob', 'todo_add', 'todo_list', 'todo_update'] },
  { module: 'shell', entry: 'shellTools', names: ['execute_command', 'list_processes', 'kill_process', 'get_system_info'] },
  { module: 'python', entry: 'pythonTools', names: ['execute_code', 'analyze_code', 'format_code', 'lint_code'] },
  { module: 'scrape', entry: 'scrapeTools', names: ['scrape_page', 'extract_links', 'crawl', 'extract_text'] },
  { module: 'web-search', entry: 'webSearchTools', names: ['internet_search', 'duckduckgo', 'searxng_search', 'search_web'] },
];

/** The registry id `toolsetToolId()` returns → the vendor module in `src/tools/builtins`. */
const BUILTIN_TOOL_FACTORIES: Readonly<Record<string, { module: string; entry: string }>> = Object.freeze({
  'tavily-search': { module: 'tavily', entry: 'tavilySearch' },
  exa: { module: 'exa', entry: 'exaSearch' },
});

/**
 * The tool names a list of toolsets resolves to, ordered for `model`'s family
 * (Python `resolve_toolsets_for_model`). Throws on an unknown toolset name.
 */
export function resolveToolsetToolNames(names: readonly string[], model?: string): string[] {
  if (names.length === 0) return [];
  return resolveToolsetsForModel([...names], model ?? null);
}

/** A tool object the Agent can accept (`name` + `execute`). */
export interface ToolsetTool {
  name: string;
  description?: string;
  parameters?: object;
  execute: (...args: any[]) => unknown;
}

/** The function `entry` that makes the tool or tools of a module below `src/tools`. */
export async function loadToolFactory(folder: 'builtins' | 'local', module: string, entry: string): Promise<(config?: unknown) => unknown> {
  const factory = (await loadNodeOnly<Record<string, unknown>>(`tools/${folder}/${module}`))[entry];
  if (typeof factory !== 'function') throw new Error(`The tool module "${module}" has no ${entry}`);
  return factory as (config?: unknown) => unknown;
}

type AgentSkills = { prompt: string; tools: ToolsetTool[] };

/** What `skills` adds to an Agent: see `src/skills/agent-skills.ts`. */
export async function loadSkills(input: SkillsInput, warn: (message: string) => void): Promise<AgentSkills> {
  const { loadAgentSkills } = await loadNodeOnly<typeof import('../../skills/agent-skills')>('skills/agent-skills');
  return loadAgentSkills(input, warn);
}

/** Tools that differ only in name in Python. A model needs one of them. */
const SAME_TOOL: Readonly<Record<string, string>> = { duckduckgo: 'internet_search' };

/**
 * The tools behind `toolNames`, except those the agent already has. `onWarning`
 * is called for a name that nothing provides or that fails to load, so a toolset
 * that is only partly there is audible.
 */
export async function loadToolsetTools(
  toolNames: readonly string[],
  existingToolNames: ReadonlySet<string>,
  onWarning: (message: string) => void = () => {},
  options: { root?: string } = {},
): Promise<ToolsetTool[]> {
  const found = await findTools(toolNames, existingToolNames, onWarning, options);
  // One of each name: a model cannot tell two apart.
  return [...new Map([...found.values()].map((tool) => [tool.name, tool])).values()];
}

/** The same, each tool under the name that was asked for. That of `tavily_search` is named `tavilySearch`. */
async function findTools(
  toolNames: readonly string[],
  existingToolNames: ReadonlySet<string>,
  onWarning: (message: string) => void,
  options: { root?: string },
): Promise<Map<string, ToolsetTool>> {
  const found = new Map<string, ToolsetTool>();
  const made = new Map<string, Record<string, ToolsetTool>>();
  const missing: string[] = [];
  let workspace: unknown;

  const find = async (toolName: string): Promise<ToolsetTool | undefined> => {
    const local = LOCAL_TOOLS.find(({ names }) => names.includes(toolName));
    if (local) {
      let set = made.get(local.module);
      if (!set) {
        const factory = await loadToolFactory('local', local.module, local.entry);
        // One for all of them, so an edit knows what read_file has shown.
        workspace ??= new (await loadNodeOnly<typeof import('../../tools/local/workspace')>('tools/local/workspace')).Workspace(options);
        made.set(local.module, (set = factory(workspace) as Record<string, ToolsetTool>));
      }
      return set[toolName];
    }
    const spec = BUILTIN_TOOL_FACTORIES[toolsetToolId(toolName) ?? ''];
    if (spec) return (await loadToolFactory('builtins', spec.module, spec.entry))() as ToolsetTool;
    // A name of the user's own toolset: registerTool() made it known.
    const { getTool } = await loadNodeOnly<typeof import('../../tools/decorator')>('tools/decorator');
    return (getTool(toolName) as ToolsetTool | undefined) ?? undefined;
  };

  for (const toolName of toolNames) {
    if (existingToolNames.has(toolName)) continue;
    const twin = SAME_TOOL[toolName];
    if (twin && (existingToolNames.has(twin) || toolNames.includes(twin))) continue;
    try {
      const tool = await find(toolName);
      if (!tool || typeof tool.execute !== 'function') missing.push(toolName);
      else if (!existingToolNames.has(tool.name)) found.set(toolName, tool);
    } catch (error) {
      onWarning(`The toolset tool "${toolName}" could not be loaded: ${(error as Error).message}`);
    }
  }

  if (missing.length > 0) {
    onWarning(`These toolset tools were not found and are not attached: ${missing.join(', ')}. Register your own with registerTool().`);
  }
  return found;
}

/**
 * The tools of toolsets, or single tools by name, to pick from or to use without
 * an Agent (the file, shell and coding tools stay inside `root`, by default the
 * current folder):
 *
 * ```ts
 * const { read_file, grep } = await loadTools(['coding'], { root: './project' });
 * const agent = new Agent({ tools: [read_file, grep] });
 * ```
 */
export async function loadTools(names: string | readonly string[], options: { root?: string } = {}): Promise<Record<string, ToolsetTool>> {
  const registry = getToolsetRegistry();
  const toolNames = [names].flat().flatMap((name: string) => (registry.has(name) ? registry.resolveToolset(name) : [name]));
  const problems: string[] = [];
  const found = await findTools([...new Set(toolNames)], new Set(), (problem) => problems.push(problem), options);
  if (problems.length > 0) throw new Error(problems.join(' '));
  const tools: Record<string, ToolsetTool> = {};
  const listed = new Set<ToolsetTool>();
  const add = (name: string, tool: ToolsetTool) => {
    if (Object.prototype.hasOwnProperty.call(tools, name)) return;
    // Under a second name it is found, but not listed again.
    Object.defineProperty(tools, name, { value: tool, enumerable: !listed.has(tool), writable: true, configurable: true });
    listed.add(tool);
  };
  for (const [name, tool] of found) add(name, tool);
  for (const tool of found.values()) add(tool.name, tool);
  return tools;
}
