/**
 * Tools for the commands that run an agent: the ones saved with `tools add`,
 * files, and the built-in ones.
 */
import * as path from 'path';
import type { PraisonTool, ToolMetadata } from '../../tools/registry/types';
import { cliPath, readJson, updateJson } from './local-store';

export interface SavedTool {
  name: string;
  description: string;
  /** Absolute path of a file, or the name of an npm package. */
  source: string;
}

const file = () => cliPath('tools.json');

/** A path rather than the name of a package or a tool. */
export const isPath = (source: string) => source.startsWith('.') || path.isAbsolute(source);

export const savedTools = (): SavedTool[] => readJson<SavedTool[]>(file(), []);

/** Load the tool to see that it works, then keep it. A tool of the same name is replaced. */
export async function addTool(packageOrPath: string): Promise<SavedTool> {
  const source = isPath(packageOrPath) ? path.resolve(packageOrPath) : packageOrPath;
  const { name, description = '' } = await loadSource(source);
  const saved = { name, description, source };
  await updateJson<SavedTool[]>(file(), [], (tools) => {
    const index = tools.findIndex((tool) => tool.name === name);
    if (index < 0) tools.push(saved);
    else tools[index] = saved;
  });
  return saved;
}

/** The registry id that a saved tool gets when it is loaded. */
export const registryId = ({ source }: SavedTool) => `${isPath(source) ? 'local' : 'npm'}:${source}`;

/** Every built-in tool, under the id that `--tools` takes. */
export async function builtinTools(): Promise<ToolMetadata[]> {
  const { registerBuiltinTools } = await import('../../tools/tools');
  const { getToolsRegistry } = await import('../../tools/registry/registry');
  registerBuiltinTools();
  return getToolsRegistry().list();
}

/** Such as `firecrawl`: a service, not a tool. Its tools have ids of their own. */
export async function serviceOf(name: string): Promise<{ metadata: ToolMetadata; tools: string[] } | undefined> {
  const { getAllBuiltinMetadata } = await import('../../tools/builtins');
  const metadata = (await getAllBuiltinMetadata()).find(({ id }) => id === name);
  if (!metadata) return undefined;
  const tools = (await builtinTools()).filter(({ displayName }) => displayName === metadata.displayName).map(({ id }) => id);
  return { metadata, tools };
}

export async function toolNotFound(name: string): Promise<string> {
  const service = await serviceOf(name);
  return service
    ? `${name} is a service with several tools. Name one of them: ${service.tools.join(', ')}`
    : `Tool not found: ${name}. "praisonai-ts tools list" shows the tools; "praisonai-ts tools add ./file.js" adds one.`;
}

async function loadSource(source: string): Promise<PraisonTool<unknown, unknown>> {
  const { registerLocalTool, registerNpmTool } = await import('../../tools/builtins/custom');
  return isPath(source) ? registerLocalTool(source) : registerNpmTool(source);
}

const loaded = new Set<PraisonTool<unknown, unknown>>();

/** End what the tools of this command keep open, such as a browser. The command could not end before. */
export async function closeTools(): Promise<void> {
  const tools = [...loaded];
  loaded.clear();
  await Promise.allSettled(tools.map(async (tool) => tool.close?.()));
}

/** The tools named in a comma-separated list. A name that is not known is an error. `closeTools()` ends them. */
export async function loadTools(list: string | undefined): Promise<Array<PraisonTool<unknown, unknown>>> {
  const tools = await findTools(list);
  tools.forEach((tool) => loaded.add(tool));
  return tools;
}

async function findTools(list: string | undefined): Promise<Array<PraisonTool<unknown, unknown>>> {
  const names = (list ?? '').split(',').map((name) => name.trim()).filter(Boolean);
  const saved = names.length > 0 ? savedTools() : [];
  const tools: Array<PraisonTool<unknown, unknown>> = [];
  for (const name of names) {
    const known = saved.find((tool) => tool.name === name);
    if (known || isPath(name)) {
      tools.push(await loadSource(known ? known.source : path.resolve(name)));
      continue;
    }
    if (name.startsWith('schedule_')) {
      const { scheduleTools } = await import('../../scheduler/tools');
      const tool = Object.values(scheduleTools()).find((candidate) => candidate.name === name);
      if (tool) {
        tools.push(tool as never);
        continue;
      }
    }
    await builtinTools();
    const { getToolsRegistry } = await import('../../tools/registry/registry');
    const builtin = getToolsRegistry().tryCreate(name);
    if (!builtin) throw new Error(await toolNotFound(name));
    tools.push(builtin);
  }
  return tools;
}
