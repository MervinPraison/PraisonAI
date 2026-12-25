/**
 * Tools for the commands that run an agent: the ones saved with `tools add`,
 * files, and the built-in ones.
 */
import * as path from 'path';
import type { PraisonTool } from '../../tools/registry/types';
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

async function loadSource(source: string): Promise<PraisonTool<unknown, unknown>> {
  const { registerLocalTool, registerNpmTool } = await import('../../tools/builtins/custom');
  return isPath(source) ? registerLocalTool(source) : registerNpmTool(source);
}

/** The tools named in a comma-separated list. A name that is not known is an error. */
export async function loadTools(list: string | undefined): Promise<Array<PraisonTool<unknown, unknown>>> {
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
    const { registerBuiltinTools } = await import('../../tools/tools');
    const { getToolsRegistry } = await import('../../tools/registry/registry');
    registerBuiltinTools();
    const builtin = getToolsRegistry().tryCreate(name);
    if (!builtin) throw new Error(`Tool not found: ${name}. "praisonai-ts tools list" shows the tools; "praisonai-ts tools add ./file.js" adds one.`);
    tools.push(builtin);
  }
  return tools;
}
