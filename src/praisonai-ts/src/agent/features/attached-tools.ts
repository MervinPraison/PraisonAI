/** The tools behind `web`, `toolsets` and `skills`. Loaded by the first turn of an agent that has one of these options. */
import type { AgentTools } from '../../tools/agent-tools';
import { notYetHonoured } from '../../utils/parity-notice';
import type { SkillsInput } from '../../skills';
import type { SimpleAgentConfig } from '../simple';
import { loadSkills, loadToolsetTools } from './toolsets';

/** The agent that gets the tools. */
export interface ToolOwner {
  name: string;
  /** Names of the tools it has. */
  names(): Set<string>;
  add(tools: AgentTools): void;
}

/** Not through the Logger: an agent that lacks its tools must say so also with verbose: false. */
const warnFor = ({ name }: ToolOwner) => (message: string): void => console.warn(`[praisonai] Agent ${name}: ${message}`);

export type WebInput = Exclude<SimpleAgentConfig['web'], false | undefined>;

export async function attachWebSearch(web: WebInput, owner: ToolOwner): Promise<void> {
  if (typeof web === 'object' && web.fetch) notYetHonoured('Agent', 'web.fetch', "toolsets: ['scraping'] has tools that read pages.");
  if (typeof web === 'object' && web.search === false) return;
  const { loadWebSearchTool, WEB_SEARCH_PROVIDERS } = await import('./web-search');
  const tool = await loadWebSearchTool(web);
  if (tool) return owner.add([tool]);
  const provider = typeof web === 'object' ? web.provider ?? web.searchProvider : web;
  warnFor(owner)(`unknown web search provider "${provider}", so the agent has no search. Available: ${WEB_SEARCH_PROVIDERS.join(', ')}.`);
}

/** Python `agent.py` lines 2358-2392. */
export async function attachToolsets(toolNames: readonly string[], owner: ToolOwner): Promise<void> {
  if (toolNames.length === 0) return;
  const tools = await loadToolsetTools(toolNames, owner.names(), warnFor(owner));
  if (tools.length > 0) owner.add(tools);
}

/** Adds the tools to read the skills; gives the list of skills for the prompt. */
export async function attachSkills(input: SkillsInput, owner: ToolOwner): Promise<string> {
  const { prompt, tools } = await loadSkills(input, warnFor(owner));
  const existing = owner.names();
  const added = tools.filter((tool) => !existing.has(tool.name));
  if (added.length > 0) owner.add(added);
  return prompt;
}
