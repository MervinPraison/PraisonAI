/**
 * `autoApproveTools: false`: a bot that cannot ask in the chat takes only agents that ask by themselves,
 * and no bot takes an agent whose tools it cannot see or stop.
 */
import { isAutoApprovedByLevel } from '../agent/features/autonomy';
import { agentsAsTools, handoffTools, toolObjects } from '../agent/loop/tool-objects';
import type { Agent } from '../agent/simple';
import type { AgentTeam } from '../agent/team';
import { normalizeTools, pluginTools, type NormalizedTool } from '../tools/agent-tools';
import type { BotConfigOptions } from './config';

type Known = Pick<NormalizedTool, 'name' | 'run' | 'tool'> & Partial<NormalizedTool>;

/** The autonomy level, when it lets some or all calls through. */
const freeLevel = (agent?: Agent) => {
  const autonomy = agent?.['_autonomyConfig'];
  return autonomy?.enabled && autonomy.level !== 'suggest' ? autonomy.level : undefined;
};
const because = (agent: Agent): string => (freeLevel(agent) ? `, because its autonomy is '${freeLevel(agent)}'. Set it to 'suggest'` : '');

/** Whether the tool itself asks before each call. A function as `needsApproval` may let calls through; a tool that describes itself asks in `askFirst`. */
const asksItself = (tool: Known['tool']): boolean => Boolean(tool?.needsApproval) && typeof tool!.needsApproval !== 'function'
  && (typeof tool!.toOpenAITool !== 'function' || typeof tool!.askFirst === 'function');

/** Whether the bot is asked about the tools of `agent`. One of an older version of this package would not ask it. */
const asksBot = (inChat: boolean, agent?: Agent): boolean => inChat && (!agent || 'toolGate' in agent);

const agentBehind = ({ run, tool }: Known) => agentsAsTools.get((tool ?? run)!);

/**
 * The first of `tools` that `agent`, or an agent without `approval`, runs without a question; with `inChat` the bot
 * asks about those that reach this program. Passing work on is not one: the agent behind it is looked at instead.
 */
const unasked = (tools: Known[], inChat: boolean, agent?: Agent): string | undefined => tools.find((one) => {
  if (agentBehind(one) || handoffTools.has(one.run!)) return false;
  if (!one.run && one.definition?.type !== 'function') return true; // the model provider runs it
  const level = freeLevel(agent);
  return level ? isAutoApprovedByLevel(level, one.name) : !asksBot(inChat, agent) && !agent?.['approvalManager'] && !asksItself(one.tool);
})?.name;

/** What would run without a question, in words, or nothing when `agent` and those it passes work to ask before their tools. */
function runsUnasked(agent: any, inChat: boolean, seen = new Set<unknown>()): string | undefined {
  if (!agent || seen.has(agent)) return undefined;
  seen.add(agent);
  const first = (agents: unknown[]): string | undefined => {
    for (const one of agents) {
      const found = runsUnasked(one, inChat, seen);
      if (found) return found;
    }
    return undefined;
  };

  if (agent.routerAgent) return first([agent.routerAgent]); // Router
  if (Array.isArray(agent.routes) && (agent.routes.length || agent.defaultAgent)) return first([...agent.routes.map((route: any) => route.agent ?? route), agent.defaultAgent]); // RouterAgent
  if (agent.planningSettings) return teamRunsUnasked(agent, inChat, first);

  const name = `agent '${agent.name ?? agent.constructor?.name}'`;
  if (!agent.toolFunctions) return `the bot cannot see which tools ${name} runs, because it is not an Agent, AgentTeam or Router`;
  const own = agent as Agent;
  const runtime = own['_runtime']?.runtime.runtimeName;
  if (own['_managedBackend'] || (runtime !== undefined && runtime !== 'praisonai')) {
    return `${name} runs its tools elsewhere, where its \`approval\` does not count. Leave out \`backend\`, \`runOn\` or \`runtime\``;
  }
  const functions = Object.entries(own['toolFunctions']).map(([tool, run]): Known => ({ name: tool, run: run as Known['run'], tool: toolObjects.get(run) }));
  const found = first([...own.handoffs.map((one) => one.targetAgent), ...functions.map(agentBehind)]);
  if (found) return found;
  const asksAlways = (asksBot(inChat, own) || own['approvalManager']) && !freeLevel(own);
  // A definition without a function here is a tool of the model provider, or one that is looked up by its name later.
  const others = (own['tools'] ?? []).filter((one) => !((one.function?.name ?? one.name ?? one.type) in own['toolFunctions']));
  const elsewhere = others.find((one) => one.type !== 'function');
  if (elsewhere) return `${name} has the tool '${elsewhere.type ?? 'unnamed'}', which the model provider runs without asking. Take it away`;
  const tool = unasked(functions, inChat, own) ?? (asksAlways ? undefined : others[0]?.function?.name);
  if (tool) return `${name} runs the tool '${tool}' without asking${because(own)}`;
  if (asksAlways) return undefined;
  const skills = own['_skillsPrompt'] === undefined && own['_skillsInput'];
  const later = Object.entries({
    web: (own['_webInput'] as { search?: unknown } | undefined)?.search !== false && own['_webInput'], toolsets: own['_toolsetToolNames'].length, allowGlobalTools: own['_toolConfig']?.allowGlobalTools,
    skills: Array.isArray(skills) ? skills.length : skills,
  }).find(([, given]) => given);
  return later && `${name} gets the tools of \`${later[0]}\` when it runs, and does not ask about them${because(own)}`;
}

function teamRunsUnasked(team: AgentTeam, inChat: boolean, first: (agents: unknown[]) => string | undefined): string | undefined {
  const { enabled, tools: lookups = [] } = team['planningSettings'];
  const managed = team['process'] === 'hierarchical';
  // The planner and the manager are made when the team runs, without `approval`.
  const lead = normalizeTools([...(enabled || managed ? pluginTools : []), ...(enabled ? [lookups] : [])]);
  const tasks = team['tasks'].map((entry) => ({ ...entry, agent: (entry.task?.agent as Agent | undefined) ?? entry.agent, tools: normalizeTools(entry.options?.tools ?? []) }));
  const members = [...team['agents'], ...tasks.flatMap(({ agent, assignedAgent }) => [agent, assignedAgent])].filter((one): one is Agent => Boolean(one));
  const found = first([...members, ...[...lead, ...tasks.flatMap(({ tools }) => tools)].map(agentBehind)]);
  if (found) return found;
  const looked = unasked(lead, inChat);
  if (looked) return `the ${enabled ? 'planner' : 'manager'} of the team runs the tool '${looked}' without asking`;
  for (const { name, agent, task, tools } of tasks) {
    if (task?.agentConfig && !agent) return `the agent of the task '${name}' is made only when it runs. Give the task an \`agent\` in place of \`agentConfig\``;
    // Only a manager gives a task to another member.
    for (const one of agent && !managed ? [agent] : members) {
      const tool = unasked(tools, inChat, one);
      if (tool) return `the task '${name}' has the tool '${tool}', and agent '${one.name}' runs it without asking${because(one)}`;
    }
  }
  return undefined;
}

/** Throws when the settings want a question before each tool and one of `agents` would run one without. `inChat`: the bot asks in the chat. */
export function requireToolApproval(options: { autoApproveTools?: boolean; config?: BotConfigOptions }, inChat: boolean, ...agents: unknown[]): void {
  const { config, autoApproveTools = config?.autoApproveTools } = options;
  if (autoApproveTools === undefined || autoApproveTools === true) return;
  for (const agent of agents) {
    const found = runsUnasked(agent, inChat);
    if (found) {
      const given = `autoApproveTools: ${JSON.stringify(autoApproveTools)}`;
      if (inChat) throw new Error(`${given} needs an agent whose tools the bot can ask about. Here ${found}. Or remove autoApproveTools.`);
      throw new Error(
        `${given} needs an agent that asks before it runs a tool, because this bot cannot ask in the chat: that takes a platform with buttons `
        + `and somebody who may approve (\`approvals: { allowedApprovers }\` or \`ownerUserId\`). Here ${found}. `
        + 'Use an Agent with `approval` (true, answered by the backend of setApprovalBackend() or on the terminal, or an ApprovalManager), take the tools away, or remove autoApproveTools.',
      );
    }
  }
}
