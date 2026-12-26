/** `agent.asTool()`: one agent as a tool of another (Python parity: `Agent.as_tool`). */
import { Handoff, defaultHandoffToolName } from '../handoff';
import type { ToolContext } from '../../tools/decorator';
import { agentsAsTools } from '../loop/tool-objects';

/** What `agent.asTool()` returns: put it in the `tools` of another agent. */
export interface AgentAsTool {
  name: string;
  description: string;
  parameters: { type: 'object'; properties: Record<string, object>; required: string[] };
  execute(args: { input: string }, context?: ToolContext): Promise<string>;
}

export function agentAsTool(agent: { name: string }, description?: string, toolName?: string): AgentAsTool {
  // A handoff that passes no conversation: it brings the checks for loops, depth and time.
  const call = new Handoff({
    agent: agent as any,
    name: toolName || defaultHandoffToolName(agent.name.replace(/-/g, '_'), 'invoke_'),
    description: description || `Invoke ${agent.name} to complete a subtask and return the result`,
    contextPolicy: 'none',
  });
  const tool: AgentAsTool = {
    name: call.name,
    description: call.description,
    parameters: {
      type: 'object',
      properties: { input: { type: 'string', description: `The task for ${agent.name}, with everything it needs to know` } },
      required: ['input'],
    },
    execute: async ({ input }, context) => (await call.execute({
      messages: [],
      lastMessage: input,
      sourceAgent: context?.agentName ? { name: context.agentName } as any : undefined,
      signal: context?.signal,
      madeByModel: true,
    })).response,
  };
  agentsAsTools.set(tool, agent);
  return tool;
}
